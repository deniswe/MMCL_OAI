#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from predictors.predict_pain_progression import (
    load_model as load_predictor_model,
    prepare_features as prepare_predictor_features,
    predict as predict_pain_progression,
)
from predictors.retrieve_tabular_from_image import (
    DEFAULT_CHECKPOINT as DEFAULT_MMCL_CHECKPOINT,
    DEFAULT_DATA_DIR,
    DEFAULT_MANIFEST,
    TABULAR_COLS,
    attach_raw_manifest,
    load_candidate_tabular,
    load_image,
    load_mmcl_model,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "runs/pipeline/image_to_pain_prediction.csv"
MLP_FEATURE_MAP = {
    "womac_pain_y1": "raw_womac_pain",
    "womac_total_y1": "raw_womac_total",
    "koos_pain_y1": "raw_koos_pain",
    "nrs_pain_y1": "raw_nrs_pain",
    "bmi_y1": "raw_bmi",
    "age_y1": "raw_age",
    "sex_y1": "raw_sex",
}


def find_latest_predictor_checkpoint():
    candidates = sorted(
        (ROOT / "runs/predictor").glob("*/best_model.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0]

    legacy = ROOT / "runs/pain_progression_mlp/best_model.pt"
    if legacy.exists():
        return legacy

    raise FileNotFoundError(
        "Could not find predictor checkpoint. Pass --predictor-checkpoint explicitly."
    )


def retrieve_matches(image_path, mmcl_checkpoint, data_dir, manifest, top_k, splits, device):
    mmcl_model, hparams = load_mmcl_model(mmcl_checkpoint, data_dir, device)
    image = load_image(image_path, int(hparams.img_size)).to(device)
    candidates, tabular_tensor = load_candidate_tabular(data_dir, splits)

    with torch.no_grad():
        image_z, _ = mmcl_model.forward_imaging(image)

        tabular_z_parts = []
        batch_size = 512
        for start in range(0, len(tabular_tensor), batch_size):
            batch = tabular_tensor[start:start + batch_size].to(device)
            z, _ = mmcl_model.forward_tabular(batch)
            tabular_z_parts.append(z.detach().cpu())

    image_z = torch.nn.functional.normalize(image_z.detach().cpu(), dim=1)
    tabular_z = torch.nn.functional.normalize(torch.cat(tabular_z_parts, dim=0), dim=1)
    similarities = torch.matmul(image_z, tabular_z.T).squeeze(0)

    top_k = min(top_k, len(candidates))
    values, indices = torch.topk(similarities, k=top_k)

    matches = candidates.iloc[indices.numpy()].copy().reset_index(drop=True)
    matches.insert(0, "rank", np.arange(1, top_k + 1))
    matches.insert(1, "similarity", values.numpy())
    matches.insert(2, "query_image_path", str(image_path))
    matches = attach_raw_manifest(matches, manifest)
    return matches


def top1_features(matches):
    row = matches.iloc[0]
    features = {}
    for mlp_col, source_col in MLP_FEATURE_MAP.items():
        if source_col in matches.columns:
            features[mlp_col] = row[source_col]
    return features


def weighted_features(matches, temperature):
    similarities = matches["similarity"].astype(float).values
    similarities = similarities / max(temperature, 1e-8)
    weights = np.exp(similarities - similarities.max())
    weights = weights / weights.sum()

    features = {}
    for mlp_col, source_col in MLP_FEATURE_MAP.items():
        if source_col not in matches.columns:
            continue
        values = pd.to_numeric(matches[source_col], errors="coerce").values
        mask = np.isfinite(values)
        if not mask.any():
            features[mlp_col] = np.nan
            continue
        local_weights = weights[mask]
        local_weights = local_weights / local_weights.sum()
        features[mlp_col] = float((values[mask] * local_weights).sum())
    return features


def make_predictor_input(matches, aggregation, temperature):
    if aggregation == "top1":
        features = top1_features(matches)
        source = {
            "retrieval_aggregation": "top1",
            "retrieved_ID": matches.iloc[0].get("ID"),
            "retrieved_split": matches.iloc[0].get("split"),
            "retrieved_similarity": matches.iloc[0].get("similarity"),
        }
    elif aggregation == "weighted":
        features = weighted_features(matches, temperature)
        source = {
            "retrieval_aggregation": "weighted",
            "retrieved_ID": "top_k_weighted",
            "retrieved_split": "top_k_weighted",
            "retrieved_similarity": matches.iloc[0].get("similarity"),
        }
    else:
        raise ValueError(f"Unknown aggregation: {aggregation}")

    return pd.DataFrame([{**source, **features}])


def main():
    parser = argparse.ArgumentParser(
        description="Run the full image -> MMCL retrieval -> MLP pain progression pipeline."
    )
    parser.add_argument("--image-path", type=Path, required=True)
    parser.add_argument("--mmcl-checkpoint", type=Path, default=DEFAULT_MMCL_CHECKPOINT)
    parser.add_argument("--predictor-checkpoint", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--matches-output-csv", type=Path)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--aggregation", choices=["top1", "weighted"], default="top1")
    parser.add_argument("--weighted-temperature", type=float, default=0.05)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    predictor_checkpoint = args.predictor_checkpoint or find_latest_predictor_checkpoint()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    matches = retrieve_matches(
        image_path=args.image_path,
        mmcl_checkpoint=args.mmcl_checkpoint,
        data_dir=args.data_dir,
        manifest=args.manifest,
        top_k=args.top_k,
        splits=args.splits,
        device=device,
    )

    predictor_input = make_predictor_input(
        matches=matches,
        aggregation=args.aggregation,
        temperature=args.weighted_temperature,
    )

    predictor_model, feature_cols, means, stds = load_predictor_model(predictor_checkpoint, device)
    x = prepare_predictor_features(predictor_input.copy(), feature_cols, means, stds)
    probs, preds = predict_pain_progression(predictor_model, x, device, args.threshold)

    out = predictor_input.copy()
    out.insert(0, "query_image_path", str(args.image_path))
    out["prob_pain_worse"] = probs
    out["pred_pain_worse"] = preds
    out["threshold"] = args.threshold
    out["mmcl_checkpoint"] = str(args.mmcl_checkpoint)
    out["predictor_checkpoint"] = str(predictor_checkpoint)

    print("Top retrieved tabular matches:")
    display_match_cols = [
        "rank",
        "similarity",
        "split",
        "ID",
        "raw_womac_pain",
        "raw_womac_total",
        "raw_koos_pain",
        "raw_nrs_pain",
        "raw_bmi",
        "raw_age",
    ]
    display_match_cols = [c for c in display_match_cols if c in matches.columns]
    print(matches[display_match_cols].head(args.top_k).to_string(index=False))

    print()
    print("Pipeline prediction:")
    display_out_cols = [
        "query_image_path",
        "retrieval_aggregation",
        "retrieved_ID",
        "retrieved_similarity",
    ] + feature_cols + ["prob_pain_worse", "pred_pain_worse"]
    display_out_cols = [c for c in display_out_cols if c in out.columns]
    print(out[display_out_cols].to_string(index=False))

    if not args.no_save:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.output_csv, index=False)
        print(f"Saved pipeline prediction: {args.output_csv}")

        if args.matches_output_csv:
            args.matches_output_csv.parent.mkdir(parents=True, exist_ok=True)
            matches.to_csv(args.matches_output_csv, index=False)
            print(f"Saved retrieval matches: {args.matches_output_csv}")


if __name__ == "__main__":
    main()
