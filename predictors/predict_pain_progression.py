#!/usr/bin/env python3

import argparse
from pathlib import Path

import pandas as pd
import torch

from predictors.pain_progression_mlp import PainProgressionMLP


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "runs/pain_progression_mlp/best_model.pt"
DEFAULT_OUTPUT = ROOT / "runs/pain_progression_mlp/predictions.csv"

CLI_FEATURE_ARGS = {
    "womac_pain_y1": "--womac-pain-y1",
    "womac_total_y1": "--womac-total-y1",
    "koos_pain_y1": "--koos-pain-y1",
    "nrs_pain_y1": "--nrs-pain-y1",
    "bmi_y1": "--bmi-y1",
    "age_y1": "--age-y1",
    "sex_y1": "--sex-y1",
}


def parse_hidden_dims(value):
    if value is None:
        return (64, 32)
    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value)
    if isinstance(value, str):
        return tuple(int(v.strip()) for v in value.split(",") if v.strip())
    raise TypeError(f"Unsupported hidden_dims value: {value!r}")


def load_model(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)
    feature_cols = ckpt["feature_cols"]
    args = ckpt.get("args", {})

    model = PainProgressionMLP(
        input_dim=len(feature_cols),
        hidden_dims=parse_hidden_dims(args.get("hidden_dims")),
        dropout=float(args.get("dropout", 0.2)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    means = pd.Series(ckpt["means"], dtype="float64")
    stds = pd.Series(ckpt["stds"], dtype="float64").replace(0, 1)

    return model, feature_cols, means, stds


def build_single_row(args):
    row = {}
    for feature, arg_name in CLI_FEATURE_ARGS.items():
        value = getattr(args, feature)
        if value is not None:
            row[feature] = value

    if not row:
        raise ValueError(
            "No patient values were provided. Use --input-csv or provide feature flags."
        )

    if args.patient_id is not None:
        row["ID"] = str(args.patient_id)

    return pd.DataFrame([row])


def prepare_features(df, feature_cols, means, stds):
    missing_cols = [col for col in feature_cols if col not in df.columns]
    for col in missing_cols:
        df[col] = pd.NA

    x = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    x = x.fillna(means)
    x = (x - means) / stds
    return torch.tensor(x.values, dtype=torch.float32)


def predict(model, x, device, threshold):
    with torch.no_grad():
        logits = model(x.to(device))
        probs = torch.sigmoid(logits).detach().cpu().numpy()

    return probs, (probs >= threshold).astype(int)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--patient-id")

    for feature, arg_name in CLI_FEATURE_ARGS.items():
        parser.add_argument(arg_name, dest=feature, type=float)

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, feature_cols, means, stds = load_model(args.checkpoint, device)

    if args.input_csv:
        df = pd.read_csv(args.input_csv, dtype={"ID": str})
    else:
        df = build_single_row(args)

    x = prepare_features(df.copy(), feature_cols, means, stds)
    probs, preds = predict(model, x, device, args.threshold)

    out = df.copy()
    out["prob_pain_worse"] = probs
    out["pred_pain_worse"] = preds
    out["threshold"] = args.threshold

    display_cols = [c for c in ["ID"] + feature_cols if c in out.columns]
    display_cols += ["prob_pain_worse", "pred_pain_worse"]
    print(out[display_cols].to_string(index=False))

    if not args.no_save:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.output_csv, index=False)
        print(f"Saved predictions: {args.output_csv}")


if __name__ == "__main__":
    main()
