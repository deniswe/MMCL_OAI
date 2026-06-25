#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
from omegaconf import OmegaConf
from PIL import Image
from torchvision import transforms

from models.MultimodalSimCLR import MultimodalSimCLR


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "runs/multimodal/2wclumnv/checkpoints/checkpoint_last_epoch_49.ckpt"
DEFAULT_DATA_DIR = ROOT / "data/oai_1year_mmcl"
DEFAULT_MANIFEST = ROOT / "data/oai_1year_manifest.csv"
DEFAULT_OUTPUT = ROOT / "runs/retrieval/single_image_matches.csv"
TABULAR_COLS = [
    "womac_pain",
    "womac_total",
    "koos_pain",
    "nrs_pain",
    "bmi",
    "age",
]


def dicom_to_pil(path):
    ds = pydicom.dcmread(str(path), force=True)
    arr = ds.pixel_array.astype("float32")
    arr = arr - arr.min()
    arr = arr / max(arr.max(), 1e-6)
    arr = (arr * 255).astype("uint8")
    return Image.fromarray(arr).convert("L")


def load_image(path, image_size):
    path = Path(path)
    try:
        image = Image.open(path).convert("L")
    except Exception:
        image = dicom_to_pil(path)

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])
    return transform(image).unsqueeze(0)


def load_mmcl_model(checkpoint_path, data_dir, device):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    hparams = ckpt["hyper_parameters"]
    hparams = OmegaConf.create(OmegaConf.to_container(hparams, resolve=True))

    # Make old checkpoints portable after moving the repo.
    hparams.data_base = str(data_dir)
    hparams.field_lengths_tabular = str(data_dir / "oai_1year_tabular_lengths.pt")
    hparams.checkpoint = None
    hparams.resume_training = False
    if not hparams.input_size:
        hparams.input_size = len(TABULAR_COLS)

    model = MultimodalSimCLR(hparams)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, hparams


def load_candidate_tabular(data_dir, splits):
    frames = []
    for split in splits:
        tabular_path = data_dir / f"oai_1year_{split}_tabular.csv"
        metadata_path = data_dir / f"oai_1year_{split}_metadata.csv"

        tabular = pd.read_csv(tabular_path, header=None)
        tabular.columns = TABULAR_COLS
        metadata = pd.read_csv(metadata_path, dtype={"ID": str})
        metadata.insert(0, "split", split)

        if len(tabular) != len(metadata):
            raise ValueError(
                f"Split {split} has mismatched tabular ({len(tabular)}) "
                f"and metadata ({len(metadata)}) rows."
            )

        frames.append(pd.concat([metadata.reset_index(drop=True), tabular.add_prefix("norm_")], axis=1))

    candidates = pd.concat(frames, ignore_index=True)
    tabular_tensor = torch.tensor(candidates[["norm_" + c for c in TABULAR_COLS]].values, dtype=torch.float32)
    return candidates, tabular_tensor


def attach_raw_manifest(matches, manifest_path):
    if not manifest_path.exists():
        return matches

    manifest = pd.read_csv(manifest_path, dtype={"ID": str})
    raw_cols = ["ID", "exam_date"] + [c for c in TABULAR_COLS if c in manifest.columns]
    raw = manifest[raw_cols].drop_duplicates("ID")
    raw = raw.rename(columns={c: "raw_" + c for c in raw_cols if c != "ID"})
    return matches.merge(raw, on="ID", how="left")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-path", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, hparams = load_mmcl_model(args.checkpoint, args.data_dir, device)

    image = load_image(args.image_path, int(hparams.img_size)).to(device)
    candidates, tabular_tensor = load_candidate_tabular(args.data_dir, args.splits)

    with torch.no_grad():
        image_z, _ = model.forward_imaging(image)

        tabular_z_parts = []
        batch_size = 512
        for start in range(0, len(tabular_tensor), batch_size):
            batch = tabular_tensor[start:start + batch_size].to(device)
            z, _ = model.forward_tabular(batch)
            tabular_z_parts.append(z.detach().cpu())

    image_z = torch.nn.functional.normalize(image_z.detach().cpu(), dim=1)
    tabular_z = torch.nn.functional.normalize(torch.cat(tabular_z_parts, dim=0), dim=1)
    similarities = torch.matmul(image_z, tabular_z.T).squeeze(0)

    top_k = min(args.top_k, len(candidates))
    values, indices = torch.topk(similarities, k=top_k)

    matches = candidates.iloc[indices.numpy()].copy().reset_index(drop=True)
    matches.insert(0, "rank", np.arange(1, top_k + 1))
    matches.insert(1, "similarity", values.numpy())
    matches.insert(2, "query_image_path", str(args.image_path))
    matches = attach_raw_manifest(matches, args.manifest)

    display_cols = [
        "rank",
        "similarity",
        "split",
        "ID",
        "target_high_pain",
        "raw_womac_pain",
        "raw_womac_total",
        "raw_koos_pain",
        "raw_nrs_pain",
        "raw_bmi",
        "raw_age",
    ]
    display_cols = [c for c in display_cols if c in matches.columns]
    print(matches[display_cols].to_string(index=False))

    if not args.no_save:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        matches.to_csv(args.output_csv, index=False)
        print(f"Saved matches: {args.output_csv}")


if __name__ == "__main__":
    main()
