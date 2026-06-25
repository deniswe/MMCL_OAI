#!/usr/bin/env python3

from pathlib import Path

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/oai_1year_mmcl"
TABULAR_COLS = [
    "womac_pain",
    "womac_total",
    "koos_pain",
    "nrs_pain",
    "bmi",
    "age",
]


def check_split(name: str) -> None:
    images_path = DATA_DIR / f"oai_1year_{name}_images.pt"
    labels_path = DATA_DIR / f"oai_1year_{name}_labels.pt"
    tabular_path = DATA_DIR / f"oai_1year_{name}_tabular.csv"
    metadata_path = DATA_DIR / f"oai_1year_{name}_metadata.csv"

    images = torch.load(images_path, map_location="cpu")
    labels = torch.load(labels_path, map_location="cpu")
    tabular = pd.read_csv(tabular_path, header=None)
    metadata = pd.read_csv(metadata_path, dtype={"ID": str})

    n = len(labels)
    assert images.shape[0] == n, (name, images.shape[0], n)
    assert len(tabular) == n, (name, len(tabular), n)
    assert len(metadata) == n, (name, len(metadata), n)
    assert images.ndim == 4, (name, images.shape)
    assert images.shape[1:] == (3, 192, 192), (name, images.shape)
    assert tabular.shape[1] == len(TABULAR_COLS), (name, tabular.shape)
    assert torch.isfinite(images).all(), f"{name} images contain non-finite values"
    assert torch.isfinite(labels.float()).all(), f"{name} labels contain non-finite values"
    assert tabular.notna().all().all(), f"{name} tabular contains NaNs"

    counts = torch.bincount(labels.long(), minlength=2).tolist()
    print(
        f"{name}: images={tuple(images.shape)} tabular={tabular.shape} "
        f"labels={tuple(labels.shape)} label_counts={counts}"
    )


def main() -> None:
    required = [
        DATA_DIR / "oai_1year_tabular_lengths.pt",
        ROOT / "data/oai_1year_image_inventory.csv",
        ROOT / "data/oai_1year_manifest.csv",
    ]
    for path in required:
        assert path.exists(), f"Missing required file: {path}"

    for split in ["train", "val", "test"]:
        check_split(split)

    field_lengths = torch.load(DATA_DIR / "oai_1year_tabular_lengths.pt", map_location="cpu")
    assert len(field_lengths) == len(TABULAR_COLS), field_lengths
    print(f"field_lengths={field_lengths.tolist()}")
    print("OAI 1-year MMCL smoke test passed.")


if __name__ == "__main__":
    main()
