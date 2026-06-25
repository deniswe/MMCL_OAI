#!/usr/bin/env python3

from pathlib import Path
import random

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
import pydicom
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/oai_1year_manifest.csv"
OUT_DIR = ROOT / "data/oai_1year_mmcl"

SEED = 2022
IMG_SIZE = 192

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


def load_image(path):
    path = Path(path)

    try:
        image = Image.open(path).convert("L")
    except Exception:
        image = dicom_to_pil(path)

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    return transform(image)


def split_by_patient(df):
    ids = df["ID"].astype(str).unique().tolist()
    rng = random.Random(SEED)
    rng.shuffle(ids)

    n = len(ids)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)

    train_ids = set(ids[:n_train])
    val_ids = set(ids[n_train:n_train + n_val])
    test_ids = set(ids[n_train + n_val:])

    train = df[df["ID"].astype(str).isin(train_ids)].copy()
    val = df[df["ID"].astype(str).isin(val_ids)].copy()
    test = df[df["ID"].astype(str).isin(test_ids)].copy()

    return train, val, test


def normalize_tabular(train, val, test):
    mean = train[TABULAR_COLS].mean()
    std = train[TABULAR_COLS].std().replace(0, 1)

    for split in [train, val, test]:
        split[TABULAR_COLS] = (split[TABULAR_COLS] - mean) / std

    return train, val, test


def save_split(df, name):
    print(f"Loading images for {name}: {len(df)} rows")

    images = torch.stack([load_image(p) for p in df["local_path"]])
    labels = torch.tensor(df["target_high_pain"].astype(int).values, dtype=torch.long)

    torch.save(images, OUT_DIR / f"oai_1year_{name}_images.pt")
    torch.save(labels, OUT_DIR / f"oai_1year_{name}_labels.pt")

    df[TABULAR_COLS].to_csv(
        OUT_DIR / f"oai_1year_{name}_tabular.csv",
        index=False,
        header=False,
    )

    df[["ID", "local_path", "target_high_pain"] + TABULAR_COLS].to_csv(
        OUT_DIR / f"oai_1year_{name}_metadata.csv",
        index=False,
    )

    print(name, images.shape, labels.bincount().tolist())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Starting to prepare OAI 1-year MMCL dataset. Output dir: {OUT_DIR}")

    df = pd.read_csv(MANIFEST, dtype={"ID": str})
    df[TABULAR_COLS] = df[TABULAR_COLS].astype(float)

    print("Total rows in manifest:", len(df))

    train, val, test = split_by_patient(df)

    print("Split sizes:", len(train), len(val), len(test))
    train, val, test = normalize_tabular(train, val, test)

    print("Saving splits...")

    save_split(train, "train")
    save_split(val, "val")
    save_split(test, "test")


    print("Saving tabular field info...")
    torch.save(
        torch.ones(len(TABULAR_COLS), dtype=torch.long),
        OUT_DIR / "oai_1year_tabular_lengths.pt",
    )

    print("Saved MMCL files to:", OUT_DIR)
    print("Split sizes:", len(train), len(val), len(test))


if __name__ == "__main__":
    main()