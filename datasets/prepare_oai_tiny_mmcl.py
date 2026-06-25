#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
import pydicom


ROOT = Path("/vol/miltank/users/wden/ContLearn/MMCL-Tabular-Imaging")
CSV_PATH = ROOT / "tiny_oai_multimodal_5patients.csv"
OUT_DIR = ROOT / "data" / "oai_tiny"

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


def load_image(path, image_size=192):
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

    return transform(image)


def save_split(df, name):
    images = [load_image(p) for p in df["image_path"]]
    images = torch.stack(images)

    tabular = df[TABULAR_COLS].astype(float)
    tabular = tabular.fillna(tabular.mean(numeric_only=True))
    tabular = (tabular - tabular.mean()) / tabular.std().replace(0, 1)

    labels = torch.tensor(df["target_high_pain"].astype(int).values, dtype=torch.long)

    torch.save(images, OUT_DIR / f"oai_tiny_{name}_images.pt")
    tabular.to_csv(OUT_DIR / f"oai_tiny_{name}_tabular.csv", index=False, header=False)
    torch.save(labels, OUT_DIR / f"oai_tiny_{name}_labels.pt")

    print(name, images.shape, tabular.shape, labels.tolist())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    df = df.dropna(subset=["image_path", "target_high_pain"])

    # Deterministic tiny split. With 10 knee rows: 8 train, 2 val.
    train = df.iloc[:-2].copy()
    val = df.iloc[-2:].copy()

    save_split(train, "train")
    save_split(val, "val")

    # Continuous features: length 1 means "do not one-hot this field".
    torch.save(torch.ones(len(TABULAR_COLS), dtype=torch.long), OUT_DIR / "oai_tiny_tabular_lengths.pt")

    print("Saved MMCL tiny OAI files to:", OUT_DIR)


if __name__ == "__main__":
    main()