#!/usr/bin/env python3

from pathlib import Path
import re

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OAI_ROOT = Path("/vol/miltank/projects/practical_sose26/Osteoarthritis/OAICompleteData_ASCII")

IMAGE_INVENTORY = ROOT / "data/oai_1year_image_inventory.csv"
CLINICAL_TXT = OAI_ROOT / "AllClinical01.txt"
OUTPUT = ROOT / "data/oai_1year_manifest.csv"

MISSING_VALUES = {"", "M", "I"}


def is_missing_value(x):
    if pd.isna(x):
        return True
    x = str(x).strip()
    return (
        x in MISSING_VALUES
        or x.startswith(".:")
        or x.startswith(".M:")
        or x.startswith(".I:")
    )


def to_number(x):
    if is_missing_value(x):
        return np.nan

    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)", str(x))
    if not m:
        return np.nan

    return float(m.group(1))


def read_oai_txt(path):
    return pd.read_csv(
        path,
        sep="|",
        dtype=str,
        low_memory=False,
        keep_default_na=False,
    )


def pick_first_existing(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def main():
    images = pd.read_csv(IMAGE_INVENTORY, dtype={"ID": str})
    clinical = read_oai_txt(CLINICAL_TXT)
    clinical["ID"] = clinical["ID"].astype(str)

    keep = ["ID"]

    wanted = [
        "V01WOMKPR", "V01WOMKPL",
        "V01WOMTSR", "V01WOMTSL",
        "V01KOOSKPR", "V01KOOSKPL",
        "V01PMRKRCV", "V01PMLKRCV",
        "V01BMI", "P01BMI", "V00BMI",
        "V01AGE", "P01AGE", "V00AGE",
        "P02SEX", "SEX",
    ]

    keep += [c for c in wanted if c in clinical.columns]
    clinical = clinical[keep].copy()

    merged = images.merge(clinical, on="ID", how="inner")

    # One patient-level row from bilateral image.
    # For side-specific pain fields, average right and left where available.
    pairs = {
        "womac_pain": ["V01WOMKPR", "V01WOMKPL"],
        "womac_total": ["V01WOMTSR", "V01WOMTSL"],
        "koos_pain": ["V01KOOSKPR", "V01KOOSKPL"],
        "nrs_pain": ["V01PMRKRCV", "V01PMLKRCV"],
    }

    for out_col, cols in pairs.items():
        existing = [c for c in cols if c in merged.columns]
        if existing:
            values = merged[existing].applymap(to_number)
            merged[out_col] = values.mean(axis=1)
        else:
            merged[out_col] = np.nan

    for out_col, candidates in {
        "bmi": ["V01BMI", "P01BMI", "V00BMI"],
        "age": ["V01AGE", "P01AGE", "V00AGE"],
        "sex": ["P02SEX", "SEX"],
    }.items():
        col = pick_first_existing(merged, candidates)
        merged[out_col] = merged[col].map(to_number) if col else np.nan

    required = [
        "local_path",
        "womac_pain",
        "womac_total",
        "koos_pain",
        "nrs_pain",
        "bmi",
        "age",
    ]

    before = len(merged)
    merged = merged.dropna(subset=required).copy()
    after = len(merged)

    # Toy binary target for now. Later we can replace this with KL grade,
    # pain progression, WOMAC regression, etc.
    median_pain = merged["womac_pain"].median()
    merged["target_high_pain"] = (merged["womac_pain"] >= median_pain).astype(int)

    out_cols = [
        "ID",
        "visit",
        "modality",
        "exam_date",
        "local_path",
        "womac_pain",
        "womac_total",
        "koos_pain",
        "nrs_pain",
        "bmi",
        "age",
        "sex",
        "target_high_pain",
    ]

    merged[out_cols].to_csv(OUTPUT, index=False)

    print(f"Image rows: {len(images)}")
    print(f"Merged image+clinical rows: {before}")
    print(f"Usable complete rows: {after}")
    print(f"Dropped incomplete rows: {before - after}")
    print("Target counts:")
    print(merged["target_high_pain"].value_counts(dropna=False))
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()