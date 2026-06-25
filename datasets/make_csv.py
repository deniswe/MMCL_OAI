#!/usr/bin/env python3

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


MISSING_VALUES = {"", "M", "I"}


def is_missing_value(x) -> bool:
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
    # OAI values are sometimes coded like "1: description".
    # This extracts the leading number.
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


def extract_patient_id_from_path(filepath: str) -> str:
    """
    Robust version of your current path parser.

    Example path:
    /home/aio/Downloads/Package_1234165/image03/00m/0.E.1/9842266/20051006/01134104.tar.gz
    """
    parts = Path(filepath).parts

    # OAI IDs are usually 7-digit numeric strings beginning with 9.
    candidates = [p for p in parts if re.fullmatch(r"9\d{6}", p)]
    if not candidates:
        raise ValueError(f"Could not find OAI-style patient ID in path: {filepath}")

    return candidates[0]


def load_bilateral_xray_json(json_path):
    with open(json_path, "r") as f:
        imaging_data = json.load(f)

    key = "Bilateral PA Fixed Flexion Knee"
    if key not in imaging_data:
        raise KeyError(
            f"Could not find '{key}' in JSON. Available keys: {list(imaging_data.keys())}"
        )

    rows = []
    for image_path in imaging_data[key]:
        patient_id = extract_patient_id_from_path(image_path)

        rows.append({
            "ID": patient_id,
            "SIDE": 1,
            "side": "right",
            "image_path": image_path,
        })
        rows.append({
            "ID": patient_id,
            "SIDE": 2,
            "side": "left",
            "image_path": image_path,
        })

    return pd.DataFrame(rows)


def pick_existing_columns(df: pd.DataFrame, wanted: list[str]) -> list[str]:
    lower_map = {c.lower(): c for c in df.columns}
    found = []
    for c in wanted:
        actual = lower_map.get(c.lower())
        if actual is not None:
            found.append(actual)
    return found


def add_side_specific_clinical_features(clinical: pd.DataFrame) -> pd.DataFrame:
    """
    Convert AllClinical01 from one row per patient into useful patient-level columns.
    Then the merge with SIDE decides whether to use R or L.
    """
    clinical = clinical.copy()
    clinical["ID"] = clinical["ID"].astype(str)

    wanted = [
        "ID",

        # right/left WOMAC pain
        "V01WOMKPR", "V01WOMKPL",

        # right/left WOMAC total
        "V01WOMTSR", "V01WOMTSL",

        # right/left KOOS pain
        "V01KOOSKPR", "V01KOOSKPL",

        # right/left numeric pain rating
        "V01PMRKRCV", "V01PMLKRCV",

        # patient-level covariates; not every release has same names
        "V01BMI", "P01BMI", "V00BMI",
        "V01AGE", "P01AGE", "V00AGE",
        "P02SEX", "SEX",
    ]

    existing = pick_existing_columns(clinical, wanted)
    clinical = clinical[existing].copy()

    return clinical


def side_value(row, right_col, left_col):
    if row["SIDE"] == 1:
        return row.get(right_col, np.nan)
    if row["SIDE"] == 2:
        return row.get(left_col, np.nan)
    return np.nan


def build_dataset(
    xray_json,
    allclinical01_txt,
    output_csv,
    n_patients=3,
):
    imaging = load_bilateral_xray_json(xray_json)
    clinical = read_oai_txt(allclinical01_txt)
    clinical = add_side_specific_clinical_features(clinical)

    merged = imaging.merge(clinical, on="ID", how="inner")

    # Normalize clinical values into clean columns.
    # Use .get so the script survives if a column is absent.
    merged["womac_pain"] = merged.apply(
        lambda r: side_value(r, "V01WOMKPR", "V01WOMKPL"), axis=1
    )
    merged["womac_total"] = merged.apply(
        lambda r: side_value(r, "V01WOMTSR", "V01WOMTSL"), axis=1
    )
    merged["koos_pain"] = merged.apply(
        lambda r: side_value(r, "V01KOOSKPR", "V01KOOSKPL"), axis=1
    )
    merged["nrs_pain"] = merged.apply(
        lambda r: side_value(r, "V01PMRKRCV", "V01PMLKRCV"), axis=1
    )

    # BMI/age/sex may have different names depending on what you downloaded.
    for out_col, candidates in {
        "bmi": ["V01BMI", "P01BMI", "V00BMI"],
        "age": ["V01AGE", "P01AGE", "V00AGE"],
        "sex": ["P02SEX", "SEX"],
    }.items():
        existing = [c for c in candidates if c in merged.columns]
        merged[out_col] = merged[existing[0]] if existing else np.nan

    numeric_cols = ["womac_pain", "womac_total", "koos_pain", "nrs_pain", "bmi", "age"]
    for c in numeric_cols:
        merged[c] = merged[c].map(to_number)

    # Keep rows that have at least the image and one good target.
    merged = merged.dropna(subset=["womac_pain"])

    # Create a toy binary target.
    # For a real experiment, prefer KL grade >= 2 from kxr_sq_bu01.txt.
    median_pain = merged["womac_pain"].median()
    merged["target_high_pain"] = (merged["womac_pain"] >= median_pain).astype(int)

    # Pick n patients with both knees when possible.
    patient_counts = merged.groupby("ID")["SIDE"].nunique()
    good_patient_ids = patient_counts[patient_counts >= 2].index.tolist()

    if len(good_patient_ids) < n_patients:
        good_patient_ids = merged["ID"].drop_duplicates().tolist()

    selected_ids = good_patient_ids[:n_patients]

    tiny = merged[merged["ID"].isin(selected_ids)].copy()

    keep_cols = [
        "ID",
        "SIDE",
        "side",
        "image_path",
        "womac_pain",
        "womac_total",
        "koos_pain",
        "nrs_pain",
        "bmi",
        "age",
        "sex",
        "target_high_pain",
    ]

    tiny = tiny[[c for c in keep_cols if c in tiny.columns]]
    tiny.to_csv(output_csv, index=False)

    print(f"Saved: {output_csv}")
    print(f"Patients: {tiny['ID'].nunique()}")
    print(f"Rows/knees: {len(tiny)}")
    print(tiny.head(20))

    return tiny


if __name__ == "__main__":
    build_dataset(
        xray_json="/vol/miltank/users/wden/ContLearn/MMCL-Tabular-Imaging/datasets/imaging_modalities.json",
        allclinical01_txt="/vol/miltank/projects/practical_sose26/Osteoarthritis/OAICompleteData_ASCII/AllClinical01.txt",
        output_csv="/vol/miltank/users/wden/ContLearn/MMCL-Tabular-Imaging/tiny_oai_multimodal_5patients.csv",
        n_patients=5,
    )
