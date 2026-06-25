#!/usr/bin/env python3

from pathlib import Path
import re

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OAI_ROOT = Path("/vol/miltank/projects/practical_sose26/Osteoarthritis/OAICompleteData_ASCII")

# Use this as the cohort anchor so the MLP starts from the same patients/rows
# as the current OAI 1-year MMCL data.
OAI_1YEAR_MANIFEST = ROOT / "data/oai_1year_manifest.csv"

CLINICAL_FILES = {
    "y1": OAI_ROOT / "AllClinical01.txt",
    "y2": OAI_ROOT / "AllClinical02.txt",
    "y3": OAI_ROOT / "AllClinical03.txt",
}

OUTPUT = ROOT / "data/oai_pain_progression_manifest.csv"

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

    # OAI values are sometimes coded like "1: description".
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


def first_existing(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    return None


def mean_side_values(df, right_candidates, left_candidates):
    cols = []
    right = first_existing(df, right_candidates)
    left = first_existing(df, left_candidates)
    if right:
        cols.append(right)
    if left:
        cols.append(left)

    if not cols:
        return pd.Series(np.nan, index=df.index)

    return df[cols].applymap(to_number).mean(axis=1)


def add_visit_features(clinical, visit_prefix, suffix):
    clinical = clinical.copy()
    clinical["ID"] = clinical["ID"].astype(str)

    out = pd.DataFrame({"ID": clinical["ID"]})

    out[f"womac_pain_{suffix}"] = mean_side_values(
        clinical,
        [f"{visit_prefix}WOMKPR"],
        [f"{visit_prefix}WOMKPL"],
    )
    out[f"womac_total_{suffix}"] = mean_side_values(
        clinical,
        [f"{visit_prefix}WOMTSR"],
        [f"{visit_prefix}WOMTSL"],
    )
    out[f"koos_pain_{suffix}"] = mean_side_values(
        clinical,
        [f"{visit_prefix}KOOSKPR"],
        [f"{visit_prefix}KOOSKPL"],
    )
    out[f"nrs_pain_{suffix}"] = mean_side_values(
        clinical,
        [f"{visit_prefix}PMRKRCV", f"{visit_prefix}P7RKRCV"],
        [f"{visit_prefix}PMLKRCV", f"{visit_prefix}P7LKRCV"],
    )

    bmi_col = first_existing(clinical, [f"{visit_prefix}BMI", "P01BMI", "V00BMI"])
    age_col = first_existing(clinical, [f"{visit_prefix}AGE", "P01AGE", "V00AGE"])
    sex_col = first_existing(clinical, ["P02SEX", "SEX"])

    out[f"bmi_{suffix}"] = clinical[bmi_col].map(to_number) if bmi_col else np.nan
    out[f"age_{suffix}"] = clinical[age_col].map(to_number) if age_col else np.nan
    out[f"sex_{suffix}"] = clinical[sex_col].map(to_number) if sex_col else np.nan

    return out


def main():
    base = pd.read_csv(OAI_1YEAR_MANIFEST, dtype={"ID": str})
    # Use only the patient cohort from the MMCL manifest. The standalone MLP
    # predictor is tabular-only, so image paths are intentionally excluded.
    base = base[["ID"]].copy()

    visits = []
    for suffix, path in CLINICAL_FILES.items():
        visit_prefix = "V" + suffix[1:].zfill(2)
        clinical = read_oai_txt(path)
        visits.append(add_visit_features(clinical, visit_prefix, suffix))

    merged = base
    for visit_df in visits:
        merged = merged.merge(visit_df, on="ID", how="inner")

    before = len(merged)

    input_cols = [
        "womac_pain_y1",
        "womac_total_y1",
        "koos_pain_y1",
        "nrs_pain_y1",
        "bmi_y1",
        "age_y1",
    ]

    target_required = ["nrs_pain_y1", "nrs_pain_y2", "nrs_pain_y3"]
    merged = merged.dropna(subset=input_cols + target_required).copy()

    merged["nrs_pain_max_followup"] = merged[["nrs_pain_y2", "nrs_pain_y3"]].max(axis=1)
    merged["nrs_pain_delta_max"] = merged["nrs_pain_max_followup"] - merged["nrs_pain_y1"]
    merged["target_pain_worse"] = (merged["nrs_pain_delta_max"] > 1.0).astype(int)

    out_cols = [
        "ID",
        "womac_pain_y1",
        "womac_total_y1",
        "koos_pain_y1",
        "nrs_pain_y1",
        "bmi_y1",
        "age_y1",
        "sex_y1",
        "womac_pain_y2",
        "womac_total_y2",
        "koos_pain_y2",
        "nrs_pain_y2",
        "bmi_y2",
        "age_y2",
        "womac_pain_y3",
        "womac_total_y3",
        "koos_pain_y3",
        "nrs_pain_y3",
        "bmi_y3",
        "age_y3",
        "nrs_pain_max_followup",
        "nrs_pain_delta_max",
        "target_pain_worse",
    ]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    merged[out_cols].to_csv(OUTPUT, index=False)

    print(f"Base OAI 1-year rows: {len(base)}")
    print(f"Merged clinical rows: {before}")
    print(f"Usable progression rows: {len(merged)}")
    print(f"Dropped incomplete rows: {before - len(merged)}")
    print("Target counts:")
    print(merged["target_pain_worse"].value_counts(dropna=False).sort_index())
    print("Target rate:", round(float(merged["target_pain_worse"].mean()), 4))
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
