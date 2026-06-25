#!/usr/bin/env python3

from pathlib import Path
import argparse
import csv
import json
import sys
import site

repo_root = Path(__file__).resolve().parent

# Remove only the script directory so local ./wandb/ does not shadow installed wandb.
if str(repo_root) in sys.path:
    sys.path.remove(str(repo_root))

# Make sure conda site-packages stays visible.
for p in site.getsitepackages():
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from wandb.sdk.internal.datastore import DataStore
from wandb.proto import wandb_internal_pb2

def parse_value(value_json):
    try:
        return json.loads(value_json)
    except Exception:
        return value_json


def export_wandb_history(wandb_file, out_csv):
    ds = DataStore()
    ds.open_for_scan(str(wandb_file))

    rows = []

    while True:
        data = ds.scan_data()
        if data is None:
            break

        record = wandb_internal_pb2.Record()
        record.ParseFromString(data)

        if not record.HasField("history"):
            continue

        row = {}
        for item in record.history.item:
            row[item.key] = parse_value(item.value_json)

        if row:
            rows.append(row)

    keys = sorted({k for row in rows for k in row.keys()})

    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    return out_csv


def plot_metric_group(df, metrics, title, out_path):
    plt.figure(figsize=(10, 6))

    for metric in metrics:
        if metric not in df.columns:
            print(f"Skipping missing metric: {metric}")
            continue

        tmp = df[["epoch", metric]].dropna()
        if tmp.empty:
            print(f"Skipping empty metric: {metric}")
            continue

        tmp = tmp.groupby("epoch", as_index=False)[metric].mean()
        plt.plot(tmp["epoch"], tmp[metric], marker="o", linewidth=1.5, label=metric)

    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

    print(f"Saved plot: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--wandb-file",
        type=Path,
        required=True,
        help="Path to the local .wandb file",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("plots"),
        help="Directory for CSV and plots",
    )
    parser.add_argument(
        "--format",
        choices=["pdf", "jpg", "jpeg", "png"],
        default="pdf",
    )

    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = args.out_dir / "wandb_history.csv"
    export_wandb_history(args.wandb_file, out_csv)

    df = pd.read_csv(out_csv)

    plot_metric_group(
        df,
        [
            "multimodal.train.loss",
            "multimodal.val.loss",
        ],
        "MMCL Loss",
        args.out_dir / f"mmcl_loss.{args.format}",
    )

    plot_metric_group(
        df,
        [
            "multimodal.train.top1",
            "multimodal.val.top1",
            "multimodal.train.top5",
            "multimodal.val.top5",
        ],
        "MMCL Retrieval Metrics",
        args.out_dir / f"mmcl_retrieval.{args.format}",
    )

    plot_metric_group(
        df,
        [
            "classifier.train.accuracy",
            "classifier.val.accuracy",
            "classifier.train.auc",
            "classifier.val.auc",
        ],
        "Online Classifier Metrics",
        args.out_dir / f"classifier_metrics.{args.format}",
    )

    print(f"Saved CSV: {out_csv}")


if __name__ == "__main__":
    main()