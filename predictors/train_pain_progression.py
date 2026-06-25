#!/usr/bin/env python3

import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from predictors.pain_progression_mlp import PainProgressionMLP


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data/oai_pain_progression_manifest.csv"
DEFAULT_RUNS_DIR = ROOT / "runs/predictor"
TARGET_COL = "target_pain_worse"
DEFAULT_FEATURE_COLS = [
    "womac_pain_y1",
    "womac_total_y1",
    "koos_pain_y1",
    "nrs_pain_y1",
    "bmi_y1",
    "age_y1",
    "sex_y1",
]


def default_run_name():
    job_id = os.environ.get("SLURM_JOB_ID")
    if job_id:
        return f"{job_id}"
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def resolve_out_dir(out_dir):
    if out_dir is not None:
        return out_dir
    return DEFAULT_RUNS_DIR / default_run_name()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_hidden_dims(value):
    if not value:
        return ()
    return tuple(int(v.strip()) for v in value.split(",") if v.strip())


def pick_feature_cols(df, requested_cols):
    cols = []
    for col in requested_cols:
        if col not in df.columns:
            print(f"Skipping missing feature column: {col}")
            continue
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().sum() == 0:
            print(f"Skipping all-missing feature column: {col}")
            continue
        cols.append(col)
    return cols


def make_splits(df, seed, train_size=0.70, val_size=0.15):
    ids = np.arange(len(df))
    y = df[TARGET_COL].astype(int).values

    train_idx, temp_idx = train_test_split(
        ids,
        train_size=train_size,
        random_state=seed,
        stratify=y,
    )

    temp_y = y[temp_idx]
    relative_val_size = val_size / (1.0 - train_size)
    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=relative_val_size,
        random_state=seed,
        stratify=temp_y,
    )

    split = np.full(len(df), "", dtype=object)
    split[train_idx] = "train"
    split[val_idx] = "val"
    split[test_idx] = "test"
    return split


def fit_preprocessor(train_df, feature_cols):
    train_x = train_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    means = train_x.mean()
    stds = train_x.std().replace(0, 1)
    stds = stds.fillna(1)
    means = means.fillna(0)
    return means, stds


def transform_features(df, feature_cols, means, stds):
    x = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    x = x.fillna(means)
    x = (x - means) / stds
    return torch.tensor(x.values, dtype=torch.float32)


def make_loader(df, feature_cols, means, stds, batch_size, shuffle):
    x = transform_features(df, feature_cols, means, stds)
    y = torch.tensor(df[TARGET_COL].astype(float).values, dtype=torch.float32)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


def evaluate(model, loader, device):
    model.eval()
    all_logits = []
    all_targets = []
    total_loss = 0.0
    criterion = torch.nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * len(y)
            all_logits.append(logits.detach().cpu())
            all_targets.append(y.detach().cpu())

    logits = torch.cat(all_logits).numpy()
    targets = torch.cat(all_targets).numpy().astype(int)
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "loss": total_loss / len(targets),
        "accuracy": accuracy_score(targets, preds),
    }
    try:
        metrics["auc"] = roc_auc_score(targets, probs)
    except ValueError:
        metrics["auc"] = float("nan")

    tn, fp, fn, tp = confusion_matrix(targets, preds, labels=[0, 1]).ravel()
    metrics.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dims", type=str, default="64,32")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()

    set_seed(args.seed)
    args.out_dir = resolve_out_dir(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=False)

    df = pd.read_csv(args.manifest, dtype={"ID": str})
    df = df.dropna(subset=[TARGET_COL]).copy()
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    feature_cols = pick_feature_cols(df, DEFAULT_FEATURE_COLS)
    if not feature_cols:
        raise ValueError("No usable feature columns found.")

    df["split"] = make_splits(df, args.seed)
    split_path = args.out_dir / "pain_progression_splits.csv"
    df[["ID", "split", TARGET_COL] + feature_cols].to_csv(split_path, index=False)

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    means, stds = fit_preprocessor(train_df, feature_cols)
    train_loader = make_loader(train_df, feature_cols, means, stds, args.batch_size, shuffle=True)
    val_loader = make_loader(val_df, feature_cols, means, stds, args.batch_size, shuffle=False)
    test_loader = make_loader(test_df, feature_cols, means, stds, args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PainProgressionMLP(
        input_dim=len(feature_cols),
        hidden_dims=parse_hidden_dims(args.hidden_dims),
        dropout=args.dropout,
    ).to(device)

    y_train = train_df[TARGET_COL].astype(float).values
    positives = float(y_train.sum())
    negatives = float(len(y_train) - positives)
    pos_weight = torch.tensor([negatives / max(positives, 1.0)], dtype=torch.float32).to(device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_auc = -float("inf")
    best_epoch = -1
    epochs_without_improvement = 0
    history = []

    print("Run directory:", args.out_dir)
    print("Rows:", {"train": len(train_df), "val": len(val_df), "test": len(test_df)})
    print("Train target counts:", train_df[TARGET_COL].value_counts().sort_index().to_dict())
    print("Val target counts:", val_df[TARGET_COL].value_counts().sort_index().to_dict())
    print("Test target counts:", test_df[TARGET_COL].value_counts().sort_index().to_dict())
    print("Features:", feature_cols)
    print("Device:", device)

    for epoch in range(args.epochs):
        model.train()
        train_loss_sum = 0.0
        train_n = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * len(y)
            train_n += len(y)

        train_metrics = evaluate(model, train_loader, device)
        val_metrics = evaluate(model, val_loader, device)

        row = {
            "epoch": epoch,
            "train_optimized_loss": train_loss_sum / train_n,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)

        print(
            f"epoch={epoch:03d} "
            f"train_loss={row['train_loss']:.4f} train_auc={row['train_auc']:.4f} "
            f"val_loss={row['val_loss']:.4f} val_auc={row['val_auc']:.4f} "
            f"val_acc={row['val_accuracy']:.4f}"
        )

        current_auc = val_metrics["auc"]
        if np.isnan(current_auc):
            current_auc = -val_metrics["loss"]

        if current_auc > best_auc:
            best_auc = current_auc
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "feature_cols": feature_cols,
                    "means": means.to_dict(),
                    "stds": stds.to_dict(),
                    "args": vars(args),
                    "best_epoch": best_epoch,
                    "best_val_auc": float(val_metrics["auc"]),
                },
                args.out_dir / "best_model.pt",
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
            break

    pd.DataFrame(history).to_csv(args.out_dir / "metrics.csv", index=False)

    ckpt = torch.load(args.out_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = evaluate(model, test_loader, device)

    summary = {
        "best_epoch": int(best_epoch),
        "best_val_auc": float(ckpt["best_val_auc"]),
        "test_metrics": test_metrics,
        "feature_cols": feature_cols,
        "split_path": str(split_path),
    }
    with (args.out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print("Best epoch:", best_epoch)
    print("Test metrics:", test_metrics)
    print("Saved artifacts to:", args.out_dir)


if __name__ == "__main__":
    main()
