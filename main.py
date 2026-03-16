from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from data.datasets import build_bodym_records, build_hf_records, make_dataloaders, split_records
from data.pseudo_labels import build_teacher_training_frame, load_measurement_model, train_measurement_to_bf_model
from models.architecture import BFRegressionModel, count_parameters
from training.engine import collect_predictions, evaluate, fit
from utils.plots import (
    plot_bland_altman,
    plot_error_by_target,
    plot_history,
    plot_prediction_scatter,
    plot_residual_histogram,
    plot_sample_inputs,
    plot_tolerance_bars,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dirs(output_dir: Path):
    (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    (output_dir / "artifacts").mkdir(parents=True, exist_ok=True)


def maybe_train_teacher(data_root: Path, output_dir: Path):
    teacher_dir = output_dir / "artifacts" / "measurement_to_bf"
    model_path = teacher_dir / "measurement_to_bf.joblib"
    if model_path.exists():
        return load_measurement_model(model_path), model_path

    teacher_df = build_teacher_training_frame(data_root)
    artifacts = train_measurement_to_bf_model(teacher_df, teacher_dir)
    print("Teacher measurement→BF model metrics:", artifacts.metrics)
    return load_measurement_model(artifacts.model_path), artifacts.model_path

def build_project_records(data_root: Path, teacher_model, output_dir: Path, disable_hf: bool) -> list:
    records = []

    bodym_root = data_root / "bodym"
    if bodym_root.exists():
        from data.datasets import load_bodym_dataframe
        from data.pseudo_labels import pseudo_label_bodym

        bodym_csv = output_dir / "artifacts" / "bodym_pseudo_labels.csv"

        if not bodym_csv.exists():
            bodym_df = load_bodym_dataframe(bodym_root)
            pseudo_label_bodym(bodym_df, teacher_model, output_csv=bodym_csv)
            print(f"Saved BodyM pseudo labels to: {bodym_csv}")

        bodym_records = build_bodym_records(bodym_root, pseudo_label_csv=bodym_csv)
        records.extend(bodym_records)
        print(f"BodyM records: {len(bodym_records)}")

    hf_root = data_root / "hf_body_measurements"
    if (not disable_hf) and hf_root.exists():
        try:
            hf_csv = output_dir / "artifacts" / "hf_pseudo_labels.csv"
            hf_records = build_hf_records(hf_root, teacher_model=teacher_model, output_csv=hf_csv)
            records.extend(hf_records)
            print(f"HF photo records: {len(hf_records)}")
        except Exception as e:
            print(f"HF dataset skipped: {e}")

    if not records:
        raise RuntimeError(
            "No training records could be built. Make sure BodyM is present, and optionally HF body measurements too."
        )
    return records

def save_training_summary(output_dir: Path, model: BFRegressionModel, history, test_metrics):
    summary = {
        "num_parameters": count_parameters(model),
        "history": history,
        "test_metrics": test_metrics,
    }
    path = output_dir / "artifacts" / "training_summary.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the reworked body-fat regression model without 3DPatBody.")
    parser.add_argument("--data_root", type=str, default="./datasets")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--disable_hf", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    ensure_dirs(output_dir)

    teacher_model, teacher_path = maybe_train_teacher(data_root, output_dir)
    print(f"Teacher model: {teacher_path}")

    records = build_project_records(data_root, teacher_model, output_dir, disable_hf=args.disable_hf)
    train_ds, val_ds, test_ds = split_records(records, val_size=0.15, test_size=0.15, seed=args.seed)
    loaders = make_dataloaders(train_ds, val_ds, test_ds, batch_size=args.batch_size, num_workers=args.num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BFRegressionModel().to(device)
    loss_fn = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)

    print(f"Using device: {device}")
    print(f"Trainable parameters: {count_parameters(model):,}")
    print(f"Train/Val/Test sizes: {len(train_ds)} / {len(val_ds)} / {len(test_ds)}")

    history, best_state = fit(
        model=model,
        loaders=loaders,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        epochs=args.epochs,
        tolerance=args.tolerance,
        scheduler=scheduler,
    )

    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt_path = output_dir / "checkpoints" / "best_model.pt"
    torch.save(model.state_dict(), ckpt_path)

    test_metrics = evaluate(model, loaders["test"], loss_fn, device, tolerance=args.tolerance)
    y_true, y_pred = collect_predictions(model, loaders["test"], device)

    print("\nFinal test metrics")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")

    figures_dir = output_dir / "figures"
    plot_history(history, figures_dir)
    plot_prediction_scatter(y_true, y_pred, figures_dir)
    plot_bland_altman(y_true, y_pred, figures_dir)
    plot_residual_histogram(y_true, y_pred, figures_dir)
    plot_error_by_target(y_true, y_pred, figures_dir)
    plot_tolerance_bars(y_true, y_pred, figures_dir)
    plot_sample_inputs(loaders["train"], figures_dir)

    summary_path = save_training_summary(output_dir, model, history, test_metrics)
    metrics_path = output_dir / "artifacts" / "test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    print(f"\nSaved checkpoint: {ckpt_path}")
    print(f"Saved figures to: {figures_dir}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
