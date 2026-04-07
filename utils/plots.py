from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from training.metrics import bland_altman


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_history(history: Sequence[Dict[str, float]], out_dir: str | Path) -> List[Path]:
    out_dir = ensure_dir(out_dir)
    df = pd.DataFrame(history)
    saved: List[Path] = []

    for y_col, filename, title in [
        (["train_loss", "val_loss"], "loss_curve.png", "Training / Validation Loss"),
        (["val_mae", "val_rmse"], "error_curves.png", "Validation MAE / RMSE"),
        (["val_corr", "val_accuracy_at_tolerance"], "quality_curves.png", "Validation Correlation / Accuracy"),
    ]:
        plt.figure(figsize=(8, 5))
        for col in y_col:
            if col in df:
                plt.plot(df["epoch"], df[col], label=col)
        plt.xlabel("Epoch")
        plt.ylabel("Value")
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        path = out_dir / filename
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()
        saved.append(path)

    return saved


def plot_prediction_scatter(y_true, y_pred, out_dir: str | Path) -> Path:
    out_dir = ensure_dir(out_dir)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.7)
    lo = min(float(y_true.min()), float(y_pred.min()))
    hi = max(float(y_true.max()), float(y_pred.max()))
    plt.plot([lo, hi], [lo, hi], linestyle="--")
    plt.xlabel("True BF%")
    plt.ylabel("Predicted BF%")
    plt.title("Predicted vs True Body Fat %")
    plt.grid(True, alpha=0.3)
    path = out_dir / "pred_vs_true.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_bland_altman(y_true, y_pred, out_dir: str | Path) -> Path:
    out_dir = ensure_dir(out_dir)
    ba = bland_altman(y_true, y_pred)

    plt.figure(figsize=(7, 5))
    plt.scatter(ba["mean"], ba["diff"], alpha=0.7)
    plt.axhline(ba["bias"], linestyle="-")
    plt.axhline(ba["loa_upper"], linestyle="--")
    plt.axhline(ba["loa_lower"], linestyle="--")
    plt.xlabel("Mean of Prediction and Target")
    plt.ylabel("Prediction - Target")
    plt.title("Bland–Altman Plot")
    plt.grid(True, alpha=0.3)
    path = out_dir / "bland_altman.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_residual_histogram(y_true, y_pred, out_dir: str | Path) -> Path:
    out_dir = ensure_dir(out_dir)
    residuals = np.asarray(y_pred) - np.asarray(y_true)
    plt.figure(figsize=(7, 5))
    plt.hist(residuals, bins=20)
    plt.xlabel("Residual (Pred - True)")
    plt.ylabel("Count")
    plt.title("Residual Histogram")
    plt.grid(True, alpha=0.3)
    path = out_dir / "residual_histogram.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_error_by_target(y_true, y_pred, out_dir: str | Path) -> Path:
    out_dir = ensure_dir(out_dir)
    y_true = np.asarray(y_true)
    abs_err = np.abs(np.asarray(y_pred) - y_true)
    plt.figure(figsize=(7, 5))
    plt.scatter(y_true, abs_err, alpha=0.7)
    plt.xlabel("True BF%")
    plt.ylabel("Absolute Error")
    plt.title("Absolute Error vs True Body Fat %")
    plt.grid(True, alpha=0.3)
    path = out_dir / "absolute_error_vs_target.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_tolerance_bars(y_true, y_pred, out_dir: str | Path, tolerances=(1.0, 2.0, 3.0, 5.0)) -> Path:
    out_dir = ensure_dir(out_dir)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    vals = [np.mean(np.abs(y_true - y_pred) <= t) for t in tolerances]

    plt.figure(figsize=(7, 5))
    plt.bar([str(t) for t in tolerances], vals)
    plt.xlabel("Tolerance (BF points)")
    plt.ylabel("Accuracy")
    plt.title("Tolerance-based Accuracy")
    plt.ylim(0.0, 1.0)
    plt.grid(True, axis="y", alpha=0.3)
    path = out_dir / "tolerance_accuracy.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path


def plot_sample_inputs(dataloader, out_dir: str | Path, max_items: int = 4) -> Path:
    out_dir = ensure_dir(out_dir)
    batch = next(iter(dataloader))
    front, side, meta, target = batch
    max_items = min(max_items, front.size(0))

    fig, axes = plt.subplots(max_items, 4, figsize=(10, 2.5 * max_items))
    if max_items == 1:
        axes = np.expand_dims(axes, 0)

    for i in range(max_items):
        items = [
            front[i, 0].numpy(),
            front[i, 1].numpy(),
            side[i, 0].numpy(),
            side[i, 1].numpy(),
        ]
        titles = ["Front Silhouette", "Front Pseudo-depth", "Side Silhouette", "Side Pseudo-depth"]
        for j, (img, title) in enumerate(zip(items, titles)):
            axes[i, j].imshow(img, cmap="gray")
            axes[i, j].set_title(f"{title}\nTarget={float(target[i]):.1f}")
            axes[i, j].axis("off")

    path = out_dir / "sample_inputs.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_per_source_metrics(per_source_metrics: Dict[str, Dict[str, float]], out_dir: str | Path) -> Path:
    out_dir = ensure_dir(out_dir)
    if not per_source_metrics:
        raise ValueError("per_source_metrics is empty")
    df = pd.DataFrame(per_source_metrics).T
    cols = [c for c in ["mae", "rmse", "corr"] if c in df.columns]
    plt.figure(figsize=(9, 5))
    x = np.arange(len(df.index))
    width = 0.22 if len(cols) > 1 else 0.5
    offsets = np.linspace(-width, width, num=len(cols)) if cols else [0.0]
    for off, col in zip(offsets, cols):
        plt.bar(x + off, df[col].values, width=width, label=col)
    plt.xticks(x, df.index, rotation=20, ha="right")
    plt.ylabel("Metric Value")
    plt.title("Per-source Test Metrics")
    if cols:
        plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    path = out_dir / "per_source_metrics.png"
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    return path