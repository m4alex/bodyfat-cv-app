from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch

from .metrics import compute_regression_metrics


@torch.no_grad()
def collect_predictions(model, dataloader, device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_targets = []
    all_preds = []
    for front, side, meta, target in dataloader:
        front = front.to(device)
        side = side.to(device)
        meta = meta.to(device)
        pred = model(front, side, meta)
        all_targets.append(target.detach().cpu().numpy())
        all_preds.append(pred.detach().cpu().numpy())
    return np.concatenate(all_targets), np.concatenate(all_preds)


def train_one_epoch(model, dataloader, optimizer, loss_fn, device) -> Dict[str, float]:
    model.train()
    running_loss = 0.0
    total = 0
    for front, side, meta, target in dataloader:
        front = front.to(device)
        side = side.to(device)
        meta = meta.to(device)
        target = target.to(device)

        optimizer.zero_grad(set_to_none=True)
        pred = model(front, side, meta)
        loss = loss_fn(pred, target)
        loss.backward()
        optimizer.step()

        running_loss += float(loss.item()) * front.size(0)
        total += front.size(0)

    return {"loss": running_loss / max(total, 1)}


@torch.no_grad()
def evaluate(model, dataloader, loss_fn, device, tolerance: float = 2.0) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    total = 0
    all_targets = []
    all_preds = []

    for front, side, meta, target in dataloader:
        front = front.to(device)
        side = side.to(device)
        meta = meta.to(device)
        target = target.to(device)
        pred = model(front, side, meta)
        loss = loss_fn(pred, target)
        running_loss += float(loss.item()) * front.size(0)
        total += front.size(0)
        all_targets.append(target.detach().cpu().numpy())
        all_preds.append(pred.detach().cpu().numpy())

    targets = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.float32)
    preds = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.float32)
    metrics = compute_regression_metrics(targets, preds, tolerance=tolerance)
    metrics["loss"] = running_loss / max(total, 1)
    return metrics


def fit(
    model,
    loaders,
    optimizer,
    loss_fn,
    device,
    epochs: int,
    tolerance: float = 2.0,
    scheduler=None,
    early_stopping_patience: int = 7,
    early_stopping_metric: str = "mae",
):
    history: List[Dict[str, float]] = []
    best_state = None
    best_epoch = 0
    best_score = float("inf")
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, loaders["train"], optimizer, loss_fn, device)
        val_metrics = evaluate(model, loaders["val"], loss_fn, device, tolerance=tolerance)

        if scheduler is not None and hasattr(scheduler, "step"):
            try:
                scheduler.step(val_metrics[early_stopping_metric])
            except TypeError:
                scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"val_mae={val_metrics['mae']:.4f} | "
            f"val_rmse={val_metrics['rmse']:.4f} | "
            f"val_corr={val_metrics['corr']:.4f} | "
            f"val_acc@tol={val_metrics['accuracy_at_tolerance']:.4f}"
        )

        current_score = float(val_metrics[early_stopping_metric])
        if current_score < best_score:
            best_score = current_score
            best_epoch = epoch
            stale_epochs = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale_epochs += 1
            if stale_epochs >= early_stopping_patience:
                print(
                    f"Early stopping triggered at epoch {epoch} after {stale_epochs} stale epoch(s). "
                    f"Best epoch={best_epoch} with val_{early_stopping_metric}={best_score:.4f}"
                )
                break

    return {
        "history": history,
        "best_state": best_state,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "stopped_early": stale_epochs >= early_stopping_patience,
    }