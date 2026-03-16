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
):
    history: List[Dict[str, float]] = []
    best_state = None
    best_score = float("inf")

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, loaders["train"], optimizer, loss_fn, device)
        val_metrics = evaluate(model, loaders["val"], loss_fn, device, tolerance=tolerance)

        if scheduler is not None and hasattr(scheduler, "step"):
            try:
                scheduler.step(val_metrics["mae"])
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
            f"val_acc@tol={val_metrics['accuracy_at_tolerance']:.4f}"
        )

        if val_metrics["mae"] < best_score:
            best_score = val_metrics["mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    return history, best_state
