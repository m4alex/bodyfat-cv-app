from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from data.measurement_datasets import MeasurementTargetNormalizer


def masked_huber_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    """
    Calculates the Huber Loss but only for values where the mask is 1
    Huber loss is less sensitive to outliers than squared error loss
    """
    #1. Calculate loss for every single output
    loss = torch.nn.functional.huber_loss(pred, target, reduction="none", delta=delta)

    #2. Zero out losses for missing data
    masked = loss * mask

    #3. Average the loss based on the number of valid items
    denom = torch.clamp(mask.sum(), min=1.0)
    return masked.sum() / denom


@torch.no_grad()
def collect_measurement_predictions(model, dataloader, device, normalizer: MeasurementTargetNormalizer):
    """
    Inference helper: Gets raw predictions for an entire dataset
    """
    model.eval()
    all_pred_norm = []
    all_target_raw = []
    all_mask = []

    for front, side, meta, target_norm, target_mask, target_raw in dataloader:
        front = front.to(device)
        side = side.to(device)
        meta = meta.to(device)

        #Get prediction in the normalized space 
        pred_norm = model(front, side, meta)
        
        all_pred_norm.append(pred_norm.detach().cpu().numpy())
        all_target_raw.append(target_raw.detach().cpu().numpy())
        all_mask.append(target_mask.detach().cpu().numpy())

    #Combine all batches
    pred_norm = np.concatenate(all_pred_norm, axis=0)
    target_raw = np.concatenate(all_target_raw, axis=0)
    mask = np.concatenate(all_mask, axis=0)

    #Use the normalizer to turn 0.5 back into then norm 
    pred_raw = normalizer.inverse_transform(pred_norm)
    return target_raw, pred_raw, mask

@torch.no_grad()
def evaluate_measurement_model(model, dataloader, loss_fn, device, normalizer: MeasurementTargetNormalizer) -> Dict[str, object]:
    """
    Detailed evalution: Calculates MAE and RMSE for each individual measurement type
    """
    model.eval()
    running_loss = 0.0
    total_items = 0
    all_target_raw = []
    all_pred_raw = []
    all_mask = []

    for front, side, meta, target_norm, target_mask, target_raw in dataloader:
        front = front.to(device)
        side = side.to(device)
        meta = meta.to(device)
        target_norm = target_norm.to(device)
        target_mask = target_mask.to(device)

        #Prediction and loss calculation
        pred_norm = model(front, side, meta)
        loss = loss_fn(pred_norm, target_norm, target_mask)
        running_loss += float(loss.item()) * front.size(0)
        total_items += front.size(0)

        #Convert predictions back to original units for human-readable metrics
        pred_raw = normalizer.inverse_transform(pred_norm.detach().cpu().numpy())
        all_target_raw.append(target_raw.detach().cpu().numpy())
        all_pred_raw.append(pred_raw)
        all_mask.append(target_mask.detach().cpu().numpy())

    #Flatten the collected results
    targets = np.concatenate(all_target_raw, axis=0) if all_target_raw else np.zeros((0, len(normalizer.target_names)), dtype=np.float32)
    preds = np.concatenate(all_pred_raw, axis=0) if all_pred_raw else np.zeros((0, len(normalizer.target_names)), dtype=np.float32)
    masks = np.concatenate(all_mask, axis=0) if all_mask else np.zeros((0, len(normalizer.target_names)), dtype=np.float32)

    per_target: Dict[str, Dict[str, float]] = {}
    maes: List[float] = []
    rmses: List[float] = []

    #Calculate mertrics for each measurement 
    for i, name in enumerate(normalizer.target_names):
        valid = masks[:, i] > 0.5 #Find where this specific measurement exists
        if int(valid.sum()) == 0:
            per_target[name] = {"count": 0, "mae": float("nan"), "rmse": float("nan")}
            continue

        #Error in raw units
        err = preds[valid, i] - targets[valid, i]
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        maes.append(mae)
        rmses.append(rmse)
        per_target[name] = {"count": int(valid.sum()), "mae": mae, "rmse": rmse}

    return {
        "loss": running_loss / max(total_items, 1),
        "mean_mae": float(np.mean(maes)) if maes else float("nan"),
        "mean_rmse": float(np.mean(rmses)) if rmses else float("nan"),
        "per_target": per_target,
    }

def train_one_epoch_measurements(model, dataloader, optimizer, loss_fn, device) -> Dict[str, float]:
    """
    Standard training step for one epoch, using the masked loss function
    """
    model.train()
    running_loss = 0.0
    total = 0

    for front, side, meta, target_norm, target_mask, target_raw in dataloader:
        #target_raw isnt used for training, only terget_norm 
        del target_raw
        front = front.to(device)
        side = side.to(device)
        meta = meta.to(device)
        target_norm = target_norm.to(device)
        target_mask = target_mask.to(device)

        optimizer.zero_grad(set_to_none=True)
        pred = model(front, side, meta)
        loss = loss_fn(pred, target_norm, target_mask)
        loss.backward()
        optimizer.step()

        running_loss += float(loss.item()) * front.size(0)
        total += front.size(0)

    return {"loss": running_loss / max(total, 1)}

def fit_measurement_model(
    model,
    loaders,
    optimizer,
    device,
    normalizer: MeasurementTargetNormalizer,
    epochs: int,
    scheduler=None,
    early_stopping_patience: int = 7,
):
    """
    The orchstartor that runs training and evaluation for multiple epochs
    Monitors 'mean_mae' across all measurements to devide on early stopping
    """
    history: List[Dict[str, float]] = []
    best_state = None
    best_epoch = 0
    best_score = float("inf")
    stale_epochs = 0

    #We use our masked huber loss 
    loss_fn = masked_huber_loss

    for epoch in range(1, epochs + 1):
        #Pass 1: Training
        train_metrics = train_one_epoch_measurements(model, loaders["train"], optimizer, loss_fn, device)

        #Pass 2: Validation
        val_metrics = evaluate_measurement_model(model, loaders["val"], loss_fn, device, normalizer)

        #LR scheduling based on validation MAE
        if scheduler is not None and hasattr(scheduler, "step"):
            scheduler.step(val_metrics["mean_mae"])

        #Record and print history
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "val_mean_mae": val_metrics["mean_mae"],
            "val_mean_rmse": val_metrics["mean_rmse"],
        }
        history.append(row)
        print(
            f"[stage1] Epoch {epoch}/{epochs} | train_loss={train_metrics['loss']:.4f} | "
            f"val_mean_mae={val_metrics['mean_mae']:.4f} | val_mean_rmse={val_metrics['mean_rmse']:.4f}"
        )

        #Model Checkpointing & early stopping
        current_score = float(val_metrics["mean_mae"])
        if current_score < best_score:
            best_score = current_score
            best_epoch = epoch
            stale_epochs = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale_epochs += 1
            if stale_epochs >= early_stopping_patience:
                print(
                    f"[stage1] Early stopping at epoch {epoch}; best epoch={best_epoch} with val_mean_mae={best_score:.4f}"
                )
                break

    return {
        "history": history,
        "best_state": best_state,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "stopped_early": stale_epochs >= early_stopping_patience,
    }
