from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch

from .metrics import compute_regression_metrics


@torch.no_grad() #Disables gradient tracking for efficiency during inference
def collect_tabular_predictions(model, dataloader, device) -> Tuple[np.ndarray, np.ndarray]:
    """
    Runs inference on a full dataset to gather ground truth and model predictions
    Used for post-training analysis or generating final results
    """
    model.eval() #Switch to eval mode
    ys = []
    preds = []
    for x, y in dataloader:
        x = x.to(device)
        pred = model(x) #Simple foward pass

        #Move back to CPU and convert to Numpy for storage
        ys.append(y.detach().cpu().numpy())
        preds.append(pred.detach().cpu().numpy())
        
    return np.concatenate(ys), np.concatenate(preds)


def train_one_epoch_tabular(model, dataloader, optimizer, loss_fn, device) -> Dict[str, float]:
    """
    Executes one epoch of training by iterating through the tabular dataset
    """
    model.train() #Switch to training mode 
    running_loss = 0.0
    total = 0
    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)

        #Standard Pytorch training step
        optimizer.zero_grad(set_to_none=True)  #Reset gradient
        pred = model(x)                        #Foward pass
        loss = loss_fn(pred, y)                #Calculate error
        loss.backward()                        #Backward pass
        optimizer.step()                       #Update weights 

        #Track cumulative loss
        running_loss += float(loss.item()) * x.size(0)
        total += x.size(0)
        
    return {"loss": running_loss / max(total, 1)}


@torch.no_grad()
def evaluate_tabular(model, dataloader, loss_fn, device, tolerance: float = 2.0) -> Dict[str, float]:
    """
    Validates the model on unseen data and computes regression performance metrics 
    """
    model.eval()
    running_loss = 0.0
    total = 0
    ys = []
    preds = []
    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        pred = model(x)
        loss = loss_fn(pred, y)
        running_loss += float(loss.item()) * x.size(0)
        total += x.size(0)
        ys.append(y.detach().cpu().numpy())
        preds.append(pred.detach().cpu().numpy())

    #Calculates the performance metrics (MAE, RMSE, etc)
    y_true = np.concatenate(ys) if ys else np.array([], dtype=np.float32)
    y_pred = np.concatenate(preds) if preds else np.array([], dtype=np.float32)
    metrics = compute_regression_metrics(y_true, y_pred, tolerance=tolerance)
    metrics["loss"] = running_loss / max(total, 1)
    return metrics


def fit_tabular_regressor(
    model,
    loaders,
    optimizer,
    loss_fn,
    device,
    epochs: int,
    tolerance: float = 2.0,
    scheduler=None,
    early_stopping_patience: int = 7,
):
    """
    The main control loop for the stage 2 tabular training phase
    Handles each epoch iteration, learning rate scheduling, and early stopping.
    """
    history: List[Dict[str, float]] = []
    best_state = None
    best_epoch = 0
    best_score = float("inf") #Lower is better
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        #1. Run training and validation for this epoch
        train_metrics = train_one_epoch_tabular(model, loaders["train"], optimizer, loss_fn, device)
        #2. Adjust LR if using a scheduler
        val_metrics = evaluate_tabular(model, loaders["val"], loss_fn, device, tolerance=tolerance)
        if scheduler is not None and hasattr(scheduler, "step"):
            scheduler.step(val_metrics["mae"])

        #Log results
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)
        print(
            f"[stage2] Epoch {epoch}/{epochs} | train_loss={train_metrics['loss']:.4f} | "
            f"val_mae={val_metrics['mae']:.4f} | val_rmse={val_metrics['rmse']:.4f} | val_corr={val_metrics['corr']:.4f}"
        )

        #Check for improvement for early stopping
        current_score = float(val_metrics["mae"])
        if current_score < best_score:
            #New best found: save the model weights
            best_score = current_score
            best_epoch = epoch
            stale_epochs = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            #No improvement: increment counter
            stale_epochs += 1
            if stale_epochs >= early_stopping_patience:
                print(
                    f"[stage2] Early stopping at epoch {epoch}; best epoch={best_epoch} with val_mae={best_score:.4f}"
                )
                break

    return {
        "history": history,
        "best_state": best_state,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "stopped_early": stale_epochs >= early_stopping_patience,
    }
