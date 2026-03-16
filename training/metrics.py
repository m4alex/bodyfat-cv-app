from __future__ import annotations

from typing import Dict

import numpy as np
import torch


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def mae(y_true, y_pred) -> float:
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def corr(y_true, y_pred) -> float:
    y_true = _to_numpy(y_true).reshape(-1)
    y_pred = _to_numpy(y_pred).reshape(-1)
    if len(y_true) < 2:
        return 0.0
    if np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
        return 0.0
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def tolerance_accuracy(y_true, y_pred, tolerance: float = 2.0) -> float:
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    ok = np.abs(y_true - y_pred) <= tolerance
    return float(np.mean(ok))


def rounded_accuracy(y_true, y_pred) -> float:
    y_true = np.round(_to_numpy(y_true))
    y_pred = np.round(_to_numpy(y_pred))
    return float(np.mean(y_true == y_pred))


def bland_altman(y_true, y_pred) -> Dict[str, np.ndarray | float]:
    y_true = _to_numpy(y_true).reshape(-1)
    y_pred = _to_numpy(y_pred).reshape(-1)
    mean_vals = (y_true + y_pred) / 2.0
    diff = y_pred - y_true
    bias = float(np.mean(diff))
    sd = float(np.std(diff))
    loa_upper = bias + 1.96 * sd
    loa_lower = bias - 1.96 * sd
    return {
        "mean": mean_vals,
        "diff": diff,
        "bias": bias,
        "loa_upper": float(loa_upper),
        "loa_lower": float(loa_lower),
    }


def compute_regression_metrics(y_true, y_pred, tolerance: float = 2.0) -> Dict[str, float]:
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "corr": corr(y_true, y_pred),
        "accuracy_at_tolerance": tolerance_accuracy(y_true, y_pred, tolerance=tolerance),
        "rounded_accuracy": rounded_accuracy(y_true, y_pred),
    }
