from __future__ import annotations

from typing import Dict

import numpy as np
import torch


def _to_numpy(x) -> np.ndarray:
    """
    Utility helper to ensure inpout data un Numy array
    If the input is aPytorch tensor, it detaches it from the graph
    and moves it to the CPU
    """
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def mae(y_true, y_pred) -> float:
    """
    Mean Absolute Error: The avearge of the verticle distance 
    between each point and the identity line
    It tells you, on average how many units off your prediction is
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    """
    Root Mean Squared Error: Simliar to MAE but penalized larger errors more heavily
    Useful if being very wrong is significantly worse than being slightly wrong
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def corr(y_true, y_pred) -> float:
    """
    Pearson Correlation Coefficient: Measures the linear relationship between predictions and actual values
    1.0 is perfect correlation, 0.0 is no relationship
    """
    y_true = _to_numpy(y_true).reshape(-1)
    y_pred = _to_numpy(y_pred).reshape(-1)

    #Safety checks for small datasets or zero variance predictions
    if len(y_true) < 2:
        return 0.0
    if np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
        return 0.0
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def tolerance_accuracy(y_true, y_pred, tolerance: float = 2.0) -> float:
    """
    Custom Metric: Calculates the percentage of predictions that are within a certain range of the actual value
    """
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)
    ok = np.abs(y_true - y_pred) <= tolerance
    return float(np.mean(ok))


def rounded_accuracy(y_true, y_pred) -> float:
    """
    Treats the regression task like classification by rounding
    both values to the nearest integer and cheking for equality
    """
    y_true = np.round(_to_numpy(y_true))
    y_pred = np.round(_to_numpy(y_pred))
    return float(np.mean(y_true == y_pred))


def bland_altman(y_true, y_pred) -> Dict[str, np.ndarray | float]:
    """
    Bland-Altman analysis is a method to analyze the agreement between two measurements
    It looks for bias and limits of agreement
    """
    y_true = _to_numpy(y_true).reshape(-1)
    y_pred = _to_numpy(y_pred).reshape(-1)
    mean_vals = (y_true + y_pred) / 2.0
    diff = y_pred - y_true
    bias = float(np.mean(diff))
    sd = float(np.std(diff))

    #95% of difference are expected to fall between these two lines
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
    """
    Conveniece wrapper tha returns all major metrics in a single dictionary 
    Used by the 'evaluate' functions in the training scripts
    """
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "corr": corr(y_true, y_pred),
        "accuracy_at_tolerance": tolerance_accuracy(y_true, y_pred, tolerance=tolerance),
        "rounded_accuracy": rounded_accuracy(y_true, y_pred),
    }
