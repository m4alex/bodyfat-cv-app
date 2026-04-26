from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data.datasets import records_to_metadata_matrix, records_to_targets
from training.metrics import compute_regression_metrics


@dataclass
class BaselineRunResult:
    name: str
    metrics: Dict[str, float]
    predictions: np.ndarray


def run_mean_baseline(train_records, test_records, tolerance: float = 2.0) -> BaselineRunResult:
    y_train = records_to_targets(train_records)
    y_test = records_to_targets(test_records)
    pred = np.full_like(y_test, fill_value=float(np.mean(y_train)))
    metrics = compute_regression_metrics(y_test, pred, tolerance=tolerance)
    return BaselineRunResult(name="mean_predictor", metrics=metrics, predictions=pred)


def _build_metadata_rf(random_state: int = 42) -> Pipeline:
    numeric_cols = list(range(5))
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("scaler", StandardScaler()),
                ]),
                numeric_cols,
            )
        ],
        remainder="drop",
    )
    reg = RandomForestRegressor(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline([("preprocess", pre), ("model", reg)])


def run_metadata_baseline(
    train_records,
    test_records,
    random_state: int = 42,
    tolerance: float = 2.0,
) -> BaselineRunResult:
    x_train = records_to_metadata_matrix(train_records)
    y_train = records_to_targets(train_records)
    x_test = records_to_metadata_matrix(test_records)
    y_test = records_to_targets(test_records)

    model = _build_metadata_rf(random_state=random_state)
    model.fit(x_train, y_train)
    pred = model.predict(x_test).astype(np.float32)
    metrics = compute_regression_metrics(y_test, pred, tolerance=tolerance)
    return BaselineRunResult(name="metadata_only", metrics=metrics, predictions=pred)


def aggregate_metric_dicts(metric_dicts: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    if not metric_dicts:
        return {}
    keys = sorted(metric_dicts[0].keys())
    out: Dict[str, Dict[str, float]] = {}
    for key in keys:
        vals = np.asarray([float(d[key]) for d in metric_dicts], dtype=np.float32)
        out[key] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0))}
    return out


def summarize_runs_by_name(results: Sequence[BaselineRunResult]) -> Dict[str, Dict[str, Dict[str, float]]]:
    grouped: Dict[str, List[Dict[str, float]]] = {}
    for res in results:
        grouped.setdefault(res.name, []).append(res.metrics)
    return {name: aggregate_metric_dicts(items) for name, items in grouped.items()}