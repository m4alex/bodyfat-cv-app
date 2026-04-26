from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split

from .pseudo_labels import (
    build_standardized_feature_frame,
    build_standardized_target_series,
    build_teacher_training_frame,
)

STAGE2_FEATURE_NAMES = [
    "height",
    "weight",
    "bmi",
    "chest",
    "waist",
    "hip",
    "abdomen",
    "thigh",
    "whr",
    "whtr",
    "age",
    "sex_code",
]

PLAUSIBLE_MEASUREMENT_RANGES = {
    "height": (120.0, 230.0),
    "weight": (30.0, 250.0),
    "chest": (60.0, 180.0),
    "waist": (45.0, 180.0),
    "hip": (60.0, 190.0),
    "neck": (20.0, 60.0),
    "abdomen": (50.0, 200.0),
    "thigh": (30.0, 100.0),
}

def apply_hard_truth_height_weight(
    predicted_measurements: Dict[str, float],
    hard_height_cm: float | None = None,
    hard_weight_kg: float | None = None,
) -> Dict[str, float]:
    out = dict(predicted_measurements)
    if hard_height_cm is not None and np.isfinite(hard_height_cm) and float(hard_height_cm) > 0:
        out["height"] = float(hard_height_cm)
    if hard_weight_kg is not None and np.isfinite(hard_weight_kg) and float(hard_weight_kg) > 0:
        out["weight"] = float(hard_weight_kg)
    return out

def sanitize_stage2_measurements(
    predicted_measurements: Dict[str, float],
    fallback_height_cm: float | None = None,
    fallback_weight_kg: float | None = None,
) -> Dict[str, float]:
    out: Dict[str, float] = {}

    for name in ["height", "weight", "chest", "waist", "hip", "neck", "abdomen", "thigh"]:
        val = predicted_measurements.get(name, np.nan)
        try:
            val = float(val)
        except Exception:
            val = np.nan
        out[name] = val

    def _use_fallback_if_needed(current_value: float, fallback_value: float | None, lo: float, hi: float) -> float:
        if fallback_value is None or not np.isfinite(fallback_value) or fallback_value <= 0:
            return current_value
        if not np.isfinite(current_value):
            return float(fallback_value)
        if current_value < lo or current_value > hi:
            return float(fallback_value)
        return float(current_value)

    out["height"] = _use_fallback_if_needed(
        out.get("height", np.nan),
        fallback_height_cm,
        *PLAUSIBLE_MEASUREMENT_RANGES["height"],
    )
    out["weight"] = _use_fallback_if_needed(
        out.get("weight", np.nan),
        fallback_weight_kg,
        *PLAUSIBLE_MEASUREMENT_RANGES["weight"],
    )

    for name, (lo, hi) in PLAUSIBLE_MEASUREMENT_RANGES.items():
        val = out.get(name, np.nan)
        if np.isfinite(val):
            out[name] = float(np.clip(val, lo, hi))

    return out

@dataclass
class TabularPreprocessor:
    feature_names: List[str]
    medians: List[float]
    means: List[float]
    stds: List[float]

    @classmethod
    def fit(cls, df: pd.DataFrame, feature_names: Sequence[str] | None = None) -> "TabularPreprocessor":
        feature_names = list(feature_names or STAGE2_FEATURE_NAMES)
        medians: List[float] = []
        means: List[float] = []
        stds: List[float] = []
        for col in feature_names:
            vals = pd.to_numeric(df.get(col, pd.Series(dtype=np.float32)), errors="coerce")
            median = float(vals.median()) if vals.notna().any() else 0.0
            filled = vals.fillna(median)
            medians.append(median)
            means.append(float(filled.mean()) if len(filled) else 0.0)
            sd = float(filled.std(ddof=0)) if len(filled) else 1.0
            stds.append(sd if sd > 1e-6 else 1.0)
        return cls(feature_names=feature_names, medians=medians, means=means, stds=stds)

    def transform_frame(self, df: pd.DataFrame) -> np.ndarray:
        cols: List[np.ndarray] = []
        for i, col in enumerate(self.feature_names):
            vals = pd.to_numeric(df.get(col, pd.Series(index=df.index, dtype=np.float32)), errors="coerce")
            filled = vals.fillna(self.medians[i]).astype(np.float32)
            normed = ((filled - self.means[i]) / self.stds[i]).to_numpy(dtype=np.float32)
            cols.append(normed)
        if not cols:
            return np.zeros((len(df), 0), dtype=np.float32)
        return np.stack(cols, axis=1).astype(np.float32)

    def transform_single(self, feature_dict: Dict[str, float]) -> np.ndarray:
        df = pd.DataFrame([feature_dict])
        return self.transform_frame(df)[0]

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_names": self.feature_names,
            "medians": self.medians,
            "means": self.means,
            "stds": self.stds,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def from_json(cls, path: str | Path) -> "TabularPreprocessor":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            feature_names=list(payload["feature_names"]),
            medians=[float(x) for x in payload["medians"]],
            means=[float(x) for x in payload["means"]],
            stds=[float(x) for x in payload["stds"]],
        )


class TabularBFDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


def _gender_to_sex_code(series: pd.Series) -> pd.Series:
    def _map(v):
        s = str(v).strip().lower()
        if s in {"male", "m", "man", "1"}:
            return 1.0
        if s in {"female", "f", "woman", "0", "2"}:
            return 0.0
        return -1.0

    return series.map(_map).astype(np.float32)


def build_stage2_training_dataframe(data_root: str | Path) -> pd.DataFrame:
    raw = build_teacher_training_frame(data_root)
    x = build_standardized_feature_frame(raw)
    y = build_standardized_target_series(raw)
    df = x.copy()
    df["body_fat_percent"] = y
    if "gender" in df.columns:
        df["sex_code"] = _gender_to_sex_code(df["gender"])
    else:
        df["sex_code"] = -1.0
    df = df.dropna(subset=["body_fat_percent"]).copy()
    return df

def build_stage2_feature_dict(
    predicted_measurements: Dict[str, float],
    age_years: float | None = None,
    sex_code: float = -1.0,
) -> Dict[str, float]:
    feat = {
        name: float(predicted_measurements.get(name, np.nan))
        for name in ["height", "weight", "chest", "waist", "hip", "abdomen", "thigh"]
    }

    height = feat.get("height", np.nan)
    weight = feat.get("weight", np.nan)
    waist = feat.get("waist", np.nan)
    hip = feat.get("hip", np.nan)

    if np.isfinite(height) and height > 0 and np.isfinite(weight) and weight > 0:
        feat["bmi"] = float(weight / ((height / 100.0) ** 2))
        feat["bmi"] = float(np.clip(feat["bmi"], 10.0, 80.0))
    else:
        feat["bmi"] = np.nan

    if np.isfinite(waist) and np.isfinite(hip) and hip > 0:
        feat["whr"] = float(waist / hip)
        feat["whr"] = float(np.clip(feat["whr"], 0.5, 2.0))
    else:
        feat["whr"] = np.nan

    if np.isfinite(waist) and np.isfinite(height) and height > 0:
        feat["whtr"] = float(waist / height)
        feat["whtr"] = float(np.clip(feat["whtr"], 0.2, 1.5))
    else:
        feat["whtr"] = np.nan

    feat["age"] = float(age_years) if age_years is not None and np.isfinite(age_years) else np.nan
    feat["sex_code"] = float(sex_code)
    return feat

def inject_measurement_noise(
    df: pd.DataFrame,
    per_target_mae: Dict[str, float],
    seed: int = 42,
    copies: int = 1,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = df.copy().reset_index(drop=True)
    out_frames = [base]

    noisy_targets = ["height", "weight", "chest", "waist", "hip", "abdomen", "thigh"]

    def _series_or_nan(frame: pd.DataFrame, name: str) -> pd.Series:
        if name in frame.columns:
            return pd.to_numeric(frame[name], errors="coerce")
        return pd.Series(np.nan, index=frame.index, dtype=np.float32)

    for _ in range(copies):
        aug = base.copy()

        for name in noisy_targets:
            if name not in aug.columns:
                continue

            mae = float(per_target_mae.get(name, 0.0))
            if not np.isfinite(mae) or mae <= 0:
                continue

            sigma = max(0.75 * mae, 0.5)
            vals = pd.to_numeric(aug[name], errors="coerce").to_numpy(dtype=np.float32)
            noise = rng.normal(loc=0.0, scale=sigma, size=len(vals)).astype(np.float32)

            valid = np.isfinite(vals)
            vals[valid] = vals[valid] + noise[valid]

            if name in PLAUSIBLE_MEASUREMENT_RANGES:
                lo, hi = PLAUSIBLE_MEASUREMENT_RANGES[name]
                vals[valid] = np.clip(vals[valid], lo, hi)

            aug[name] = vals

        height = _series_or_nan(aug, "height")
        weight = _series_or_nan(aug, "weight")
        waist = _series_or_nan(aug, "waist")
        hip = _series_or_nan(aug, "hip")

        bmi = pd.Series(np.nan, index=aug.index, dtype=np.float32)
        ok_bmi = height.notna() & weight.notna() & (height > 0) & (weight > 0)
        bmi.loc[ok_bmi] = weight.loc[ok_bmi] / ((height.loc[ok_bmi] / 100.0) ** 2)
        aug["bmi"] = bmi.clip(10.0, 80.0)

        whr = pd.Series(np.nan, index=aug.index, dtype=np.float32)
        ok_whr = waist.notna() & hip.notna() & (hip > 0)
        whr.loc[ok_whr] = waist.loc[ok_whr] / hip.loc[ok_whr]
        aug["whr"] = whr.clip(0.5, 2.0)

        whtr = pd.Series(np.nan, index=aug.index, dtype=np.float32)
        ok_whtr = waist.notna() & height.notna() & (height > 0)
        whtr.loc[ok_whtr] = waist.loc[ok_whtr] / height.loc[ok_whtr]
        aug["whtr"] = whtr.clip(0.2, 1.5)

        out_frames.append(aug)

    return pd.concat(out_frames, ignore_index=True)

def make_stage2_splits(
    df: pd.DataFrame,
    seed: int = 42,
    val_size: float = 0.15,
    test_size: float = 0.15,
) -> Dict[str, pd.DataFrame]:
    work = df.copy().reset_index(drop=True)
    work["source_dataset"] = work.get("source_dataset", "unknown").astype(str)

    try:
        work["target_bin"] = pd.qcut(work["body_fat_percent"], q=min(5, len(work)), duplicates="drop").astype(str)
    except Exception:
        work["target_bin"] = "all"

    def _usable(labels: pd.Series, split_fraction: float) -> pd.Series | None:
        counts = labels.value_counts()
        if len(counts) < 2 or counts.min() < 2:
            return None
        n_total = len(labels)
        n_test = max(1, int(round(n_total * split_fraction)))
        n_train = n_total - n_test
        if len(counts) > n_test or len(counts) > n_train:
            return None
        return labels

    outer_candidates = [
        work["source_dataset"] + "__" + work["target_bin"],
        work["source_dataset"],
        work["target_bin"],
    ]
    outer_strata = None
    for cand in outer_candidates:
        outer_strata = _usable(cand.astype(str), test_size)
        if outer_strata is not None:
            break

    train_val_idx, test_idx = train_test_split(
        np.arange(len(work)),
        test_size=test_size,
        random_state=seed,
        stratify=outer_strata if outer_strata is not None else None,
    )

    train_val = work.iloc[train_val_idx].reset_index(drop=True)
    rel_val = val_size / max(1e-8, (1.0 - test_size))

    inner_candidates = [
        train_val["source_dataset"].astype(str) + "__" + train_val["target_bin"].astype(str),
        train_val["source_dataset"].astype(str),
        train_val["target_bin"].astype(str),
    ]
    inner_strata = None
    for cand in inner_candidates:
        inner_strata = _usable(cand.astype(str), rel_val)
        if inner_strata is not None:
            break

    train_idx_rel, val_idx_rel = train_test_split(
        np.arange(len(train_val)),
        test_size=rel_val,
        random_state=seed,
        stratify=inner_strata if inner_strata is not None else None,
    )

    train_df = train_val.iloc[train_idx_rel].reset_index(drop=True)
    val_df = train_val.iloc[val_idx_rel].reset_index(drop=True)
    test_df = work.iloc[test_idx].reset_index(drop=True)
    return {"train": train_df, "val": val_df, "test": test_df}

def _get_target_array(frame: pd.DataFrame) -> np.ndarray:
    for name in ["body_fat_percent", "target_bf_percent"]:
        if name in frame.columns:
            return frame[name].to_numpy(dtype=np.float32)
    raise KeyError(
        "Stage-2 frame is missing the BF target column. "
        "Expected one of: ['body_fat_percent', 'target_bf_percent']"
    )

def make_stage2_dataloaders(
    split_frames: Dict[str, pd.DataFrame],
    preprocessor: TabularPreprocessor,
    batch_size: int = 64,
) -> Dict[str, object]:
    x_train = preprocessor.transform_frame(split_frames["train"])
    y_train = _get_target_array(split_frames["train"])
    x_val = preprocessor.transform_frame(split_frames["val"])
    y_val = _get_target_array(split_frames["val"])
    x_test = preprocessor.transform_frame(split_frames["test"])
    y_test = _get_target_array(split_frames["test"])

    train_ds = TabularBFDataset(x_train, y_train)
    val_ds = TabularBFDataset(x_val, y_val)
    test_ds = TabularBFDataset(x_test, y_test)

    return {
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
        "loaders": {
            "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True),
            "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False),
            "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False),
        },
        "arrays": {
            "train": (x_train, y_train),
            "val": (x_val, y_val),
            "test": (x_test, y_test),
        },
    }