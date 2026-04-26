from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .preprocess import (
    IMG_SIZE,
    load_cached_two_channel,
    preprocess_bodym_silhouette,
    preprocess_single_image,
)
from .pseudo_labels import pseudo_label_tabular_dataframe, resolve_column

try:
    from sklearn.model_selection import StratifiedGroupKFold
except Exception:  # pragma: no cover
    StratifiedGroupKFold = None


META_FEATURE_NAMES = ["height_cm", "weight_kg", "bmi", "age_years", "sex_code"]


@dataclass
class SampleRecord:
    front_source: str
    side_source: str
    target: float
    subject_id: str
    source_name: str
    metadata: List[float] = field(default_factory=list)
    front_is_npy: bool = False
    side_is_npy: bool = False
    front_kind: str = "auto"  # auto | silhouette | photo | npy
    side_kind: str = "auto"


@dataclass
class SplitResult:
    train_records: List[SampleRecord]
    val_records: List[SampleRecord]
    test_records: List[SampleRecord]
    audit: Dict[str, object]


class TwoViewBodyFatDataset(Dataset):
    def __init__(self, records: Sequence[SampleRecord], augment: bool = False):
        self.records = list(records)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def _load_view(self, source: str, is_npy: bool, kind: str) -> np.ndarray:
        if is_npy or kind == "npy":
            arr = load_cached_two_channel(source)
        elif kind == "silhouette":
            arr = preprocess_bodym_silhouette(source)
        elif kind == "photo":
            arr = preprocess_single_image(source)
        else:
            suffix = Path(source).suffix.lower()
            if suffix == ".npy":
                arr = load_cached_two_channel(source)
            elif suffix in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                lower = str(source).lower()
                if any(tok in lower for tok in ["/mask/", "\\mask\\", "/mask_left/", "\\mask_left\\"]):
                    arr = preprocess_bodym_silhouette(source)
                else:
                    arr = preprocess_single_image(source)
            else:
                raise ValueError(f"Unsupported input view: {source}")
        return arr.astype(np.float32)

    def _augment_view(self, x: np.ndarray) -> np.ndarray:
        if not self.augment:
            return x
        out = x.copy()

        # geometry-safe mild translation
        shift_y = int(np.random.randint(-6, 7))
        shift_x = int(np.random.randint(-6, 7))
        out = np.roll(out, shift=(0, shift_y, shift_x), axis=(0, 1, 2))

        # mild multiplicative jitter on pseudo-depth only
        depth_gain = float(np.random.uniform(0.95, 1.05))
        out[1] = np.clip(out[1] * depth_gain, 0.0, 1.0)

        # mild noise on depth only
        noise = np.random.normal(0.0, 0.01, size=out[1].shape).astype(np.float32)
        out[1] = np.clip(out[1] + noise * (out[0] > 0.5), 0.0, 1.0)
        return out.astype(np.float32)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        front = self._load_view(rec.front_source, rec.front_is_npy, rec.front_kind)
        side = self._load_view(rec.side_source, rec.side_is_npy, rec.side_kind)
        front = self._augment_view(front)
        side = self._augment_view(side)
        meta = np.asarray(rec.metadata if rec.metadata else [0.0] * len(META_FEATURE_NAMES), dtype=np.float32)
        target = np.float32(rec.target)
        return (
            torch.from_numpy(front),
            torch.from_numpy(side),
            torch.from_numpy(meta),
            torch.tensor(target, dtype=torch.float32),
        )


def _read_tabular(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix in {".txt", ".dat"}:
        return pd.read_csv(path, delim_whitespace=True)
    raise ValueError(f"Unsupported table format: {path}")


def find_all_files(root: str | Path, patterns: Sequence[str]) -> List[Path]:
    root = Path(root)
    found: List[Path] = []
    for pattern in patterns:
        found.extend(root.rglob(pattern))
    unique: Dict[str, Path] = {}
    for p in found:
        unique[str(p)] = p
    return sorted(unique.values())


def _subject_id_from_name(name: str) -> str:
    stem = Path(name).stem.lower()
    match = re.search(r"([a-z]-?\d+|\d+)", stem)
    return match.group(1) if match else stem


def _safe_num(x) -> float:
    try:
        out = float(x)
    except Exception:
        return np.nan
    if np.isnan(out) or np.isinf(out):
        return np.nan
    return out


def build_metadata_vector(height_cm, weight_kg, age_years=None, gender=None) -> List[float]:
    h = _safe_num(height_cm)
    w = _safe_num(weight_kg)
    age = _safe_num(age_years)
    bmi = np.nan
    if np.isfinite(h) and h > 0 and np.isfinite(w) and w > 0:
        bmi = w / ((h / 100.0) ** 2)

    if gender is None:
        sex_code = -1.0
    else:
        s = str(gender).strip().lower()
        if s in {"1", "m", "male", "man"}:
            sex_code = 1.0
        elif s in {"2", "f", "female", "woman", "0"}:
            sex_code = 0.0
        else:
            sex_code = -1.0

    # fixed-range normalization keeps inference simple and avoids training-set-specific scalers
    h_norm = 0.0 if not np.isfinite(h) else h / 250.0
    w_norm = 0.0 if not np.isfinite(w) else w / 250.0
    bmi_norm = 0.0 if not np.isfinite(bmi) else bmi / 70.0
    age_norm = 0.0 if not np.isfinite(age) else age / 100.0
    sex_norm = sex_code
    return [float(h_norm), float(w_norm), float(bmi_norm), float(age_norm), float(sex_norm)]


def load_bodym_dataframe(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    raw_root = root / "raw" if (root / "raw").exists() else root

    measurement_files = sorted(raw_root.rglob("measurements.csv"))
    hwg_files = sorted(raw_root.rglob("hwg_metadata.csv"))
    split_dirs = sorted({p.parent for p in measurement_files} | {p.parent for p in hwg_files})

    if not split_dirs:
        raise FileNotFoundError("No BodyM split folders with measurements.csv and/or hwg_metadata.csv were found.")

    parts: list[pd.DataFrame] = []
    for split_dir in split_dirs:
        meas_path = split_dir / "measurements.csv"
        hwg_path = split_dir / "hwg_metadata.csv"

        meas_df = None
        hwg_df = None

        if meas_path.exists():
            meas_df = _read_tabular(meas_path)
        if hwg_path.exists():
            hwg_df = _read_tabular(hwg_path)

        if meas_df is not None and hwg_df is not None:
            df = meas_df.merge(hwg_df, on="subject_id", how="outer", suffixes=("", "_hwg"))
        elif meas_df is not None:
            df = meas_df.copy()
        elif hwg_df is not None:
            df = hwg_df.copy()
        else:
            continue

        df["bodym_split"] = split_dir.name
        parts.append(df)

    if not parts:
        raise FileNotFoundError("Could not build a merged BodyM dataframe from the available split CSV files.")

    merged = pd.concat(parts, ignore_index=True, sort=False)

    if "subject_id" in merged.columns:
        merged["subject_id"] = merged["subject_id"].astype(str).str.strip()
        merged = merged.drop_duplicates(subset=["subject_id"], keep="first").reset_index(drop=True)

    return merged

def _infer_bodym_view_from_path(path: Path) -> str | None:
    lower = path.as_posix().lower()
    stem = path.stem.lower()

    if "/mask_left/" in lower or "\\mask_left\\" in str(path).lower():
        return "side"
    if "/mask/" in lower or "\\mask\\" in str(path).lower():
        return "front"
    if any(tok in stem for tok in ["front", "frontal", "f_"]):
        return "front"
    if any(tok in stem for tok in ["side", "lateral", "profile", "s_", "left"]):
        return "side"
    return None

def _build_bodym_pair_map(root: Path) -> Dict[str, Dict[str, Path]]:
    root = Path(root)
    raw_root = root / "raw" if (root / "raw").exists() else root

    image_files = find_all_files(root, ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp"])
    images_by_photo_id: Dict[str, Dict[str, Path]] = {}

    for img in image_files:
        view = _infer_bodym_view_from_path(img)
        if view is None:
            continue
        photo_id = img.stem.strip().lower()
        images_by_photo_id.setdefault(photo_id, {})
        if view not in images_by_photo_id[photo_id]:
            images_by_photo_id[photo_id][view] = img

    pair_map: Dict[str, Dict[str, Path]] = {}

    mapping_files = sorted(raw_root.rglob("subject_to_photo_map.csv"))
    for map_path in mapping_files:
        try:
            map_df = _read_tabular(map_path)
        except Exception:
            continue

        sid_col = resolve_column(map_df, ["subject_id", "subject id", "subject", "id", "sample id"])
        pid_col = resolve_column(map_df, ["photo_id", "photo id", "photo", "image id", "image_id"])

        if sid_col is None or pid_col is None:
            continue

        for _, row in map_df.iterrows():
            sid = str(row[sid_col]).strip()
            pid = str(row[pid_col]).strip().lower()

            if not sid or sid.lower() == "nan" or not pid or pid == "nan":
                continue

            views = images_by_photo_id.get(pid)
            if not views:
                continue

            entry = pair_map.setdefault(sid, {})
            if "front" in views and "front" not in entry:
                entry["front"] = views["front"]
            if "side" in views and "side" not in entry:
                entry["side"] = views["side"]

    if pair_map:
        return pair_map

    # fallback heuristic only if the subject_to_photo_map route found nothing
    for img in image_files:
        view = _infer_bodym_view_from_path(img)
        if view is None:
            continue

        candidates = [
            img.stem,
            img.parent.name,
            img.parent.parent.name if img.parent.parent != img.parent else "",
        ]

        sid = ""
        for candidate in candidates:
            candidate = str(candidate).strip()
            if candidate:
                sid = candidate
                break

        if not sid:
            continue

        pair_map.setdefault(sid, {})
        if view not in pair_map[sid]:
            pair_map[sid][view] = img

    return pair_map

def build_bodym_records(root: str | Path, pseudo_label_csv: str | Path | None = None) -> List[SampleRecord]:
    root = Path(root)
    if pseudo_label_csv is not None and Path(pseudo_label_csv).exists():
        df = pd.read_csv(pseudo_label_csv)
    else:
        df = load_bodym_dataframe(root)

    target_col = resolve_column(df, ["pseudo_bf_percent", "body fat%", "body fat %", "body_fat", "bf%"])
    if target_col is None:
        raise ValueError("BodyM records require a pseudo-label column such as 'pseudo_bf_percent'.")

    id_col = resolve_column(df, ["subject_id", "id", "subject id", "subject", "sample id"])
    height_col = resolve_column(df, ["height_cm", "height", "height (cm)"])
    weight_col = resolve_column(df, ["weight_kg", "weight", "weight (kg)", "mass"])
    age_col = resolve_column(df, ["age", "age_years", "age (years)"])
    gender_col = resolve_column(df, ["gender", "sex"])

    pair_map = _build_bodym_pair_map(root)

    records: List[SampleRecord] = []
    for _, row in df.iterrows():
        raw_id = str(row[id_col]).strip() if id_col is not None else ""
        sid = raw_id if raw_id and raw_id.lower() != "nan" else ""

        pair = pair_map.get(sid)

        if pair is None and raw_id:
            sid_alt = _subject_id_from_name(raw_id)
            pair = pair_map.get(sid_alt)
            if pair is not None:
                sid = sid_alt

        if not pair or "front" not in pair or "side" not in pair:
            continue

        target = pd.to_numeric(pd.Series([row[target_col]]), errors="coerce").iloc[0]
        if pd.isna(target):
            continue

        metadata = build_metadata_vector(
            row[height_col] if height_col is not None else np.nan,
            row[weight_col] if weight_col is not None else np.nan,
            row[age_col] if age_col is not None else np.nan,
            row[gender_col] if gender_col is not None else None,
        )

        records.append(
            SampleRecord(
                front_source=str(pair["front"]),
                side_source=str(pair["side"]),
                target=float(target),
                subject_id=sid,
                source_name="bodym",
                metadata=metadata,
                front_kind="silhouette",
                side_kind="silhouette",
            )
        )
    return records


def _flatten_json(data, prefix="") -> Dict[str, object]:
    out: Dict[str, object] = {}
    if isinstance(data, dict):
        for k, v in data.items():
            new_key = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten_json(v, new_key))
    elif isinstance(data, list):
        return out
    else:
        out[prefix] = data
    return out


def _pick_path_by_tokens(files: List[Path], tokens: Sequence[str]) -> Optional[Path]:
    for p in files:
        low = p.name.lower()
        if all(tok in low for tok in tokens):
            return p
    return None


def build_hf_dataframe(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    json_files = [p for p in root.rglob("*.json") if p.is_file()]
    rows: List[Dict[str, object]] = []
    for js in json_files:
        try:
            payload = json.loads(js.read_text(encoding="utf-8"))
        except Exception:
            continue

        flat = _flatten_json(payload)
        siblings = [p for p in js.parent.iterdir() if p.is_file()]
        front = _pick_path_by_tokens(siblings, ["front"]) or _pick_path_by_tokens(siblings, ["full", "front"])
        side = _pick_path_by_tokens(siblings, ["side"]) or _pick_path_by_tokens(siblings, ["profile"])
        selfie = _pick_path_by_tokens(siblings, ["selfie"])
        if front is None or side is None:
            continue

        flat["__json_path__"] = str(js)
        flat["__front_path__"] = str(front)
        flat["__side_path__"] = str(side)
        flat["__selfie_path__"] = str(selfie) if selfie is not None else ""
        flat["__subject_id__"] = js.parent.name
        rows.append(flat)

    if not rows:
        raise FileNotFoundError("No usable HF subject folders with front+side photos and JSON measurements were found.")
    return pd.DataFrame(rows)


def build_hf_records(root: str | Path, teacher_model, output_csv: str | Path | None = None) -> List[SampleRecord]:
    df = build_hf_dataframe(root)
    pseudo = pseudo_label_tabular_dataframe(df, teacher_model)
    if output_csv is not None:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        pseudo.to_csv(output_csv, index=False)

    height_col = resolve_column(pseudo, ["height", "height (cm)", "body height"])
    weight_col = resolve_column(pseudo, ["weight", "weight (kg)", "body weight"])
    age_col = resolve_column(pseudo, ["age", "age (years)"])
    gender_col = resolve_column(pseudo, ["gender", "sex"])

    records: List[SampleRecord] = []
    for _, row in pseudo.iterrows():
        target = pd.to_numeric(pd.Series([row.get("pseudo_bf_percent")]), errors="coerce").iloc[0]
        if pd.isna(target):
            continue

        metadata = build_metadata_vector(
            row[height_col] if height_col is not None else np.nan,
            row[weight_col] if weight_col is not None else np.nan,
            row[age_col] if age_col is not None else np.nan,
            row[gender_col] if gender_col is not None else None,
        )

        front_path = str(row["__front_path__"])
        side_path = str(row["__side_path__"])
        sid = str(row.get("__subject_id__", Path(front_path).parent.name))

        records.append(
            SampleRecord(
                front_source=front_path,
                side_source=side_path,
                target=float(target),
                subject_id=sid,
                source_name="hf_body_measurements",
                metadata=metadata,
                front_kind="photo",
                side_kind="photo",
            )
        )
    return records


def _records_to_group_frame(records: Sequence[SampleRecord]) -> pd.DataFrame:
    rows = []
    for rec in records:
        group_id = f"{rec.source_name}::{rec.subject_id}"
        rows.append(
            {
                "group_id": group_id,
                "source_name": rec.source_name,
                "target": float(rec.target),
            }
        )
    frame = pd.DataFrame(rows)
    grouped = frame.groupby("group_id", as_index=False).agg(
        source_name=("source_name", "first"),
        target=("target", "mean"),
        n=("target", "size"),
    )
    return grouped


def _build_group_strata(grouped: pd.DataFrame, target_bins: int = 5) -> pd.Series:
    return grouped["source_name"].astype(str) + "__" + _safe_qcut_labels(grouped["target"], target_bins=target_bins).astype(str)

def _safe_qcut_labels(values: pd.Series, target_bins: int = 5) -> pd.Series:
    n_bins = max(2, min(target_bins, len(values)))
    try:
        bins = pd.qcut(values, q=n_bins, duplicates="drop")
        return bins.astype(str)
    except Exception:
        return pd.Series(["all"] * len(values), index=values.index)


def _stratify_is_usable(labels: pd.Series, split_fraction: float) -> bool:
    labels = pd.Series(labels).astype(str)
    counts = labels.value_counts()

    if len(labels) < 2 or len(counts) < 2:
        return False
    if counts.min() < 2:
        return False

    n_total = len(labels)
    n_test = max(1, int(round(n_total * split_fraction)))
    n_train = n_total - n_test

    # sklearn stratified split can fail if there are more classes than items in either side
    if len(counts) > n_test or len(counts) > n_train:
        return False

    return True


def _choose_group_strata(grouped: pd.DataFrame, split_fraction: float, target_bins: int = 5) -> tuple[pd.Series | None, str]:
    target_bin = _safe_qcut_labels(grouped["target"], target_bins=target_bins)

    candidates = [
        ("source_target_bin", grouped["source_name"].astype(str) + "__" + target_bin.astype(str)),
        ("source_only", grouped["source_name"].astype(str)),
        ("target_bin_only", target_bin.astype(str)),
    ]

    for name, labels in candidates:
        if _stratify_is_usable(labels, split_fraction):
            return labels, name

    return None, "none"

def _split_groups_two_stage(
    grouped: pd.DataFrame,
    val_size: float,
    test_size: float,
    seed: int,
) -> Tuple[set[str], set[str], set[str]]:
    outer_strata, outer_mode = _choose_group_strata(grouped, split_fraction=test_size)

    train_val_idx, test_idx = train_test_split(
        grouped.index.to_numpy(),
        test_size=test_size,
        random_state=seed,
        stratify=outer_strata if outer_strata is not None else None,
    )

    train_val = grouped.loc[train_val_idx].reset_index(drop=True)
    rel_val = val_size / max(1e-8, (1.0 - test_size))

    inner_strata, inner_mode = _choose_group_strata(train_val, split_fraction=rel_val)

    train_idx_rel, val_idx_rel = train_test_split(
        np.arange(len(train_val)),
        test_size=rel_val,
        random_state=seed,
        stratify=inner_strata if inner_strata is not None else None,
    )

    print(f"[split] outer stratify mode: {outer_mode}")
    print(f"[split] inner stratify mode: {inner_mode}")

    train_groups = set(train_val.loc[train_idx_rel, "group_id"].tolist())
    val_groups = set(train_val.loc[val_idx_rel, "group_id"].tolist())
    test_groups = set(grouped.loc[test_idx, "group_id"].tolist())
    return train_groups, val_groups, test_groups


def audit_records(records: Sequence[SampleRecord], split_name: str = "full") -> Dict[str, object]:
    if not records:
        return {"split": split_name, "count": 0}

    df = pd.DataFrame(
        {
            "target": [float(r.target) for r in records],
            "source_name": [r.source_name for r in records],
            "group_id": [f"{r.source_name}::{r.subject_id}" for r in records],
        }
    )
    out = {
        "split": split_name,
        "count": int(len(df)),
        "num_groups": int(df["group_id"].nunique()),
        "target_min": float(df["target"].min()),
        "target_max": float(df["target"].max()),
        "target_mean": float(df["target"].mean()),
        "target_std": float(df["target"].std(ddof=0)),
        "source_counts": {k: int(v) for k, v in df["source_name"].value_counts().sort_index().items()},
        "source_target_mean": {
            k: float(v)
            for k, v in df.groupby("source_name")["target"].mean().sort_index().items()
        },
    }
    return out


def split_records_grouped(
    records: Sequence[SampleRecord],
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> SplitResult:
    if len(records) < 6:
        raise ValueError("Need at least 6 records to split train/val/test robustly.")

    grouped = _records_to_group_frame(records)
    if len(grouped) < 3:
        raise ValueError("Need at least 3 subject groups to split train/val/test.")

    train_groups, val_groups, test_groups = _split_groups_two_stage(grouped, val_size=val_size, test_size=test_size, seed=seed)

    train_records: List[SampleRecord] = []
    val_records: List[SampleRecord] = []
    test_records: List[SampleRecord] = []

    for rec in records:
        gid = f"{rec.source_name}::{rec.subject_id}"
        if gid in train_groups:
            train_records.append(rec)
        elif gid in val_groups:
            val_records.append(rec)
        elif gid in test_groups:
            test_records.append(rec)

    audit = {
        "seed": seed,
        "train": audit_records(train_records, split_name="train"),
        "val": audit_records(val_records, split_name="val"),
        "test": audit_records(test_records, split_name="test"),
        "group_overlap": {
            "train_val": len(train_groups.intersection(val_groups)),
            "train_test": len(train_groups.intersection(test_groups)),
            "val_test": len(val_groups.intersection(test_groups)),
        },
    }
    return SplitResult(train_records=train_records, val_records=val_records, test_records=test_records, audit=audit)

def iter_group_kfold_indices(
    records: Sequence[SampleRecord],
    n_splits: int = 5,
    seed: int = 42,
):
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    grouped = _records_to_group_frame(records)
    if len(grouped) < n_splits:
        raise ValueError(f"Need at least {n_splits} groups for grouped CV, found {len(grouped)}")

    group_ids = grouped["group_id"].to_numpy()

    target_bin = _safe_qcut_labels(grouped["target"], target_bins=min(5, len(grouped)))
    strat_candidates = [
        grouped["source_name"].astype(str) + "__" + target_bin.astype(str),
        grouped["source_name"].astype(str),
        target_bin.astype(str),
    ]

    usable_strata = None
    for cand in strat_candidates:
        counts = pd.Series(cand).value_counts()
        if len(counts) >= 2 and counts.min() >= n_splits:
            usable_strata = cand
            break

    if StratifiedGroupKFold is not None and usable_strata is not None:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        x_dummy = np.zeros(len(grouped), dtype=np.float32)
        for fold_idx, (train_group_idx, test_group_idx) in enumerate(
            splitter.split(x_dummy, usable_strata, groups=group_ids), start=1
        ):
            train_groups = set(group_ids[train_group_idx].tolist())
            test_groups = set(group_ids[test_group_idx].tolist())
            train_records = [r for r in records if f"{r.source_name}::{r.subject_id}" in train_groups]
            test_records = [r for r in records if f"{r.source_name}::{r.subject_id}" in test_groups]
            yield fold_idx, train_records, test_records
    else:
        perm = np.random.RandomState(seed).permutation(len(grouped))
        folds = np.array_split(perm, n_splits)
        for fold_idx, test_group_idx in enumerate(folds, start=1):
            train_group_idx = np.concatenate([f for i, f in enumerate(folds, start=1) if i != fold_idx])
            train_groups = set(group_ids[train_group_idx].tolist())
            test_groups = set(group_ids[test_group_idx].tolist())
            train_records = [r for r in records if f"{r.source_name}::{r.subject_id}" in train_groups]
            test_records = [r for r in records if f"{r.source_name}::{r.subject_id}" in test_groups]
            yield fold_idx, train_records, test_records

def records_to_targets(records: Sequence[SampleRecord]) -> np.ndarray:
    return np.asarray([float(r.target) for r in records], dtype=np.float32)


def records_to_metadata_matrix(records: Sequence[SampleRecord]) -> np.ndarray:
    if not records:
        return np.zeros((0, len(META_FEATURE_NAMES)), dtype=np.float32)
    return np.asarray([r.metadata for r in records], dtype=np.float32)


def decode_metadata_vector(meta: Sequence[float]) -> Dict[str, float | str | None]:
    vals = list(meta) + [0.0] * max(0, len(META_FEATURE_NAMES) - len(meta))

    h_norm = float(vals[0])
    w_norm = float(vals[1])
    bmi_norm = float(vals[2])
    age_norm = float(vals[3])
    sex_code = float(vals[4])

    height_cm = np.nan if h_norm <= 0 else h_norm * 250.0
    weight_kg = np.nan if w_norm <= 0 else w_norm * 250.0
    bmi = np.nan if bmi_norm <= 0 else bmi_norm * 70.0
    age_years = np.nan if age_norm <= 0 else age_norm * 100.0

    if sex_code == 1.0:
        gender = "male"
    elif sex_code == 0.0:
        gender = "female"
    else:
        gender = "unknown"

    return {
        "height_cm": float(height_cm) if np.isfinite(height_cm) else np.nan,
        "weight_kg": float(weight_kg) if np.isfinite(weight_kg) else np.nan,
        "bmi": float(bmi) if np.isfinite(bmi) else np.nan,
        "age_years": float(age_years) if np.isfinite(age_years) else np.nan,
        "sex_code": sex_code,
        "gender": gender,
    }


def make_dataset_bundle(
    split_result: SplitResult,
    batch_size: int = 8,
    num_workers: int = 0,
    augment_train: bool = True,
) -> Dict[str, object]:
    train_ds = TwoViewBodyFatDataset(split_result.train_records, augment=augment_train)
    val_ds = TwoViewBodyFatDataset(split_result.val_records, augment=False)
    test_ds = TwoViewBodyFatDataset(split_result.test_records, augment=False)
    loaders = make_dataloaders(train_ds, val_ds, test_ds, batch_size=batch_size, num_workers=num_workers)
    return {
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
        "loaders": loaders,
    }


def make_dataloaders(
    train_ds: Dataset,
    val_ds: Dataset,
    test_ds: Dataset,
    batch_size: int = 8,
    num_workers: int = 0,
) -> Dict[str, DataLoader]:
    return {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    }