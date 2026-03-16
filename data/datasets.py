from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset

from .preprocess import IMG_SIZE, load_cached_two_channel, preprocess_bodym_silhouette, preprocess_single_image
from .pseudo_labels import pseudo_label_tabular_dataframe, resolve_column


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


class TwoViewBodyFatDataset(Dataset):
    def __init__(self, records: Sequence[SampleRecord]):
        self.records = list(records)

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
                # default to bodym-style silhouette if the path clearly comes from a mask folder
                lower = str(source).lower()
                if any(tok in lower for tok in ["/mask/", "\\mask\\", "/mask_left/", "\\mask_left\\"]):
                    arr = preprocess_bodym_silhouette(source)
                else:
                    arr = preprocess_single_image(source)
            else:
                raise ValueError(f"Unsupported input view: {source}")
        return arr.astype(np.float32)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        front = self._load_view(rec.front_source, rec.front_is_npy, rec.front_kind)
        side = self._load_view(rec.side_source, rec.side_is_npy, rec.side_kind)
        meta = np.asarray(rec.metadata if rec.metadata else [0.0, 0.0, 0.0, -1.0], dtype=np.float32)
        target = np.float32(rec.target)
        return (
            torch.from_numpy(front),
            torch.from_numpy(side),
            torch.from_numpy(meta),
            torch.tensor(target, dtype=torch.float32),
        )


def _read_tabular(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if path.suffix.lower() == ".json":
        return pd.read_json(path)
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


def build_metadata_vector(height_cm, weight_kg, gender=None) -> List[float]:
    h = _safe_num(height_cm)
    w = _safe_num(weight_kg)
    bmi = np.nan
    if np.isfinite(h) and h > 0 and np.isfinite(w) and w > 0:
        bmi = w / ((h / 100.0) ** 2)

    if gender is None:
        sex_code = -1.0
    else:
        s = str(gender).strip().lower()
        if s in {"1", "m", "male", "man"}:
            sex_code = 1.0
        elif s in {"2", "f", "female", "woman"}:
            sex_code = 0.0
        else:
            sex_code = -1.0

    # fixed-range normalization keeps inference simple and avoids training-set-specific scalers
    h_norm = 0.0 if not np.isfinite(h) else h / 250.0
    w_norm = 0.0 if not np.isfinite(w) else w / 250.0
    bmi_norm = 0.0 if not np.isfinite(bmi) else bmi / 70.0
    sex_norm = sex_code
    return [float(h_norm), float(w_norm), float(bmi_norm), float(sex_norm)]


def load_bodym_dataframe(root: str | Path) -> pd.DataFrame:
    possible = find_all_files(root, ["*.csv", "*.xlsx", "*.json"])
    if not possible:
        raise FileNotFoundError("No BodyM metadata table found.")

    best = None
    best_score = -1
    for p in possible:
        try:
            df = _read_tabular(p)
        except Exception:
            continue
        cols = " ".join(str(c).lower() for c in df.columns)
        score = int("height" in cols) + int("weight" in cols) + int("subject" in cols) + int("gender" in cols or "sex" in cols)
        if score > best_score:
            best_score = score
            best = df
    if best is None:
        raise FileNotFoundError("Could not parse a BodyM metadata table.")
    return best


def _build_bodym_pair_map(root: Path) -> Dict[str, Dict[str, Path]]:
    image_files = find_all_files(root, ["*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp"])
    pair_map: Dict[str, Dict[str, Path]] = {}

    for img in image_files:
        lower = str(img).lower()
        stem = img.stem.lower()
        sid = _subject_id_from_name(stem)

        view = None
        if any(tok in lower for tok in ["/mask_left/", "\\mask_left\\"]):
            view = "side"
        elif any(tok in lower for tok in ["/mask/", "\\mask\\"]):
            view = "front"
        elif any(tok in stem for tok in ["front", "frontal", "f_"]):
            view = "front"
        elif any(tok in stem for tok in ["side", "lateral", "profile", "s_"]):
            view = "side"

        if view is None:
            continue
        pair_map.setdefault(sid, {})[view] = img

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

    id_col = resolve_column(df, ["id", "subject id", "subject", "sample id"])
    height_col = resolve_column(df, ["height", "height (cm)"])
    weight_col = resolve_column(df, ["weight", "weight (kg)", "mass"])
    gender_col = resolve_column(df, ["gender", "sex"])

    pair_map = _build_bodym_pair_map(root)

    records: List[SampleRecord] = []
    for _, row in df.iterrows():
        raw_id = str(row[id_col]) if id_col is not None else ""
        sid = _subject_id_from_name(raw_id) if raw_id else ""
        pair = pair_map.get(sid)
        if pair is None and raw_id:
            for k, v in pair_map.items():
                if sid in k or k in sid:
                    pair = v
                    sid = k
                    break
        if not pair or "front" not in pair or "side" not in pair:
            continue

        target = pd.to_numeric(pd.Series([row[target_col]]), errors="coerce").iloc[0]
        if pd.isna(target):
            continue

        metadata = build_metadata_vector(
            row[height_col] if height_col is not None else np.nan,
            row[weight_col] if weight_col is not None else np.nan,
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
    gender_col = resolve_column(pseudo, ["gender", "sex"])

    records: List[SampleRecord] = []
    for _, row in pseudo.iterrows():
        target = pd.to_numeric(pd.Series([row.get("pseudo_bf_percent")]), errors="coerce").iloc[0]
        if pd.isna(target):
            continue

        metadata = build_metadata_vector(
            row[height_col] if height_col is not None else np.nan,
            row[weight_col] if weight_col is not None else np.nan,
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


def split_records(records: Sequence[SampleRecord], val_size: float = 0.15, test_size: float = 0.15, seed: int = 42):
    if len(records) < 3:
        raise ValueError("Need at least 3 records to split train/val/test.")
    indices = list(range(len(records)))
    train_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=seed)
    rel_val = val_size / max(1e-8, 1.0 - test_size)
    train_idx, val_idx = train_test_split(train_idx, test_size=rel_val, random_state=seed)
    return (
        TwoViewBodyFatDataset([records[i] for i in train_idx]),
        TwoViewBodyFatDataset([records[i] for i in val_idx]),
        TwoViewBodyFatDataset([records[i] for i in test_idx]),
    )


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
