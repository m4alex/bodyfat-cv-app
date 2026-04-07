from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import csv
import json
import math
import pickle
import re
from urllib.parse import urlparse

import requests

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .datasets import (
    META_FEATURE_NAMES,
    _build_bodym_pair_map,
    _subject_id_from_name,
    build_hf_dataframe,
    build_metadata_vector,
    find_all_files,
    load_bodym_dataframe,
    resolve_column,
)
from .preprocess import (
    load_cached_two_channel,
    load_vertices_from_3d_file,
    preprocess_bodym_silhouette,
    preprocess_single_image,
    render_view_from_vertices,
)
from .pseudo_labels import build_standardized_feature_frame


MEASUREMENT_TARGET_NAMES = [
    "height",
    "weight",
    "chest",
    "waist",
    "hip",
    "neck",
    "abdomen",
    "thigh",
]

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}
_MESH_EXTS = {".obj", ".ply", ".stl", ".off", ".npy"}


@dataclass
class MeasurementSampleRecord:
    front_source: str
    side_source: str
    subject_id: str
    source_name: str
    targets: List[float]
    target_mask: List[float]
    metadata: List[float] | None = None
    front_is_npy: bool = False
    side_is_npy: bool = False
    front_kind: str = "auto"
    side_kind: str = "auto"

    @property
    def group_id(self) -> str:
        return f"{self.source_name}::{self.subject_id}"


@dataclass
class MeasurementSplitResult:
    train_records: List[MeasurementSampleRecord]
    val_records: List[MeasurementSampleRecord]
    test_records: List[MeasurementSampleRecord]
    audit: Dict[str, object]


@dataclass
class MeasurementTargetNormalizer:
    target_names: List[str]
    means: List[float]
    stds: List[float]

    @classmethod
    def fit(cls, records: Sequence[MeasurementSampleRecord]) -> "MeasurementTargetNormalizer":
        if not records:
            raise ValueError("Cannot fit normalizer on empty record list.")
        targets = np.asarray([r.targets for r in records], dtype=np.float32)
        masks = np.asarray([r.target_mask for r in records], dtype=np.float32)
        means: List[float] = []
        stds: List[float] = []
        for j in range(targets.shape[1]):
            vals = targets[masks[:, j] > 0.5, j]
            if len(vals) == 0:
                means.append(0.0)
                stds.append(1.0)
            else:
                means.append(float(np.mean(vals)))
                sd = float(np.std(vals))
                stds.append(sd if sd > 1e-6 else 1.0)
        return cls(target_names=list(MEASUREMENT_TARGET_NAMES), means=means, stds=stds)

    def transform(self, targets: np.ndarray) -> np.ndarray:
        means = np.asarray(self.means, dtype=np.float32)
        stds = np.asarray(self.stds, dtype=np.float32)
        return (targets - means) / stds

    def inverse_transform(self, preds: np.ndarray) -> np.ndarray:
        means = np.asarray(self.means, dtype=np.float32)
        stds = np.asarray(self.stds, dtype=np.float32)
        return preds * stds + means

    def to_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "target_names": self.target_names,
            "means": self.means,
            "stds": self.stds,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def from_json(cls, path: str | Path) -> "MeasurementTargetNormalizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            target_names=list(payload["target_names"]),
            means=[float(x) for x in payload["means"]],
            stds=[float(x) for x in payload["stds"]],
        )


class TwoViewMeasurementDataset(Dataset):
    def __init__(self, records: Sequence[MeasurementSampleRecord], normalizer: MeasurementTargetNormalizer, augment: bool = False):
        self.records = list(records)
        self.normalizer = normalizer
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
        elif kind in {"mesh_front", "mesh_side"}:
            vertices = _load_vertices_any(Path(source))
            render = render_view_from_vertices(vertices, view="front" if kind == "mesh_front" else "side")
            arr = render.two_channel()
        else:
            suffix = Path(source).suffix.lower()
            if suffix == ".npy":
                try:
                    arr = load_cached_two_channel(source)
                except Exception:
                    vertices = _load_vertices_any(Path(source))
                    render = render_view_from_vertices(vertices, view="front")
                    arr = render.two_channel()
            elif suffix in _IMAGE_EXTS:
                lower = str(source).lower()
                if any(tok in lower for tok in ["/mask/", "\\mask\\", "/mask_left/", "\\mask_left\\"]):
                    arr = preprocess_bodym_silhouette(source)
                else:
                    arr = preprocess_single_image(source)
            elif suffix in _MESH_EXTS:
                vertices = _load_vertices_any(Path(source))
                render = render_view_from_vertices(vertices, view="front")
                arr = render.two_channel()
            else:
                raise ValueError(f"Unsupported measurement input view: {source}")
        return arr.astype(np.float32)

    def _augment_view(self, x: np.ndarray) -> np.ndarray:
        if not self.augment:
            return x
        out = x.copy()
        shift_y = int(np.random.randint(-6, 7))
        shift_x = int(np.random.randint(-6, 7))
        out = np.roll(out, shift=(0, shift_y, shift_x), axis=(0, 1, 2))
        depth_gain = float(np.random.uniform(0.95, 1.05))
        out[1] = np.clip(out[1] * depth_gain, 0.0, 1.0)
        noise = np.random.normal(0.0, 0.01, size=out[1].shape).astype(np.float32)
        out[1] = np.clip(out[1] + noise * (out[0] > 0.5), 0.0, 1.0)
        return out.astype(np.float32)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        front = self._augment_view(self._load_view(rec.front_source, rec.front_is_npy, rec.front_kind))
        side = self._augment_view(self._load_view(rec.side_source, rec.side_is_npy, rec.side_kind))

        meta = np.asarray(
            rec.metadata if rec.metadata is not None else [0.0] * len(META_FEATURE_NAMES),
            dtype=np.float32,
        )

        raw_targets = np.asarray(rec.targets, dtype=np.float32)
        norm_targets = self.normalizer.transform(raw_targets)
        target_mask = np.asarray(rec.target_mask, dtype=np.float32)

        return (
            torch.from_numpy(front),
            torch.from_numpy(side),
            torch.from_numpy(meta),
            torch.from_numpy(norm_targets.astype(np.float32)),
            torch.from_numpy(target_mask.astype(np.float32)),
            torch.from_numpy(raw_targets.astype(np.float32)),
        )

def _read_tabular(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix in {".txt", ".dat"}:
        try:
            return pd.read_csv(path, delim_whitespace=True)
        except Exception:
            return pd.read_csv(path)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported table format: {path}")


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in _IMAGE_EXTS


def _is_mesh_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in _MESH_EXTS


def _safe_float(x) -> float:
    try:
        v = float(x)
    except Exception:
        return np.nan
    if np.isnan(v) or np.isinf(v):
        return np.nan
    return float(v)


def _row_to_target_lists(row: pd.Series) -> tuple[list[float], list[float]]:
    targets: List[float] = []
    mask: List[float] = []
    for name in MEASUREMENT_TARGET_NAMES:
        value = pd.to_numeric(pd.Series([row.get(name)]), errors="coerce").iloc[0]
        if pd.isna(value):
            targets.append(0.0)
            mask.append(0.0)
        else:
            targets.append(float(value))
            mask.append(1.0)
    return targets, mask


def _guess_image_reference_keys(value: object) -> list[str]:
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return []
    p = Path(s)
    stem = p.stem.lower()
    name = p.name.lower()
    keys = [stem, name]
    digits = re.findall(r"\d+", stem)
    if digits:
        keys.extend(digits)
        keys.append(digits[-1])
        keys.append(digits[0])
    if "/" in s or "\\" in s:
        keys.append(str(p).replace("\\", "/").lower())
    return list(dict.fromkeys([k for k in keys if k]))


def _index_images_by_keys(image_files: Sequence[Path]) -> Dict[str, List[Path]]:
    out: Dict[str, List[Path]] = {}
    for img in image_files:
        keys = set(_guess_image_reference_keys(img.name) + _guess_image_reference_keys(img.stem) + _guess_image_reference_keys(img.relative_to(img.parents[0])))
        keys.add(img.stem.lower())
        for d in re.findall(r"\d+", img.stem.lower()):
            keys.add(d)
        for key in keys:
            out.setdefault(key, []).append(img)
    return out


def _choose_front_side_from_named_images(images: Sequence[Path]) -> tuple[Optional[Path], Optional[Path]]:
    if not images:
        return None, None
    images = sorted(images)
    front = None
    side = None
    for img in images:
        low = img.name.lower()
        if front is None and any(tok in low for tok in ["front", "frontal", "anterior", "_f", "-f"]):
            front = img
        if side is None and any(tok in low for tok in ["side", "profile", "lateral", "_s", "-s", "left", "right"]):
            side = img
    if front is None and images:
        front = images[0]
    if side is None:
        for img in images:
            if img != front:
                side = img
                break
    if side is None:
        side = front
    return front, side


def _load_openpose_keypoints(json_path: Path) -> Optional[np.ndarray]:
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    people = payload.get("people") if isinstance(payload, dict) else None
    if not people:
        return None

    def _score(person: dict) -> float:
        vals = np.asarray(person.get("pose_keypoints_2d", []), dtype=np.float32)
        if vals.size % 3 != 0:
            return -1.0
        return float((vals.reshape(-1, 3)[:, 2] > 0.05).sum())

    best = max(people, key=_score)
    vals = np.asarray(best.get("pose_keypoints_2d", []), dtype=np.float32)
    if vals.size % 3 != 0 or vals.size == 0:
        return None
    return vals.reshape(-1, 3)


def _keypoint_frontality_score(kps: Optional[np.ndarray]) -> float:
    if kps is None or len(kps) < 13:
        return np.nan
    conf = kps[:, 2]
    neck = kps[1, :2] if conf[1] > 0.05 else None
    r_sh = kps[2, :2] if conf[2] > 0.05 else None
    l_sh = kps[5, :2] if conf[5] > 0.05 else None
    r_hip = kps[9, :2] if conf[9] > 0.05 else None
    l_hip = kps[12, :2] if conf[12] > 0.05 else None

    if neck is None:
        return np.nan

    spans = []
    if r_sh is not None and l_sh is not None:
        spans.append(float(np.linalg.norm(r_sh - l_sh)))
    if r_hip is not None and l_hip is not None:
        spans.append(float(np.linalg.norm(r_hip - l_hip)))
    if not spans:
        return np.nan

    y_vals = kps[conf > 0.05, 1]
    if len(y_vals) < 3:
        return np.nan
    body_h = float(np.max(y_vals) - np.min(y_vals))
    if body_h < 1e-6:
        return np.nan
    return max(spans) / body_h

def _choose_front_side_with_keypoints(images: Sequence[Path], keypoint_lookup: Dict[str, Path] | None = None) -> tuple[Optional[Path], Optional[Path]]:
    front, side = _choose_front_side_from_named_images(images)
    named_ok = False
    if front is not None and side is not None:
        if front != side or len(images) == 1:
            named_ok = any(tok in front.name.lower() for tok in ["front", "frontal", "anterior"]) or any(
                tok in side.name.lower() for tok in ["side", "profile", "lateral", "left", "right"]
            )
    if named_ok:
        return front, side

    scored: List[Tuple[float, Path]] = []
    for img in sorted(images):
        score = np.nan
        if keypoint_lookup is not None:
            sid = _leading_subject_id(img.parent.parent.name if img.parent.parent != img.parent else img.parent.name)
            kp_path = (
                keypoint_lookup.get(f"{sid}::{img.stem.lower()}") or
                keypoint_lookup.get(img.as_posix().lower()) or
                keypoint_lookup.get(img.stem.lower())
            )
            if kp_path is not None:
                score = _keypoint_frontality_score(_load_openpose_keypoints(kp_path))

        if np.isnan(score):
            low = img.name.lower()
            if any(tok in low for tok in ["front", "frontal", "anterior"]):
                score = 10.0
            elif any(tok in low for tok in ["side", "profile", "lateral", "left", "right"]):
                score = -10.0
            else:
                score = 0.0

        scored.append((float(score), img))

    if not scored:
        return None, None

    scored.sort(key=lambda x: x[0])
    side_img = scored[0][1]
    front_img = scored[-1][1]
    if front_img == side_img:
        side_img = scored[1][1] if len(scored) > 1 else front_img
    return front_img, side_img

def _find_hbw_root(root: Path) -> Path:
    candidates = [
        root / "raw" / "HBW",
        root / "HBW",
        root / "raw",
        root,
    ]
    for c in candidates:
        if (c / "images").exists() and (c / "smplx").exists():
            return c
    raise FileNotFoundError(f"HBW images or smplx alignments were not found under {root}")


def _leading_subject_id(text: str) -> str:
    s = str(text).strip()
    m = re.match(r"^(\d+)", s)
    if m:
        return str(int(m.group(1)))
    return _subject_id_from_name(s)

def _build_hbw_keypoint_lookup(keypoint_root: Path) -> Dict[str, Path]:
    lookup: Dict[str, Path] = {}
    if not keypoint_root.exists():
        return lookup

    for js in keypoint_root.rglob("*.json"):
        lookup[js.stem.lower()] = js
        lookup[js.as_posix().lower()] = js

        try:
            subject_folder = js.parent.parent.name
            sid = _leading_subject_id(subject_folder)
            lookup[f"{sid}::{js.stem.lower()}"] = js
        except Exception:
            pass

    return lookup

def _load_vertices_any(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        arr = np.asarray(arr)
        if arr.ndim == 2 and arr.shape[1] == 3:
            return arr.astype(np.float32)
        raise ValueError(f"Unsupported vertex array shape at {path}: {arr.shape}")
    return load_vertices_from_3d_file(path)


def _infer_axis_roles(vertices: np.ndarray) -> tuple[int, int, int]:
    ranges = np.ptp(vertices, axis=0)
    max_range = float(np.max(ranges))
    # Most human body mesh datasets in this project are y-up. Prefer y as vertical
    # when it is reasonably close to the largest extent.
    if ranges[1] >= 0.75 * max_range:
        vertical_axis = 1
    else:
        vertical_axis = int(np.argmax(ranges))
    other_axes = [0, 1, 2]
    other_axes.remove(vertical_axis)
    if ranges[other_axes[0]] >= ranges[other_axes[1]]:
        width_axis, depth_axis = other_axes[0], other_axes[1]
    else:
        width_axis, depth_axis = other_axes[1], other_axes[0]
    return vertical_axis, width_axis, depth_axis


def _infer_length_scale_to_cm(height_extent: float) -> float:
    if not np.isfinite(height_extent) or height_extent <= 0:
        return 1.0
    if height_extent < 3.0:
        return 100.0  # meters -> cm
    if height_extent > 300.0:
        return 0.1    # millimeters -> cm
    return 1.0       # already cm-ish


def _ellipse_circumference(width: float, depth: float) -> float:
    if not np.isfinite(width) or not np.isfinite(depth) or width <= 0 or depth <= 0:
        return np.nan
    a = width / 2.0
    b = depth / 2.0
    return float(math.pi * (3.0 * (a + b) - math.sqrt(max((3 * a + b) * (a + 3 * b), 1e-8))))


def _slice_span(vertices: np.ndarray, frac: float, vertical_axis: int, width_axis: int, depth_axis: int) -> tuple[float, float]:
    v = vertices[:, vertical_axis]
    low = float(np.min(v))
    high = float(np.max(v))
    extent = high - low
    if extent <= 1e-8:
        return np.nan, np.nan
    center = low + frac * extent
    for band_frac in [0.02, 0.03, 0.05, 0.08, 0.12]:
        band = band_frac * extent
        keep = np.abs(v - center) <= band
        if int(keep.sum()) >= 25:
            w_vals = vertices[keep, width_axis]
            d_vals = vertices[keep, depth_axis]
            q_lo, q_hi = 0.10, 0.90
            w = float(np.quantile(w_vals, q_hi) - np.quantile(w_vals, q_lo))
            d = float(np.quantile(d_vals, q_hi) - np.quantile(d_vals, q_lo))
            return w, d
    return np.nan, np.nan


def _estimate_weight_from_mesh(path: Path, vertices: np.ndarray, height_extent: float) -> float:
    unit_scale_to_cm = _infer_length_scale_to_cm(height_extent)
    try:
        import trimesh

        mesh_or_scene = trimesh.load(str(path), force="scene")
        if isinstance(mesh_or_scene, trimesh.Scene):
            meshes = [g for g in mesh_or_scene.geometry.values() if hasattr(g, "faces") and getattr(g, "faces", None) is not None]
            if not meshes:
                return np.nan
            mesh = trimesh.util.concatenate(tuple(meshes))
        else:
            mesh = mesh_or_scene
        vol = abs(float(mesh.volume))
        if not np.isfinite(vol) or vol <= 0:
            return np.nan
        if unit_scale_to_cm == 100.0:
            vol_m3 = vol
        elif unit_scale_to_cm == 1.0:
            vol_m3 = vol / 1_000_000.0
        else:
            vol_m3 = vol / 1_000_000_000.0
        weight_kg = vol_m3 * 985.0
        if 20.0 <= weight_kg <= 250.0:
            return float(weight_kg)
    except Exception:
        pass
    return np.nan


def mesh_to_measurement_targets(mesh_path: str | Path) -> tuple[list[float], list[float]]:
    path = Path(mesh_path)
    vertices = _load_vertices_any(path)
    vertical_axis, width_axis, depth_axis = _infer_axis_roles(vertices)
    height_extent = float(np.ptp(vertices[:, vertical_axis]))
    scale_to_cm = _infer_length_scale_to_cm(height_extent)

    slice_fracs = {
        "neck": 0.84,
        "chest": 0.73,
        "abdomen": 0.60,
        "waist": 0.56,
        "hip": 0.50,
        "thigh": 0.34,
    }

    circumferences: Dict[str, float] = {}
    for name, frac in slice_fracs.items():
        w, d = _slice_span(vertices, frac, vertical_axis, width_axis, depth_axis)
        circ = _ellipse_circumference(w * scale_to_cm, d * scale_to_cm)
        circumferences[name] = circ

    height_cm = height_extent * scale_to_cm
    weight_kg = _estimate_weight_from_mesh(path, vertices, height_extent)

    values = {
        "height": float(height_cm) if 80.0 <= height_cm <= 250.0 else np.nan,
        "weight": weight_kg,
        "chest": circumferences["chest"],
        "waist": circumferences["waist"],
        "hip": circumferences["hip"],
        "neck": circumferences["neck"],
        "abdomen": circumferences["abdomen"],
        "thigh": circumferences["thigh"],
    }

    targets: List[float] = []
    mask: List[float] = []
    for name in MEASUREMENT_TARGET_NAMES:
        val = _safe_float(values.get(name, np.nan))
        if np.isfinite(val):
            targets.append(val)
            mask.append(1.0)
        else:
            targets.append(0.0)
            mask.append(0.0)
    return targets, mask


def _build_bodym_measurement_frame(root: Path) -> pd.DataFrame:
    best = load_bodym_dataframe(root).copy()
    best["__source__"] = "bodym"
    return best

def build_bodym_measurement_records(root: str | Path) -> List[MeasurementSampleRecord]:
    root = Path(root)
    raw_df = _build_bodym_measurement_frame(root)
    std_df = build_standardized_feature_frame(raw_df)
    id_col = resolve_column(raw_df, ["subject_id", "id", "subject id", "subject", "sample id"])
    pair_map = _build_bodym_pair_map(root)

    records: List[MeasurementSampleRecord] = []
    for idx, row in raw_df.iterrows():
        raw_id = str(row[id_col]).strip() if id_col is not None else ""
        sid = raw_id if raw_id and raw_id.lower() != "nan" else ""
        pair = pair_map.get(sid)
        if pair is None and raw_id:
            for k, v in pair_map.items():
                if sid in k or k in sid:
                    pair = v
                    sid = k
                    break
        if not pair or "front" not in pair or "side" not in pair:
            continue
        targets, mask = _row_to_target_lists(std_df.iloc[idx])
        if sum(mask) == 0:
            continue
        meta = build_metadata_vector(std_df.iloc[idx].get("height"), std_df.iloc[idx].get("weight"), std_df.iloc[idx].get("age"), std_df.iloc[idx].get("gender"))
        records.append(
            MeasurementSampleRecord(
                front_source=str(pair["front"]),
                side_source=str(pair["side"]),
                subject_id=sid,
                source_name="bodym",
                targets=targets,
                target_mask=mask,
                metadata=meta,
                front_kind="silhouette",
                side_kind="silhouette",
            )
        )
    return records


def build_hf_measurement_records(root: str | Path) -> List[MeasurementSampleRecord]:
    root = Path(root)
    raw_df = build_hf_dataframe(root)
    raw_df = raw_df.copy()
    raw_df["__source__"] = "hf_body_measurements"
    std_df = build_standardized_feature_frame(raw_df)

    records: List[MeasurementSampleRecord] = []
    for idx, row in raw_df.iterrows():
        targets, mask = _row_to_target_lists(std_df.iloc[idx])
        if sum(mask) == 0:
            continue
        front_path = str(row["__front_path__"])
        side_path = str(row["__side_path__"])
        sid = str(row.get("__subject_id__", Path(front_path).parent.name))
        meta = build_metadata_vector(std_df.iloc[idx].get("height"), std_df.iloc[idx].get("weight"), std_df.iloc[idx].get("age"), std_df.iloc[idx].get("gender"))
        records.append(
            MeasurementSampleRecord(
                front_source=front_path,
                side_source=side_path,
                subject_id=sid,
                source_name="hf_body_measurements",
                targets=targets,
                target_mask=mask,
                metadata=meta,
                front_kind="photo",
                side_kind="photo",
            )
        )
    return records


def _read_zenodo_mat_as_dataframe(mat_path: Path) -> pd.DataFrame:
    try:
        from scipy.io import loadmat
    except Exception as e:
        raise RuntimeError("scipy is required to read Zenodo .mat measurement files") from e

    data = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    candidates = []
    for key, value in data.items():
        if key.startswith("__"):
            continue
        arr = value
        if isinstance(arr, np.ndarray):
            if arr.dtype.names:
                try:
                    flat = pd.DataFrame.from_records(arr)
                    if len(flat) > 0:
                        candidates.append(flat)
                except Exception:
                    pass
            elif arr.ndim == 2 and min(arr.shape) > 1:
                rows, cols = arr.shape
                if rows >= cols:
                    df = pd.DataFrame(arr)
                else:
                    df = pd.DataFrame(arr.T)
                candidates.append(df)
    if not candidates:
        raise ValueError(f"Could not find a usable measurement matrix inside {mat_path}")
    best = max(candidates, key=lambda df: df.shape[0] * df.shape[1])
    best = best.copy()
    best.columns = [str(c) for c in best.columns]
    return best


def _find_measurement_table(root: Path) -> Optional[pd.DataFrame]:
    tables = sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls", ".txt", ".dat", ".json", ".mat"}])
    best_df = None
    best_score = -1
    for path in tables:
        try:
            if path.suffix.lower() == ".mat":
                df = _read_zenodo_mat_as_dataframe(path)
            else:
                df = _read_tabular(path)
        except Exception:
            continue
        if df is None or len(df) == 0:
            continue
        cols = " ".join(str(c).lower() for c in df.columns)
        score = (
            int("height" in cols)
            + int("weight" in cols)
            + int("waist" in cols)
            + int("hip" in cols or "hips" in cols)
            + int("chest" in cols or "bust" in cols)
            + int("neck" in cols)
            + int("thigh" in cols)
        )
        if score > best_score:
            best_score = score
            best_df = df.copy()
    return best_df


def _asset_subject_id(path: Path) -> str:
    for source in [path.stem, path.parent.name, path.parent.parent.name if path.parent.parent != path.parent else ""]:
        sid = _subject_id_from_name(source)
        if sid and sid != Path(source).stem.lower():
            return sid
    return _subject_id_from_name(path.stem)


def _group_assets_by_subject(paths: Sequence[Path]) -> Dict[str, List[Path]]:
    out: Dict[str, List[Path]] = {}
    for p in paths:
        out.setdefault(_asset_subject_id(p), []).append(p)
    return out



def _slugify_text(value: object) -> str:
    s = str(value).strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def _coalesce_numeric_columns(df: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    series_list: list[pd.Series] = []
    for col in columns:
        if col in df.columns:
            series_list.append(pd.to_numeric(df[col], errors="coerce"))
    if not series_list:
        return pd.Series(np.nan, index=df.index, dtype=np.float32)
    out = series_list[0].copy()
    for s in series_list[1:]:
        out = out.combine_first(s)
    return out.astype(np.float32)


def _mean_numeric_columns(df: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    existing = [c for c in columns if c in df.columns]
    if not existing:
        return pd.Series(np.nan, index=df.index, dtype=np.float32)
    return df[existing].apply(pd.to_numeric, errors="coerce").mean(axis=1).astype(np.float32)


def _prepare_mendeley_3d_body_scans_table(raw_df: pd.DataFrame) -> pd.DataFrame:
    work = raw_df.copy()
    if "Scan Code" in work.columns and "scan code" not in work.columns:
        work["scan code"] = work["Scan Code"].astype(str)
    if "Scan Code" in work.columns and "subject_id" not in work.columns:
        scan_numeric = pd.to_numeric(work["Scan Code"], errors="coerce")
        work["subject_id"] = scan_numeric.map(
            lambda v: str(int(v)) if pd.notna(v) else np.nan
        )

    work["height"] = _coalesce_numeric_columns(work, ["Height cm", "Subject Height"])
    work["weight"] = _coalesce_numeric_columns(work, ["Weight kg"])
    work["age"] = _coalesce_numeric_columns(work, ["Age"])
    work["gender"] = work["Gender"] if "Gender" in work.columns else np.nan

    work["chest"] = _coalesce_numeric_columns(
        work,
        [
            "Chest / Bust Circum Tape Measure",
            "Bust Girth With Drop Tape Measure",
            "Axilla Chest Circumference Tape Measure",
            "Hinged Bust Circumference",
            "Hinged Upper Bust Circumference",
            "Underbust Circum Tape Measure",
        ],
    )
    work["waist"] = _coalesce_numeric_columns(
        work,
        [
            "Waist Circum Tape Measure",
            "Narrow Waist Tape Measure",
            "Front Waist Tape Measure",
            "Horizontal Waist Tape Measure",
            "Pants Waist Tape Measure",
            "Narrow Waist",
            "Waist at 50%",
        ],
    )
    work["hip"] = _coalesce_numeric_columns(
        work,
        [
            "Hip Circum Tape Measure",
            "Seat Circum Tape Measure",
            "Front Hip Tape Measure",
        ],
    )
    work["neck"] = _coalesce_numeric_columns(
        work,
        [
            "Neck Circumference",
            "Collar Circumference",
        ],
    )
    work["abdomen"] = _coalesce_numeric_columns(
        work,
        [
            "Abdomen Circum Tape Measure",
            "Stomach Max Circum Tape Measure",
            "Stomach FP Circum Tape Measure",
        ],
    )
    work["thigh"] = _mean_numeric_columns(
        work,
        [
            "Thigh Circumference Left",
            "Thigh Circumference Right",
            "MidThigh Circumference Left",
            "MidThigh Circumference Right",
        ],
    )
    return work


def _find_first_file(root: Path, filename: str) -> Optional[Path]:
    matches = sorted(root.rglob(filename))
    return matches[0] if matches else None

def _normalize_model_agency_name_list(values: Sequence[str] | str | None) -> set[str]:
    if values is None:
        return set()
    if isinstance(values, str):
        values = values.split(",")
    return {str(v).strip() for v in values if str(v).strip()}

def _filter_model_agency_payload(
    payload: Dict[str, object],
    agency_allowlist: Sequence[str] | str | None = None,
    agency_skiplist: Sequence[str] | str | None = None,
) -> Dict[str, object]:
    allow = _normalize_model_agency_name_list(agency_allowlist)
    skip = _normalize_model_agency_name_list(agency_skiplist)

    filtered: Dict[str, object] = {}
    for agency, info in payload.items():
        agency_name = str(agency).strip()
        if allow and agency_name not in allow:
            continue
        if agency_name in skip:
            continue
        filtered[agency_name] = info
    return filtered
    
def _load_model_agency_manifest_rows(manifest_path: Path) -> list[dict[str, str]]:
    if not manifest_path.exists():
        return []
    try:
        with manifest_path.open("r", newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def _write_model_agency_manifest_rows(
    manifest_path: Path,
    rows: Sequence[dict[str, object]],
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["agency", "model_name", "subject_id", "url", "status", "local_path"]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

def _load_model_agency_identity_map(root: Path) -> Dict[tuple[str, str], str]:
    pkl_path = _find_first_file(root, "final_identities.pkl")
    if pkl_path is None:
        return {}
    try:
        payload = pickle.loads(pkl_path.read_bytes())
    except Exception:
        return {}
    out: Dict[tuple[str, str], str] = {}
    if isinstance(payload, dict):
        items = payload.items()
    else:
        return {}
    for key, value in items:
        if not isinstance(key, tuple) or len(key) != 2:
            continue
        agency, name = str(key[0]), str(key[1])
        out[(agency, name)] = f"ma_{int(value)}" if str(value).strip().isdigit() else _slugify_text(value)
    return out


def _load_model_agency_attribute_lookup(root: Path) -> Dict[tuple[str, str], Dict[str, float]]:
    attr_path = _find_first_file(root, "attributes.json")
    if attr_path is None:
        return {}
    try:
        payload = json.loads(attr_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: Dict[tuple[str, str], Dict[str, float]] = {}
    if not isinstance(payload, dict):
        return out
    for agency, info in payload.items():
        if not isinstance(info, dict):
            continue
        for name, values in info.items():
            if not isinstance(values, dict):
                continue
            out[(str(agency), str(name))] = {
                "guess_weight": float(values.get("guess_weight")) if values.get("guess_weight") is not None else np.nan,
                "guess_height": float(values.get("guess_height")) if values.get("guess_height") is not None else np.nan,
                "guess_age": float(values.get("guess_age")) if values.get("guess_age") is not None else np.nan,
            }
    return out

def _url_to_image_suffix(url: str) -> str:
    parsed = urlparse(str(url))
    suffix = Path(parsed.path).suffix.lower()
    if suffix in _IMAGE_EXTS:
        return suffix
    return ".jpg"

def _download_model_agency_images_from_metadata(
    root: Path,
    payload: Dict[str, object],
    identity_map: Dict[tuple[str, str], str],
    max_images_per_subject: int = 2,
    max_subjects: int | None = None,
    timeout: int = 20,
    agency_allowlist: Sequence[str] | str | None = None,
    agency_skiplist: Sequence[str] | str | None = None,
) -> tuple[List[Path], Path]:
    image_root = root / "downloaded_images"
    image_root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "downloaded_images_manifest.csv"
    payload = _filter_model_agency_payload(
        payload,
        agency_allowlist=agency_allowlist,
        agency_skiplist=agency_skiplist,
    )

    # Load prior manifest so restarts can resume instead of starting over.
    manifest_rows = _load_model_agency_manifest_rows(manifest_path)
    manifest_by_key: dict[tuple[str, str], dict[str, str]] = {}
    for row in manifest_rows:
        subject_id = str(row.get("subject_id", "")).strip()
        url = str(row.get("url", "")).strip()
        if subject_id and url:
            manifest_by_key[(subject_id, url)] = dict(row)

    existing_images = [p for p in image_root.rglob("*") if _is_image_file(p)]
    total_subject_candidates = 0
    for agency, info in payload.items():
        if not isinstance(info, dict):
            continue
        total_subject_candidates += len(list(info.get("model_name", [])))

    print(
        "[model_agency] starting/resuming download pass | "
        f"existing_images={len(existing_images)} | "
        f"manifest_rows={len(manifest_by_key)} | "
        f"max_images_per_subject={max_images_per_subject} | "
        f"subject_candidates={total_subject_candidates}",
        flush=True,
    )

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
            )
        }
    )

    subject_counter = 0
    scanned_subjects = 0
    skipped_complete_subjects = 0
    subjects_with_any_image = 0
    new_downloads = 0
    failure_count = 0

    for agency, info in payload.items():
        if max_subjects is not None and subject_counter >= max_subjects:
            break
        if not isinstance(info, dict):
            continue

        names = list(info.get("model_name", []))
        image_urls = list(info.get("image_urls", []))

        for idx, name in enumerate(names):
            if max_subjects is not None and subject_counter >= max_subjects:
                break

            scanned_subjects += 1

            urls = image_urls[idx] if idx < len(image_urls) else []
            if not isinstance(urls, list) or not urls:
                if scanned_subjects % 25 == 0:
                    current_files = sum(1 for p in image_root.rglob("*") if _is_image_file(p))
                    print(
                        "[model_agency] progress | "
                        f"scanned_subjects={scanned_subjects}/{total_subject_candidates} | "
                        f"subjects_with_any_image={subjects_with_any_image} | "
                        f"skipped_complete={skipped_complete_subjects} | "
                        f"new_downloads={new_downloads} | "
                        f"failures={failure_count} | "
                        f"files_on_disk={current_files}",
                        flush=True,
                    )
                continue

            subject_id = identity_map.get((str(agency), str(name)), _slugify_text(f"{agency}_{name}"))
            subject_dir = image_root / subject_id
            subject_dir.mkdir(parents=True, exist_ok=True)

            existing_subject_images = sorted(
                [p for p in subject_dir.iterdir() if p.is_file() and _is_image_file(p)]
            )
            saved_here = min(len(existing_subject_images), max_images_per_subject)

            if saved_here > 0:
                subjects_with_any_image += 1

            # If already complete from a previous run, skip immediately.
            if saved_here >= max_images_per_subject:
                skipped_complete_subjects += 1
                subject_counter += 1
                if scanned_subjects % 25 == 0:
                    current_files = sum(1 for p in image_root.rglob("*") if _is_image_file(p))
                    print(
                        "[model_agency] progress | "
                        f"scanned_subjects={scanned_subjects}/{total_subject_candidates} | "
                        f"subjects_with_any_image={subjects_with_any_image} | "
                        f"skipped_complete={skipped_complete_subjects} | "
                        f"new_downloads={new_downloads} | "
                        f"failures={failure_count} | "
                        f"files_on_disk={current_files}",
                        flush=True,
                    )
                continue

            for url in urls:
                if saved_here >= max_images_per_subject:
                    break
                if not isinstance(url, str) or not url.strip():
                    continue

                key = (subject_id, url)
                prior = manifest_by_key.get(key)

                # Skip only confirmed successful downloads with an existing local file.
                if prior is not None and str(prior.get("status", "")).strip() == "downloaded":
                    local_path = str(prior.get("local_path", "")).strip()
                    if local_path and Path(local_path).exists():
                        continue

                try:
                    response = session.get(str(url), stream=True, timeout=timeout, allow_redirects=True)
                    response.raise_for_status()

                    content_type = response.headers.get("Content-Type", "").lower()
                    if "image" not in content_type and _url_to_image_suffix(str(url)) not in _IMAGE_EXTS:
                        raise ValueError(f"unexpected content type: {content_type or 'unknown'}")

                    role = "front" if saved_here == 0 else "side" if saved_here == 1 else "extra"
                    suffix = _url_to_image_suffix(str(url))
                    out_path = subject_dir / f"{subject_id}_{role}_{saved_here:02d}{suffix}"

                    with open(out_path, "wb") as f:
                        for chunk in response.iter_content(chunk_size=1024 * 128):
                            if chunk:
                                f.write(chunk)

                    row = {
                        "agency": str(agency),
                        "model_name": str(name),
                        "subject_id": subject_id,
                        "url": str(url),
                        "status": "downloaded",
                        "local_path": str(out_path),
                    }
                    manifest_by_key[key] = row
                    _write_model_agency_manifest_rows(manifest_path, list(manifest_by_key.values()))

                    saved_here += 1
                    new_downloads += 1

                    print(
                        "[model_agency] downloaded | "
                        f"subject={subject_id} | "
                        f"saved_here={saved_here}/{max_images_per_subject} | "
                        f"new_downloads={new_downloads} | "
                        f"path={out_path}",
                        flush=True,
                    )

                except Exception as exc:
                    failure_count += 1
                    row = {
                        "agency": str(agency),
                        "model_name": str(name),
                        "subject_id": subject_id,
                        "url": str(url),
                        "status": f"failed: {type(exc).__name__}",
                        "local_path": "",
                    }
                    manifest_by_key[key] = row
                    _write_model_agency_manifest_rows(manifest_path, list(manifest_by_key.values()))

                    if failure_count % 25 == 0:
                        current_files = sum(1 for p in image_root.rglob("*") if _is_image_file(p))
                        print(
                            "[model_agency] failures accumulating | "
                            f"failures={failure_count} | "
                            f"latest_subject={subject_id} | "
                            f"latest_error={type(exc).__name__} | "
                            f"files_on_disk={current_files}",
                            flush=True,
                        )
                    continue

            if saved_here > 0:
                subject_counter += 1

            if scanned_subjects % 25 == 0:
                current_files = sum(1 for p in image_root.rglob("*") if _is_image_file(p))
                print(
                    "[model_agency] progress | "
                    f"scanned_subjects={scanned_subjects}/{total_subject_candidates} | "
                    f"subjects_with_any_image={subjects_with_any_image} | "
                    f"skipped_complete={skipped_complete_subjects} | "
                    f"new_downloads={new_downloads} | "
                    f"failures={failure_count} | "
                    f"files_on_disk={current_files}",
                    flush=True,
                )

    downloaded_images = [p for p in image_root.rglob("*") if _is_image_file(p)]
    print(
        "[model_agency] finished download pass | "
        f"total_files={len(downloaded_images)} | "
        f"new_downloads={new_downloads} | "
        f"failures={failure_count} | "
        f"manifest={manifest_path}",
        flush=True,
    )
    return downloaded_images, manifest_path

def _build_records_from_image_table(
    raw_df: pd.DataFrame,
    std_df: pd.DataFrame,
    source_name: str,
    image_files: Sequence[Path],
    filename_aliases: Sequence[str] = ("image", "image name", "filename", "file", "photo", "img"),
    id_aliases: Sequence[str] = ("id", "subject id", "subject", "sample id"),
    use_same_image_as_fallback: bool = True,
) -> List[MeasurementSampleRecord]:
    image_index = _index_images_by_keys(image_files)
    image_col = resolve_column(raw_df, list(filename_aliases))
    id_col = resolve_column(raw_df, list(id_aliases))

    sorted_images = sorted(image_files)
    rows_to_images: Dict[int, Tuple[Optional[Path], Optional[Path], str]] = {}
    used_rows = 0

    for idx, row in raw_df.iterrows():
        candidates: List[Path] = []
        sid = ""
        if image_col is not None:
            for key in _guess_image_reference_keys(row.get(image_col)):
                candidates.extend(image_index.get(key, []))
        if id_col is not None:
            sid = _subject_id_from_name(str(row.get(id_col)))
            for key in _guess_image_reference_keys(row.get(id_col)):
                candidates.extend(image_index.get(key, []))
        if not candidates and sorted_images and len(raw_df) == len(sorted_images):
            candidates = [sorted_images[idx]]
            sid = sid or _asset_subject_id(sorted_images[idx])
        candidates = sorted({c for c in candidates})
        if not candidates:
            continue
        front, side = _choose_front_side_from_named_images(candidates)
        if front is None:
            continue
        if side is None and use_same_image_as_fallback:
            side = front
        if side is None:
            continue
        sid = sid or _asset_subject_id(front)
        rows_to_images[idx] = (front, side, sid)
        used_rows += 1

    records: List[MeasurementSampleRecord] = []
    for idx, (front, side, sid) in rows_to_images.items():
        targets, mask = _row_to_target_lists(std_df.iloc[idx])
        if sum(mask) == 0:
            continue
        meta = build_metadata_vector(std_df.iloc[idx].get("height"), std_df.iloc[idx].get("weight"), std_df.iloc[idx].get("age"), std_df.iloc[idx].get("gender"))
        records.append(
            MeasurementSampleRecord(
                front_source=str(front),
                side_source=str(side),
                subject_id=sid,
                source_name=source_name,
                targets=targets,
                target_mask=mask,
                metadata=meta,
                front_kind="photo",
                side_kind="photo",
            )
        )
    return records


def build_human_body_shape_ncl_records(root: str | Path) -> List[MeasurementSampleRecord]:
    root = Path(root)
    table_path = next(iter(sorted(root.rglob("measurements.csv"))), None)
    if table_path is None:
        raise FileNotFoundError(f"Could not find measurements.csv under {root}")
    raw_df = pd.read_csv(table_path)
    raw_df = raw_df.copy()
    raw_df["__source__"] = "human_body_shape_ncl"
    std_df = build_standardized_feature_frame(raw_df)
    image_files = [p for p in root.rglob("*") if _is_image_file(p)]
    if not image_files:
        raise FileNotFoundError(f"Could not find blurred NCL images under {root}")
    return _build_records_from_image_table(raw_df, std_df, "human_body_shape_ncl", image_files)


def _read_simple_yaml_mapping(path: Path) -> Dict[str, object]:
    out: Dict[str, object] = {}
    if not path.exists():
        return out
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): v for k, v in data.items()}
    except Exception:
        pass
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        out[k.strip()] = v.strip().strip("'\"")
    return out


def build_shapy_hbw_records(root: str | Path) -> List[MeasurementSampleRecord]:
    root = Path(root)
    hbw_root = _find_hbw_root(root)

    image_root = hbw_root / "images"
    smplx_root = hbw_root / "smplx"
    keypoint_root = hbw_root / "keypoints"
    genders = _read_simple_yaml_mapping(hbw_root / "genders.yaml")

    mesh_files = [p for p in smplx_root.rglob("*") if _is_mesh_file(p)]
    mesh_by_sid: Dict[str, Path] = {}
    for p in sorted(mesh_files):
        sid = _leading_subject_id(p.stem)
        if sid:
            mesh_by_sid.setdefault(sid, p)

    kp_lookup = _build_hbw_keypoint_lookup(keypoint_root) if keypoint_root.exists() else {}

    # Find leaf directories that actually contain images
    image_leaf_dirs: List[Path] = []
    for p in image_root.rglob("*"):
        if p.is_dir():
            files = [q for q in p.iterdir() if _is_image_file(q)]
            if files:
                image_leaf_dirs.append(p)

    records: List[MeasurementSampleRecord] = []
    for leaf_dir in sorted(image_leaf_dirs):
        # Examples:
        # images/test/001_noLab_22/Pictures in the Wild/
        # images/val/033_85_38/Photos_Lab/
        subject_folder = leaf_dir.parent
        sid = _leading_subject_id(subject_folder.name)
        if not sid:
            continue

        mesh_path = mesh_by_sid.get(sid)
        if mesh_path is None:
            continue

        images = [p for p in leaf_dir.iterdir() if _is_image_file(p)]
        if not images:
            continue

        front, side = _choose_front_side_with_keypoints(images, kp_lookup)
        if front is None:
            continue
        if side is None:
            side = front

        targets, mask = mesh_to_measurement_targets(mesh_path)
        if sum(mask) == 0:
            continue

        gender = genders.get(sid)
        if gender is None and sid.isdigit():
            gender = genders.get(str(int(sid)))

        meta = build_metadata_vector(
            targets[0] if mask[0] > 0.5 else np.nan,
            targets[1] if mask[1] > 0.5 else np.nan,
            np.nan,
            gender,
        )

        records.append(
            MeasurementSampleRecord(
                front_source=str(front),
                side_source=str(side),
                subject_id=sid,
                source_name="shapy_hbw",
                targets=targets,
                target_mask=mask,
                metadata=meta,
                front_kind="photo",
                side_kind="photo",
            )
        )

    return records

def _align_rows_to_subject_assets(raw_df: pd.DataFrame, asset_groups: Dict[str, List[Path]]) -> List[Tuple[int, str, List[Path]]]:
    id_col = resolve_column(raw_df, ["id", "subject id", "subject", "sample id", "scan id", "scan code", "image id", "file", "filename"])
    alignments: List[Tuple[int, str, List[Path]]] = []
    used_subjects: set[str] = set()
    for idx, row in raw_df.iterrows():
        sid = None
        if id_col is not None:
            sid = _subject_id_from_name(str(row.get(id_col)))
            if sid in asset_groups:
                alignments.append((idx, sid, asset_groups[sid]))
                used_subjects.add(sid)
                continue
        possible = []
        for value in row.to_list():
            sid2 = _subject_id_from_name(str(value))
            if sid2 in asset_groups:
                possible.append(sid2)
        if possible:
            sid = possible[0]
            alignments.append((idx, sid, asset_groups[sid]))
            used_subjects.add(sid)
    if not alignments and len(raw_df) == len(asset_groups):
        for idx, sid in enumerate(sorted(asset_groups)):
            alignments.append((idx, sid, asset_groups[sid]))
    return alignments


def _build_records_from_assets_and_measurements(
    source_name: str,
    raw_df: Optional[pd.DataFrame],
    std_df: Optional[pd.DataFrame],
    image_groups: Dict[str, List[Path]],
    mesh_groups: Dict[str, List[Path]],
) -> List[MeasurementSampleRecord]:
    records: List[MeasurementSampleRecord] = []
    asset_groups = image_groups if image_groups else mesh_groups
    if raw_df is not None and std_df is not None and len(raw_df) > 0:
        aligned = _align_rows_to_subject_assets(raw_df, asset_groups)
        for idx, sid, assets in aligned:
            targets, mask = _row_to_target_lists(std_df.iloc[idx])
            mesh_assets = mesh_groups.get(sid, [])
            if sum(mask) == 0 and mesh_assets:
                targets, mask = mesh_to_measurement_targets(mesh_assets[0])
            if sum(mask) == 0:
                continue
            if image_groups.get(sid):
                front, side = _choose_front_side_from_named_images(image_groups[sid])
                if front is None:
                    continue
                if side is None:
                    side = front
                front_kind = "photo"
                side_kind = "photo"
            elif mesh_assets:
                front = side = mesh_assets[0]
                front_kind = "mesh_front"
                side_kind = "mesh_side"
            else:
                continue
            meta = build_metadata_vector(std_df.iloc[idx].get("height"), std_df.iloc[idx].get("weight"), std_df.iloc[idx].get("age"), std_df.iloc[idx].get("gender"))
            records.append(
                MeasurementSampleRecord(
                    front_source=str(front),
                    side_source=str(side),
                    subject_id=sid,
                    source_name=source_name,
                    targets=targets,
                    target_mask=mask,
                    metadata=meta,
                    front_kind=front_kind,
                    side_kind=side_kind,
                )
            )
        if records:
            return records

    # fallback: use mesh-derived targets only
    for sid, meshes in sorted(mesh_groups.items()):
        if not meshes:
            continue
        mesh_path = meshes[0]
        targets, mask = mesh_to_measurement_targets(mesh_path)
        if sum(mask) == 0:
            continue
        if image_groups.get(sid):
            front, side = _choose_front_side_from_named_images(image_groups[sid])
            if front is None:
                continue
            if side is None:
                side = front
            front_kind = "photo"
            side_kind = "photo"
            front_source = str(front)
            side_source = str(side)
        else:
            front_source = side_source = str(mesh_path)
            front_kind = "mesh_front"
            side_kind = "mesh_side"
        meta = build_metadata_vector(targets[0] if mask[0] > 0.5 else np.nan, targets[1] if mask[1] > 0.5 else np.nan, np.nan, None)
        records.append(
            MeasurementSampleRecord(
                front_source=front_source,
                side_source=side_source,
                subject_id=sid,
                source_name=source_name,
                targets=targets,
                target_mask=mask,
                metadata=meta,
                front_kind=front_kind,
                side_kind=side_kind,
            )
        )
    return records


def build_zenodo_bodyfit_records(root: str | Path) -> List[MeasurementSampleRecord]:
    root = Path(root)
    raw_root = root / "raw" if (root / "raw").exists() else root
    raw_df = _find_measurement_table(raw_root)
    std_df = None
    if raw_df is not None:
        raw_df = raw_df.copy()
        raw_df["__source__"] = "zenodo_bodyfit"
        std_df = build_standardized_feature_frame(raw_df)

    image_files = [p for p in raw_root.rglob("*") if _is_image_file(p)]
    mesh_files = [p for p in raw_root.rglob("*") if _is_mesh_file(p)]
    image_groups = _group_assets_by_subject(image_files)
    mesh_groups = _group_assets_by_subject(mesh_files)
    records = _build_records_from_assets_and_measurements("zenodo_bodyfit", raw_df, std_df, image_groups, mesh_groups)
    if not records:
        raise RuntimeError(f"No usable Zenodo BODY-fit records found under {root}")
    return records


def build_mendeley_3d_body_scans_records(root: str | Path) -> List[MeasurementSampleRecord]:
    root = Path(root)
    raw_root = root / "raw" if (root / "raw").exists() else root
    raw_df = _find_measurement_table(raw_root)
    std_df = None
    if raw_df is not None:
        raw_df = _prepare_mendeley_3d_body_scans_table(raw_df)
        raw_df["__source__"] = "mendeley_3d_body_scans"
        std_df = build_standardized_feature_frame(raw_df)

    image_files = [p for p in raw_root.rglob("*") if _is_image_file(p)]
    mesh_files = [p for p in raw_root.rglob("*") if _is_mesh_file(p)]
    image_groups = _group_assets_by_subject(image_files)
    mesh_groups = _group_assets_by_subject(mesh_files)
    records = _build_records_from_assets_and_measurements("mendeley_3d_body_scans", raw_df, std_df, image_groups, mesh_groups)
    if not records:
        raise RuntimeError(f"No usable Mendeley 3D body scan records found under {root}")
    return records


def build_shapy_model_agency_records(
    root: str | Path,
    auto_download_images: bool = False,
    max_images_per_subject: int = 2,
    max_subjects: int | None = None,
    timeout: int = 20,
    agency_allowlist: Sequence[str] | str | None = None,
    agency_skiplist: Sequence[str] | str | None = None,
) -> List[MeasurementSampleRecord]:
    root = Path(root)
    cleaned = next(iter(sorted(root.rglob("cleaned_model_data.json"))), None)
    if cleaned is None:
        raise FileNotFoundError(f"Could not find cleaned_model_data.json under {root}")

    payload = json.loads(cleaned.read_text(encoding="utf-8"))
    payload = _filter_model_agency_payload(
        payload,
        agency_allowlist=agency_allowlist,
        agency_skiplist=agency_skiplist,
    )
    identity_map = _load_model_agency_identity_map(root)
    attr_lookup = _load_model_agency_attribute_lookup(root)

    image_files = [p for p in root.rglob("*") if _is_image_file(p)]

    if auto_download_images:
        image_files, manifest_path = _download_model_agency_images_from_metadata(
            root=root,
            payload=payload,
            identity_map=identity_map,
            max_images_per_subject=max_images_per_subject,
            max_subjects=max_subjects,
            timeout=timeout,
            agency_allowlist=agency_allowlist,
            agency_skiplist=agency_skiplist,
        )
        print(f"Model Agency image download manifest: {manifest_path}")
    else:
        image_files = [p for p in root.rglob("*") if _is_image_file(p)]

    if not image_files:
        raise RuntimeError(
            "Model Agency metadata is present but no local images were found; "
            "skipping image training for this dataset."
        )

    rows: List[Dict[str, object]] = []
    for agency, info in payload.items():
        if not isinstance(info, dict):
            continue
        names = info.get("model_name", [])
        heights = info.get("height_cm", [])
        busts = info.get("bust_cm", [])
        waists = info.get("waist_cm", [])
        hips = info.get("hips_cm", [])
        genders = info.get("gender", [])
        for i, name in enumerate(names):
            subject_id = identity_map.get((str(agency), str(name)), _slugify_text(f"{agency}_{name}"))
            attr_info = attr_lookup.get((str(agency), str(name)), {})
            height_val = heights[i] if i < len(heights) else np.nan
            if pd.isna(height_val):
                height_val = attr_info.get("guess_height", np.nan)
            rows.append(
                {
                    "subject": subject_id,
                    "agency": agency,
                    "raw_name": name,
                    "height": height_val,
                    "weight": attr_info.get("guess_weight", np.nan),
                    "age": attr_info.get("guess_age", np.nan),
                    "chest": busts[i] if i < len(busts) else np.nan,
                    "waist": waists[i] if i < len(waists) else np.nan,
                    "hip": hips[i] if i < len(hips) else np.nan,
                    "gender": genders[i] if i < len(genders) else np.nan,
                    "__source__": "shapy_model_agency",
                }
            )
    raw_df = pd.DataFrame(rows)
    if raw_df.empty:
        raise RuntimeError("No usable Model Agency rows were parsed.")
    std_df = build_standardized_feature_frame(raw_df)
    return _build_records_from_image_table(
        raw_df,
        std_df,
        "shapy_model_agency",
        image_files,
        id_aliases=("subject",),
        use_same_image_as_fallback=True,
    )

def build_image_measurement_records(
    data_root: str | Path,
    disable_hf: bool = False,
    auto_download_model_agency: bool = False,
    model_agency_max_images_per_subject: int = 2,
    model_agency_max_subjects: int | None = None,
    model_agency_download_timeout: int = 20,
    model_agency_allow_agencies: Sequence[str] | str | None = None,
    model_agency_skip_agencies: Sequence[str] | str | None = None,
) -> List[MeasurementSampleRecord]:
    data_root = Path(data_root)
    records: List[MeasurementSampleRecord] = []

    bodym_root = data_root / "bodym"
    if bodym_root.exists():
        try:
            records.extend(build_bodym_measurement_records(bodym_root))
        except Exception as e:
            print(f"BodyM measurement records skipped: {e}")

    hf_root = data_root / "hf_body_measurements"
    if (not disable_hf) and hf_root.exists():
        try:
            records.extend(build_hf_measurement_records(hf_root))
        except Exception as e:
            print(f"HF measurement records skipped: {e}")

    ncl_root = data_root / "human_body_shape_ncl"
    if ncl_root.exists():
        try:
            records.extend(build_human_body_shape_ncl_records(ncl_root))
        except Exception as e:
            print(f"NCL measurement records skipped: {e}")

    hbw_root = data_root / "shapy_hbw"
    if hbw_root.exists():
        try:
            records.extend(build_shapy_hbw_records(hbw_root))
        except Exception as e:
            print(f"HBW measurement records skipped: {e}")

    zenodo_root = data_root / "zenodo_bodyfit"
    if zenodo_root.exists():
        try:
            records.extend(build_zenodo_bodyfit_records(zenodo_root))
        except Exception as e:
            print(f"Zenodo BODY-fit measurement records skipped: {e}")

    m3d_root = data_root / "mendeley_3d_body_scans"
    if m3d_root.exists():
        try:
            records.extend(build_mendeley_3d_body_scans_records(m3d_root))
        except Exception as e:
            print(f"Mendeley 3D body scans skipped: {e}")

    model_agency_root = data_root / "shapy_model_agency"
    if model_agency_root.exists():
        try:
            records.extend(
                build_shapy_model_agency_records(
                    model_agency_root,
                    auto_download_images=auto_download_model_agency,
                    max_images_per_subject=model_agency_max_images_per_subject,
                    max_subjects=model_agency_max_subjects,
                    timeout=model_agency_download_timeout,
                    agency_allowlist=model_agency_allow_agencies,
                    agency_skiplist=model_agency_skip_agencies,
                )
            )
        except Exception as e:
            print(f"Model Agency records skipped: {e}")

    if not records:
        raise RuntimeError("No image→measurement records could be built from the available datasets.")
    return records


def filter_measurement_records_by_group_ids(
    records: Sequence[MeasurementSampleRecord],
    group_ids: set[str],
) -> List[MeasurementSampleRecord]:
    return [r for r in records if r.group_id in group_ids]


def measurement_records_audit(records: Sequence[MeasurementSampleRecord], split_name: str) -> Dict[str, object]:
    if not records:
        return {"split": split_name, "count": 0}

    arr = np.asarray([r.targets for r in records], dtype=np.float32)
    mask = np.asarray([r.target_mask for r in records], dtype=np.float32)
    per_target_counts = {
        name: int(mask[:, i].sum())
        for i, name in enumerate(MEASUREMENT_TARGET_NAMES)
    }
    return {
        "split": split_name,
        "count": int(len(records)),
        "num_groups": int(len({r.group_id for r in records})),
        "source_counts": {
            k: int(v)
            for k, v in pd.Series([r.source_name for r in records]).value_counts().sort_index().items()
        },
        "per_target_counts": per_target_counts,
        "per_target_mean": {
            name: float(arr[mask[:, i] > 0.5, i].mean()) if int(mask[:, i].sum()) > 0 else float("nan")
            for i, name in enumerate(MEASUREMENT_TARGET_NAMES)
        },
    }

def _safe_measurement_strata(records: Sequence[MeasurementSampleRecord], split_fraction: float) -> pd.Series | None:
    groups_df = pd.DataFrame(
        {
            "group_id": sorted({r.group_id for r in records}),
        }
    )
    groups_df["source_name"] = groups_df["group_id"].map({r.group_id: r.source_name for r in records})

    source_labels = groups_df["source_name"].astype(str)
    counts = source_labels.value_counts()

    if len(counts) < 2 or counts.min() < 2:
        return None

    n_total = len(source_labels)
    n_test = max(1, int(round(n_total * split_fraction)))
    n_train = n_total - n_test
    if len(counts) > n_test or len(counts) > n_train:
        return None

    return source_labels

def split_measurement_records_grouped(
    records: Sequence[MeasurementSampleRecord],
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> MeasurementSplitResult:
    if len(records) < 6:
        raise ValueError("Need at least 6 measurement records to create grouped train/val/test splits.")

    groups_df = pd.DataFrame(
        {
            "group_id": sorted({r.group_id for r in records}),
        }
    )
    groups_df["source_name"] = groups_df["group_id"].map({r.group_id: r.source_name for r in records})

    strata = _safe_measurement_strata(records, split_fraction=test_size)

    train_val_groups, test_groups = train_test_split(
        groups_df["group_id"].to_numpy(),
        test_size=test_size,
        random_state=seed,
        stratify=strata if strata is not None else None,
    )

    train_val_df = groups_df[groups_df["group_id"].isin(train_val_groups)].reset_index(drop=True)
    rel_val = val_size / max(1e-8, (1.0 - test_size))

    source_labels_tv = train_val_df["source_name"].astype(str)
    counts_tv = source_labels_tv.value_counts()
    if len(counts_tv) >= 2 and counts_tv.min() >= 2:
        n_total = len(source_labels_tv)
        n_val = max(1, int(round(n_total * rel_val)))
        n_train = n_total - n_val
        if len(counts_tv) <= n_val and len(counts_tv) <= n_train:
            strata_tv = source_labels_tv
        else:
            strata_tv = None
    else:
        strata_tv = None

    train_groups, val_groups = train_test_split(
        train_val_df["group_id"].to_numpy(),
        test_size=rel_val,
        random_state=seed,
        stratify=strata_tv if strata_tv is not None else None,
    )

    train_set = set(train_groups.tolist())
    val_set = set(val_groups.tolist())
    test_set = set(test_groups.tolist())

    train_records = [r for r in records if r.group_id in train_set]
    val_records = [r for r in records if r.group_id in val_set]
    test_records = [r for r in records if r.group_id in test_set]

    audit = {
        "train": measurement_records_audit(train_records, "train"),
        "val": measurement_records_audit(val_records, "val"),
        "test": measurement_records_audit(test_records, "test"),
    }
    return MeasurementSplitResult(
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
        audit=audit,
    )

def make_measurement_dataloaders(
    train_records: Sequence[MeasurementSampleRecord],
    val_records: Sequence[MeasurementSampleRecord],
    test_records: Sequence[MeasurementSampleRecord],
    normalizer: MeasurementTargetNormalizer,
    batch_size: int = 8,
    num_workers: int = 0,
    augment_train: bool = True,
) -> Dict[str, object]:
    train_ds = TwoViewMeasurementDataset(train_records, normalizer=normalizer, augment=augment_train)
    val_ds = TwoViewMeasurementDataset(val_records, normalizer=normalizer, augment=False)
    test_ds = TwoViewMeasurementDataset(test_records, normalizer=normalizer, augment=False)
    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    }
    return {
        "train_ds": train_ds,
        "val_ds": val_ds,
        "test_ds": test_ds,
        "loaders": loaders,
    }