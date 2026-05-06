from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from data.datasets import build_metadata_vector
from data.measurement_datasets import MeasurementTargetNormalizer
from data.preprocess import preprocess_single_image
from data.stage2_tabular import (
    TabularPreprocessor,
    apply_hard_truth_height_weight,
    build_stage2_feature_dict,
    sanitize_stage2_measurements,
)
from models.architecture import BFMeasurementMLP, MeasurementRegressionModel

def _sex_to_code(sex: str | None) -> float:
    s = str(sex).strip().lower()
    if s in {"male", "m", "man", "1"}:
        return 1.0
    if s in {"female", "f", "woman", "0", "2"}:
        return 0.0
    return -1.0

def _is_present_number(value: float | None) -> bool:
    return value is not None and np.isfinite(value) and float(value) > 0

def _load_tflite_interpreter(model_path: str | Path):
    try:
        import tensorflow as tf  # type: ignore

        return tf.lite.Interpreter(model_path=str(model_path))
    except Exception:
        try:
            from tflite_runtime.interpreter import Interpreter  # type: ignore

            return Interpreter(model_path=str(model_path))
        except Exception as exc:
            raise RuntimeError(
                "No TensorFlow Lite interpreter is available. Install one of these in the current env:\n"
                "  pip install tensorflow\n"
                "or\n"
                "  pip install tflite-runtime\n"
            ) from exc


def _load_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict):
        for key in ["state_dict", "model_state_dict", "model"]:
            value = payload.get(key)
            if isinstance(value, dict) and value and all(hasattr(v, "shape") for v in value.values()):
                return value
        if payload and all(hasattr(v, "shape") for v in payload.values()):
            return payload
    raise ValueError(f"Checkpoint does not look like a supported PyTorch state_dict: {path}")

def _as_float32(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)

def _shape_image_for_tflite(chw: np.ndarray, shape: Iterable[int]) -> np.ndarray:
    clean_shape = [1 if int(d) <= 0 else int(d) for d in shape]
    if len(clean_shape) == 4 and clean_shape[1] == 2:
        return chw[None, ...].astype(np.float32)
    if len(clean_shape) == 4 and clean_shape[-1] == 2:
        return np.transpose(chw, (1, 2, 0))[None, ...].astype(np.float32)
    if len(clean_shape) == 3 and clean_shape[0] == 2:
        return chw.astype(np.float32)
    return chw[None, ...].astype(np.float32)

def _shape_vector_for_tflite(vec: np.ndarray, shape: Iterable[int]) -> np.ndarray:
    clean_shape = [1 if int(d) <= 0 else int(d) for d in shape]
    if len(clean_shape) == 1:
        return vec.astype(np.float32)
    return vec.reshape(clean_shape).astype(np.float32)

def _flatten_output(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float32).reshape(-1)

def _run_stage1_tflite(interpreter, front: np.ndarray, side: np.ndarray, meta: np.ndarray) -> np.ndarray:
    interpreter.allocate_tensors()
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()

    image_order = 0
    for detail in inputs:
        shape = [int(x) for x in detail["shape"]]
        dtype = detail["dtype"]
        if len(shape) >= 3:
            arr = _shape_image_for_tflite(front if image_order == 0 else side, shape)
            image_order += 1
        else:
            arr = _shape_vector_for_tflite(meta, shape)
        interpreter.set_tensor(detail["index"], arr.astype(dtype, copy=False))

    interpreter.invoke()
    out = interpreter.get_tensor(outputs[0]["index"])
    return _flatten_output(out)

def _run_stage2_tflite(interpreter, x: np.ndarray) -> float:
    interpreter.allocate_tensors()
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    detail = inputs[0]
    arr = _shape_vector_for_tflite(x, detail["shape"])
    interpreter.set_tensor(detail["index"], arr.astype(detail["dtype"], copy=False))
    interpreter.invoke()
    out = _flatten_output(interpreter.get_tensor(outputs[0]["index"]))
    if out.size == 0:
        raise RuntimeError("Stage-2 TFLite output was empty.")
    return float(out[0])

def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return float("nan")
    n = min(a.size, b.size)
    return float(np.max(np.abs(a[:n] - b[:n])))


def compare_one(args: argparse.Namespace) -> dict[str, Any]:
    outputs_dir = Path(args.outputs_dir)
    stage1_checkpoint = Path(args.measurement_checkpoint or outputs_dir / "checkpoints" / "stage1_measurement_model.pt")
    stage2_checkpoint = Path(args.stage2_checkpoint or outputs_dir / "checkpoints" / "stage2_bf_model.pt")
    stage1_normalizer_path = Path(args.measurement_normalizer or outputs_dir / "artifacts" / "stage1_measurement_normalizer.json")
    stage2_preprocessor_path = Path(args.stage2_preprocessor or outputs_dir / "artifacts" / "stage2_tabular_preprocessor.json")
    stage1_tflite_path = Path(args.stage1_tflite or outputs_dir / "export_stage1" / "stage1_measurement.tflite")
    stage2_tflite_path = Path(args.stage2_tflite or outputs_dir / "export_stage2" / "stage2_tabular.tflite")

    for path in [stage1_checkpoint, stage2_checkpoint, stage1_normalizer_path, stage2_preprocessor_path, stage1_tflite_path, stage2_tflite_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    normalizer = MeasurementTargetNormalizer.from_json(stage1_normalizer_path)
    preprocessor = TabularPreprocessor.from_json(stage2_preprocessor_path)

    front = _as_float32(preprocess_single_image(args.front))
    side_path = args.side or args.front
    side = _as_float32(preprocess_single_image(side_path))
    meta = np.asarray(build_metadata_vector(args.height_cm, args.weight_kg, args.age_years, args.sex), dtype=np.float32)

    stage1_model = MeasurementRegressionModel(
        in_channels=2,
        num_targets=len(normalizer.target_names),
        meta_features=len(meta),
    )
    stage1_model.load_state_dict(_load_state_dict(stage1_checkpoint))
    stage1_model.eval()

    stage2_model = BFMeasurementMLP(in_features=len(preprocessor.feature_names))
    stage2_model.load_state_dict(_load_state_dict(stage2_checkpoint))
    stage2_model.eval()

    with torch.no_grad():
        pt_stage1_norm = stage1_model(
            torch.from_numpy(front).unsqueeze(0),
            torch.from_numpy(side).unsqueeze(0),
            torch.from_numpy(meta).unsqueeze(0),
        ).detach().cpu().numpy().reshape(-1).astype(np.float32)

    tflite_stage1_norm = _run_stage1_tflite(
        _load_tflite_interpreter(stage1_tflite_path),
        front,
        side,
        meta,
    ).astype(np.float32)

    pt_measurements_raw = normalizer.inverse_transform(pt_stage1_norm[: len(normalizer.target_names)])
    tf_measurements_raw = normalizer.inverse_transform(tflite_stage1_norm[: len(normalizer.target_names)])
    pt_measurement_dict = {name: float(pt_measurements_raw[i]) for i, name in enumerate(normalizer.target_names)}
    tf_measurement_dict = {name: float(tf_measurements_raw[i]) for i, name in enumerate(normalizer.target_names)}

    hard_height = args.height_cm if _is_present_number(args.height_cm) else None
    hard_weight = args.weight_kg if _is_present_number(args.weight_kg) else None
    pt_clean = sanitize_stage2_measurements(
        apply_hard_truth_height_weight(pt_measurement_dict, hard_height_cm=hard_height, hard_weight_kg=hard_weight),
        fallback_height_cm=hard_height,
        fallback_weight_kg=hard_weight,
    )
    tf_clean = sanitize_stage2_measurements(
        apply_hard_truth_height_weight(tf_measurement_dict, hard_height_cm=hard_height, hard_weight_kg=hard_weight),
        fallback_height_cm=hard_height,
        fallback_weight_kg=hard_weight,
    )

    sex_code = _sex_to_code(args.sex)
    age = args.age_years if _is_present_number(args.age_years) else np.nan
    pt_features = build_stage2_feature_dict(pt_clean, age_years=age, sex_code=sex_code)
    tf_features = build_stage2_feature_dict(tf_clean, age_years=age, sex_code=sex_code)
    pt_x = preprocessor.transform_single(pt_features).astype(np.float32)
    tf_x = preprocessor.transform_single(tf_features).astype(np.float32)

    with torch.no_grad():
        pt_final = float(stage2_model(torch.from_numpy(pt_x).unsqueeze(0)).item())
        pt_stage2_on_tflite_features = float(stage2_model(torch.from_numpy(tf_x).unsqueeze(0)).item())

    tf_final = _run_stage2_tflite(_load_tflite_interpreter(stage2_tflite_path), tf_x)
    tf_stage2_on_pt_features = _run_stage2_tflite(_load_tflite_interpreter(stage2_tflite_path), pt_x)

    measurement_rows = []
    all_measurement_keys = sorted(set(pt_clean) | set(tf_clean))
    for key in all_measurement_keys:
        pt_v = pt_clean.get(key, np.nan)
        tf_v = tf_clean.get(key, np.nan)
        measurement_rows.append(
            {
                "name": key,
                "pytorch": None if not np.isfinite(pt_v) else float(pt_v),
                "tflite": None if not np.isfinite(tf_v) else float(tf_v),
                "abs_diff": None if not (np.isfinite(pt_v) and np.isfinite(tf_v)) else float(abs(pt_v - tf_v)),
            }
        )

    return {
        "inputs": {
            "front": str(args.front),
            "side": str(side_path),
            "height_cm": args.height_cm,
            "weight_kg": args.weight_kg,
            "age_years": args.age_years,
            "sex": args.sex,
        },
        "artifacts": {
            "outputs_dir": str(outputs_dir),
            "stage1_checkpoint": str(stage1_checkpoint),
            "stage2_checkpoint": str(stage2_checkpoint),
            "stage1_tflite": str(stage1_tflite_path),
            "stage2_tflite": str(stage2_tflite_path),
            "stage1_normalizer": str(stage1_normalizer_path),
            "stage2_preprocessor": str(stage2_preprocessor_path),
        },
        "summary": {
            "stage1_normalized_max_abs_diff": _max_abs(pt_stage1_norm, tflite_stage1_norm),
            "stage2_input_vector_max_abs_diff": _max_abs(pt_x, tf_x),
            "pytorch_final_bf_percent": pt_final,
            "tflite_final_bf_percent": tf_final,
            "final_abs_diff_bf_points": abs(pt_final - tf_final),
            "pytorch_stage2_on_tflite_features_bf_percent": pt_stage2_on_tflite_features,
            "tflite_stage2_on_pytorch_features_bf_percent": tf_stage2_on_pt_features,
            "stage2_conversion_only_abs_diff_bf_points": abs(pt_final - tf_stage2_on_pt_features),
            "stage1_conversion_plus_stage2_input_abs_diff_bf_points": abs(pt_final - pt_stage2_on_tflite_features),
        },
        "stage1_normalized": {
            "pytorch": pt_stage1_norm.tolist(),
            "tflite": tflite_stage1_norm[: len(pt_stage1_norm)].tolist(),
        },
        "measurements": measurement_rows,
        "stage2_features": {
            "pytorch": {k: (None if not np.isfinite(v) else float(v)) for k, v in pt_features.items()},
            "tflite": {k: (None if not np.isfinite(v) else float(v)) for k, v in tf_features.items()},
        },
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Compare PyTorch checkpoints against exported TFLite models on the same two-stage input.")
    parser.add_argument("--outputs_dir", type=str, default="./outputs_two_stage_latest")
    parser.add_argument("--measurement_checkpoint", type=str, default=None)
    parser.add_argument("--measurement_normalizer", type=str, default=None)
    parser.add_argument("--stage2_checkpoint", type=str, default=None)
    parser.add_argument("--stage2_preprocessor", type=str, default=None)
    parser.add_argument("--stage1_tflite", type=str, default=None)
    parser.add_argument("--stage2_tflite", type=str, default=None)
    parser.add_argument("--front", type=str, required=True)
    parser.add_argument("--side", type=str, default=None)
    parser.add_argument("--height_cm", type=float, default=float("nan"))
    parser.add_argument("--weight_kg", type=float, default=float("nan"))
    parser.add_argument("--age_years", type=float, default=float("nan"))
    parser.add_argument("--sex", type=str, default="unknown")
    parser.add_argument("--out_dir", type=str, default="./outputs_two_stage_latest/artifacts/tflite_comparison")
    args = parser.parse_args()

    result = compare_one(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "pytorch_vs_tflite_comparison.json"
    csv_path = out_dir / "pytorch_vs_tflite_measurements.csv"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "pytorch", "tflite", "abs_diff"])
        writer.writeheader()
        writer.writerows(result["measurements"])

    print(json.dumps(result["summary"], indent=2))
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()