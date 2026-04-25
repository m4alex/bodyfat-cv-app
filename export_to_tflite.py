from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import torch

from models.architecture import BFMeasurementMLP, BFRegressionModel, MeasurementRegressionModel


def _unwrap_state_dict(payload: Any) -> dict[str, torch.Tensor]:
    """Accept plain state_dicts and common checkpoint wrapper formats."""
    if isinstance(payload, dict):
        for key in ["state_dict", "model_state_dict", "model"]:
            value = payload.get(key)
            if isinstance(value, dict) and value and all(hasattr(v, "shape") for v in value.values()):
                return value
        if payload and all(hasattr(v, "shape") for v in payload.values()):
            return payload
    raise ValueError("Checkpoint does not look like a PyTorch state_dict or supported checkpoint wrapper.")


def _infer_stage1_num_targets(state: dict[str, torch.Tensor], default: int = 8) -> int:
    weight = state.get("head.5.weight")
    if weight is not None and len(weight.shape) == 2:
        return int(weight.shape[0])
    return default


def _infer_stage1_meta_features(state: dict[str, torch.Tensor], default: int = 5) -> int:
    weight = state.get("meta_encoder.0.weight")
    if weight is not None and len(weight.shape) == 2:
        return int(weight.shape[1])
    return default


def _infer_stage2_num_features(state: dict[str, torch.Tensor], default: int = 13) -> int:
    weight = state.get("backbone.0.weight")
    if weight is not None and len(weight.shape) == 2:
        return int(weight.shape[1])
    return default


def export_torchscript(model: torch.nn.Module, example_inputs: tuple[torch.Tensor, ...], export_dir: Path, filename: str) -> Path:
    with torch.no_grad():
        traced = torch.jit.trace(model, example_inputs, strict=False)
    path = export_dir / filename
    traced.save(str(path))
    return path


def export_onnx(
    model: torch.nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    export_dir: Path,
    filename: str,
    input_names: list[str],
    output_name: str,
) -> Path:
    path = export_dir / filename
    dynamic_axes = {name: {0: "batch"} for name in input_names}
    dynamic_axes[output_name] = {0: "batch"}
    torch.onnx.export(
        model,
        example_inputs,
        str(path),
        input_names=input_names,
        output_names=[output_name],
        dynamic_axes=dynamic_axes,
        opset_version=18,
        do_constant_folding=True,
    )
    return path


def try_export_tflite(onnx_path: Path, export_dir: Path, output_name: str) -> dict[str, object]:
    info: dict[str, object] = {
        "tflite_attempted": False,
        "tflite_succeeded": False,
        "tflite": None,
        "message": "TensorFlow or onnx2tf is not installed; exported TorchScript and ONNX only.",
    }

    onnx2tf_cmd = shutil.which("onnx2tf")
    if onnx2tf_cmd is None:
        return info

    try:
        import tensorflow as tf
    except Exception as exc:
        info["message"] = f"TensorFlow import failed; exported TorchScript and ONNX only: {exc}"
        return info

    saved_model_dir = export_dir / f"saved_model_from_{onnx_path.stem}"
    tflite_path = export_dir / output_name
    info["tflite_attempted"] = True

    if saved_model_dir.exists():
        shutil.rmtree(saved_model_dir)

    try:
        subprocess.run(
            [onnx2tf_cmd, "-i", str(onnx_path), "-o", str(saved_model_dir)],
            check=True,
        )
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_model = converter.convert()
        tflite_path.write_bytes(tflite_model)
        info.update(
            {
                "tflite_succeeded": True,
                "tflite": str(tflite_path),
                "message": "TFLite export succeeded.",
            }
        )
    except Exception as exc:
        info["message"] = f"TFLite export failed after ONNX export: {exc}"
    return info


def build_export_spec(model_kind: str, state: dict[str, torch.Tensor], args: argparse.Namespace):
    if model_kind == "direct_bf":
        model = BFRegressionModel(in_channels=2, meta_features=args.meta_features)
        example_inputs = (
            torch.randn(1, 2, 224, 224),
            torch.randn(1, 2, 224, 224),
            torch.randn(1, args.meta_features),
        )
        return model, example_inputs, ["front", "side", "meta"], "body_fat_percent"

    if model_kind == "stage1_measurement":
        num_targets = args.num_targets if args.num_targets is not None else _infer_stage1_num_targets(state)
        meta_features = args.meta_features if args.meta_features is not None else _infer_stage1_meta_features(state)
        model = MeasurementRegressionModel(in_channels=2, num_targets=num_targets, meta_features=meta_features)
        example_inputs = (
            torch.randn(1, 2, 224, 224),
            torch.randn(1, 2, 224, 224),
            torch.randn(1, meta_features),
        )
        return model, example_inputs, ["front", "side", "meta"], "normalized_measurements"

    if model_kind == "stage2_tabular":
        num_features = args.num_features if args.num_features is not None else _infer_stage2_num_features(state)
        model = BFMeasurementMLP(in_features=num_features)
        example_inputs = (torch.randn(1, num_features),)
        return model, example_inputs, ["features"], "body_fat_percent"

    raise ValueError(f"Unsupported model_kind: {model_kind}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained model to TorchScript, ONNX, and TFLite when available.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--export_dir", type=str, default="./artifacts")
    parser.add_argument("--model_kind", type=str, default="direct_bf", choices=["direct_bf", "stage1_measurement", "stage2_tabular"])
    parser.add_argument("--num_targets", type=int, default=None, help="Override inferred Stage-1 target count.")
    parser.add_argument("--num_features", type=int, default=None, help="Override inferred Stage-2 feature count.")
    parser.add_argument("--meta_features", type=int, default=None, help="Override inferred metadata vector size. Defaults to checkpoint value or 5.")
    args = parser.parse_args()

    export_dir = Path(args.export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    raw = torch.load(args.checkpoint, map_location=device)
    state = _unwrap_state_dict(raw)

    # Direct BF is the only mode where meta_features cannot be inferred reliably from a failed old default.
    if args.model_kind == "direct_bf" and args.meta_features is None:
        args.meta_features = 5

    model, example_inputs, input_names, output_name = build_export_spec(args.model_kind, state, args)
    model = model.to(device)
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        _ = model(*example_inputs)

    ts_path = export_torchscript(model, example_inputs, export_dir, f"{args.model_kind}.torchscript.pt")
    onnx_path = export_onnx(model, example_inputs, export_dir, f"{args.model_kind}.onnx", input_names, output_name)
    tflite_info = try_export_tflite(onnx_path, export_dir, f"{args.model_kind}_float16.tflite")

    summary = {
        "model_kind": args.model_kind,
        "checkpoint": str(args.checkpoint),
        "torchscript": str(ts_path),
        "onnx": str(onnx_path),
        "input_names": input_names,
        "output_name": output_name,
        "inferred_or_used_num_targets": _infer_stage1_num_targets(state) if args.model_kind == "stage1_measurement" else None,
        "inferred_or_used_num_features": _infer_stage2_num_features(state) if args.model_kind == "stage2_tabular" else None,
        "inferred_or_used_meta_features": _infer_stage1_meta_features(state) if args.model_kind == "stage1_measurement" else args.meta_features,
        **tflite_info,
    }
    (export_dir / f"{args.model_kind}_export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()