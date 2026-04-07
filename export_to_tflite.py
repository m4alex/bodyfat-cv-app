from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import torch

from models.architecture import BFMeasurementMLP, BFRegressionModel, MeasurementRegressionModel


def export_torchscript(model, example_inputs: tuple, export_dir: Path, filename: str) -> Path:
    traced = torch.jit.trace(model, example_inputs)
    path = export_dir / filename
    traced.save(str(path))
    return path


def export_onnx(model, example_inputs: tuple, export_dir: Path, filename: str, input_names: list[str], output_name: str) -> Path:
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
        opset_version=17,
    )
    return path


def try_export_tflite(onnx_path: Path, export_dir: Path, output_name: str) -> dict:
    info = {
        "tflite_attempted": False,
        "tflite_succeeded": False,
        "message": "TensorFlow / onnx2tf not installed; exported TorchScript + ONNX only.",
    }
    onnx2tf_cmd = shutil.which("onnx2tf")
    if onnx2tf_cmd is None:
        return info
    try:
        import tensorflow as tf  # noqa: F401
    except Exception:
        return info

    saved_model_dir = export_dir / f"saved_model_from_{onnx_path.stem}"
    tflite_path = export_dir / output_name
    info["tflite_attempted"] = True

    subprocess.run([onnx2tf_cmd, "-i", str(onnx_path), "-o", str(saved_model_dir)], check=True)
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_model = converter.convert()
    tflite_path.write_bytes(tflite_model)

    info.update({
        "tflite_succeeded": True,
        "message": "TFLite float16 export succeeded.",
        "tflite_path": str(tflite_path),
    })
    return info


def build_export_spec(model_kind: str):
    if model_kind == "direct_bf":
        model = BFRegressionModel()
        example_inputs = (
            torch.randn(1, 2, 224, 224),
            torch.randn(1, 2, 224, 224),
            torch.zeros(1, 5),
        )
        return model, example_inputs, ["front", "side", "meta"], "body_fat_percent"
    if model_kind == "stage1_measurement":
        model = MeasurementRegressionModel(in_channels=2, num_targets=8, meta_features=5)
        example_inputs = (
            torch.randn(1, 2, 224, 224),
            torch.randn(1, 2, 224, 224),
            torch.zeros(1, 5),
        )
        return model, example_inputs, ["front", "side", "meta"], "predicted_measurements"
    if model_kind == "stage2_tabular":
        model = BFMeasurementMLP(in_features=13)
        example_inputs = (torch.randn(1, 13),)
        return model, example_inputs, ["features"], "body_fat_percent"
    raise ValueError(f"Unsupported model_kind: {model_kind}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained model to TorchScript/ONNX/TFLite when available.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--export_dir", type=str, default="./artifacts")
    parser.add_argument("--model_kind", type=str, default="direct_bf", choices=["direct_bf", "stage1_measurement", "stage2_tabular"])
    parser.add_argument("--num_targets", type=int, default=8, help="Used only for stage1_measurement if different from default.")
    parser.add_argument("--num_features", type=int, default=13, help="Used only for stage2_tabular if different from default.")
    args = parser.parse_args()

    export_dir = Path(args.export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    model, example_inputs, input_names, output_name = build_export_spec(args.model_kind)
    if args.model_kind == "stage1_measurement" and args.num_targets != 8:
        model = MeasurementRegressionModel(in_channels=2, num_targets=args.num_targets)
        example_inputs = (torch.randn(1, 2, 224, 224), torch.randn(1, 2, 224, 224))
    if args.model_kind == "stage2_tabular" and args.num_features != 13:
        model = BFMeasurementMLP(in_features=args.num_features)
        example_inputs = (torch.randn(1, args.num_features),)
    model = model.to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    ts_path = export_torchscript(model, example_inputs, export_dir, f"{args.model_kind}.torchscript.pt")
    onnx_path = export_onnx(model, example_inputs, export_dir, f"{args.model_kind}.onnx", input_names, output_name)
    tflite_info = try_export_tflite(onnx_path, export_dir, f"{args.model_kind}_float16.tflite")

    summary = {
        "model_kind": args.model_kind,
        "torchscript": str(ts_path),
        "onnx": str(onnx_path),
        **tflite_info,
    }
    (export_dir / f"{args.model_kind}_export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()