from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import torch

from models.architecture import BFRegressionModel


def export_torchscript(model, example_front, example_side, example_meta, export_dir: Path) -> Path:
    traced = torch.jit.trace(model, (example_front, example_side, example_meta))
    path = export_dir / "bf_model.torchscript.pt"
    traced.save(str(path))
    return path


def export_onnx(model, example_front, example_side, example_meta, export_dir: Path) -> Path:
    path = export_dir / "bf_model.onnx"
    torch.onnx.export(
        model,
        (example_front, example_side, example_meta),
        str(path),
        input_names=["front", "side", "meta"],
        output_names=["body_fat_percent"],
        dynamic_axes={
            "front": {0: "batch"},
            "side": {0: "batch"},
            "meta": {0: "batch"},
            "body_fat_percent": {0: "batch"},
        },
        opset_version=17,
    )
    return path


def try_export_tflite(onnx_path: Path, export_dir: Path) -> dict:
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

    saved_model_dir = export_dir / "saved_model_from_onnx"
    tflite_path = export_dir / "bf_model_float16.tflite"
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the trained body-fat model.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--export_dir", type=str, default="./artifacts")
    args = parser.parse_args()

    export_dir = Path(args.export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    model = BFRegressionModel().to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    example_front = torch.randn(1, 2, 224, 224, device=device)
    example_side = torch.randn(1, 2, 224, 224, device=device)
    example_meta = torch.zeros(1, 4, device=device)

    ts_path = export_torchscript(model, example_front, example_side, example_meta, export_dir)
    onnx_path = export_onnx(model, example_front, example_side, example_meta, export_dir)
    tflite_info = try_export_tflite(onnx_path, export_dir)

    summary = {
        "torchscript": str(ts_path),
        "onnx": str(onnx_path),
        **tflite_info,
    }
    with open(export_dir / "export_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
