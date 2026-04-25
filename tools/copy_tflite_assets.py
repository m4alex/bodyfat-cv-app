from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _first_existing(candidates: list[Path], label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    joined = "\n  ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Missing required {label}. Checked:\n  {joined}")


def copy_required(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Missing required file: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"[copy] {src} -> {dst}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy exported TFLite model assets into the Flutter app.")
    parser.add_argument("--outputs_dir", type=str, default="./outputs_two_stage_latest")
    parser.add_argument("--flutter_app", type=str, default="./mobile_app", help="Path to the Flutter app root containing pubspec.yaml.")
    parser.add_argument("--stage1_tflite", type=str, default=None)
    parser.add_argument("--stage2_tflite", type=str, default=None)
    args = parser.parse_args()

    outputs_dir = Path(args.outputs_dir)
    flutter_app = Path(args.flutter_app)
    if not (flutter_app / "pubspec.yaml").exists():
        raise FileNotFoundError(
            f"{flutter_app} does not look like the Flutter app root because pubspec.yaml was not found. "
            "Use --flutter_app ./mobile_app after removing the old my_app folder layer."
        )

    asset_dir = flutter_app / "assets" / "ml"
    asset_dir.mkdir(parents=True, exist_ok=True)

    stage1_tflite = Path(args.stage1_tflite) if args.stage1_tflite else _first_existing(
        [
            outputs_dir / "export_stage1" / "stage1_measurement_float16.tflite",
            outputs_dir / "export_stage1" / "stage1_measurement_model_float16.tflite",
            outputs_dir / "export_stage1" / "stage1_measurement_model.tflite",
        ],
        "Stage-1 TFLite model",
    )
    stage2_tflite = Path(args.stage2_tflite) if args.stage2_tflite else _first_existing(
        [
            outputs_dir / "export_stage2" / "stage2_tabular_float16.tflite",
            outputs_dir / "export_stage2" / "stage2_bf_model_float16.tflite",
            outputs_dir / "export_stage2" / "stage2_bf_model.tflite",
        ],
        "Stage-2 TFLite model",
    )

    copy_required(stage1_tflite, asset_dir / "stage1_measurement_model.tflite")
    copy_required(stage2_tflite, asset_dir / "stage2_bf_model.tflite")
    copy_required(outputs_dir / "artifacts" / "stage1_measurement_normalizer.json", asset_dir / "stage1_measurement_normalizer.json")
    copy_required(outputs_dir / "artifacts" / "stage2_tabular_preprocessor.json", asset_dir / "stage2_tabular_preprocessor.json")

    manifest = {
        "format": "two_stage_bodyfat_tflite_v1",
        "stage1_model": "stage1_measurement_model.tflite",
        "stage2_model": "stage2_bf_model.tflite",
        "stage1_normalizer": "stage1_measurement_normalizer.json",
        "stage2_preprocessor": "stage2_tabular_preprocessor.json",
        "source_outputs_dir": str(outputs_dir),
    }
    (asset_dir / "tflite_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Copied TFLite assets to {asset_dir}")


if __name__ == "__main__":
    main()