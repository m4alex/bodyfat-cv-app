from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _first_existing(candidates: list[Path], label: str) -> Path:
    """
    Function to find a file when its exact name might vary
    It checks a list possible paths a returns the first one that actually exists
    """
    for path in candidates:
        if path.exists():
            return path

    #If none of the canidates exist, crash and print a error
    joined = "\n  ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Missing required {label}. Checked:\n  {joined}")


def copy_required(src: Path, dst: Path) -> None:
    """
    Safely copies a file from source to destination 
    Automatically creates and missing destination folders
    """
    if not src.exists():
        raise FileNotFoundError(f"Missing required file: {src}")

    #Ensure the target directory exists
    dst.parent.mkdir(parents=True, exist_ok=True)

    #copy2 copies the files and attempts to preserve its original metadat
    shutil.copy2(src, dst)
    print(f"[copy] {src} -> {dst}")


def main() -> None:
    """
    Parses command line agrs, validates directories and 
    moves the necessary model artifacts into the modbile app project
    """
    #1. Setup command line args so the user can override default paths
    parser = argparse.ArgumentParser(description="Copy exported TFLite model assets into the Flutter app.")
    parser.add_argument("--outputs_dir", type=str, default="./outputs_two_stage_latest")
    parser.add_argument("--flutter_app", type=str, default="./mobile_app", help="Path to the Flutter app root containing pubspec.yaml.")
    parser.add_argument("--stage1_tflite", type=str, default=None)
    parser.add_argument("--stage2_tflite", type=str, default=None)
    args = parser.parse_args()

    outputs_dir = Path(args.outputs_dir)
    flutter_app = Path(args.flutter_app)

    #2. Validation Ensure the target directory is actually a Flutter porject
    if not (flutter_app / "pubspec.yaml").exists():
        raise FileNotFoundError(
            f"{flutter_app} does not look like the Flutter app root because pubspec.yaml was not found. "
            "Use --flutter_app ./mobile_app after removing the old my_app folder layer."
        )

    #Define exact destination folder inside the Flutter project
    asset_dir = flutter_app / "assets" / "ml"
    asset_dir.mkdir(parents=True, exist_ok=True)

    #3. Locate stage 1 model 
    #Uses user input if provided, otherwise searches for know export names, prioritizing quantized versions 
    stage1_tflite = Path(args.stage1_tflite) if args.stage1_tflite else _first_existing(
        [
            outputs_dir / "export_stage1" / "stage1_measurement_float16.tflite",
            outputs_dir / "export_stage1" / "stage1_measurement_model_float16.tflite",
            outputs_dir / "export_stage1" / "stage1_measurement_model.tflite",
        ],
        "Stage-1 TFLite model",
    )

    #4. Locates stage 2 model 
    stage2_tflite = Path(args.stage2_tflite) if args.stage2_tflite else _first_existing(
        [
            outputs_dir / "export_stage2" / "stage2_tabular_float16.tflite",
            outputs_dir / "export_stage2" / "stage2_bf_model_float16.tflite",
            outputs_dir / "export_stage2" / "stage2_bf_model.tflite",
        ],
        "Stage-2 TFLite model",
    )

    #5. Execute copies: Move models and their associated data scaling dictionaries
    #We rename them to standardized names in the app so the dart code doesnt have to guess the filenames
    copy_required(stage1_tflite, asset_dir / "stage1_measurement_model.tflite")
    copy_required(stage2_tflite, asset_dir / "stage2_bf_model.tflite")
    copy_required(outputs_dir / "artifacts" / "stage1_measurement_normalizer.json", asset_dir / "stage1_measurement_normalizer.json")
    copy_required(outputs_dir / "artifacts" / "stage2_tabular_preprocessor.json", asset_dir / "stage2_tabular_preprocessor.json")

    #6. Create a manifest file
    #This JSON file is read by the flutter app at runtime so it knows exactly which files to load
    manifest = {
        "format": "two_stage_bodyfat_tflite_v1",
        "stage1_model": "stage1_measurement_model.tflite",
        "stage2_model": "stage2_bf_model.tflite",
        "stage1_normalizer": "stage1_measurement_normalizer.json",
        "stage2_preprocessor": "stage2_tabular_preprocessor.json",
        "source_outputs_dir": str(outputs_dir),
    }

    #Write the manifest to the assets folder
    (asset_dir / "tflite_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Copied TFLite assets to {asset_dir}")


if __name__ == "__main__":
    main()
