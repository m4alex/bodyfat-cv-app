from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data.datasets import build_metadata_vector
from data.preprocess import preprocess_single_image
from frontend_inference_service import TwoStageArtifacts, TwoStageInferenceService
from models.architecture import BFRegressionModel


def run_direct(args, device) -> None:
    model = BFRegressionModel().to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    side_path = args.side if args.side is not None else args.front
    front = torch.from_numpy(preprocess_single_image(args.front)).unsqueeze(0).to(device)
    side = torch.from_numpy(preprocess_single_image(side_path)).unsqueeze(0).to(device)
    meta_vec = build_metadata_vector(args.height_cm, args.weight_kg, args.age_years, args.sex)
    meta = torch.tensor([meta_vec], dtype=torch.float32, device=device)

    with torch.no_grad():
        pred = model(front, side, meta).item()

    print(f"Predicted body fat % (direct model): {pred:.2f}")


def _resolve_two_stage_artifacts(args) -> TwoStageArtifacts:
    explicit_paths = [
        args.measurement_checkpoint,
        args.measurement_normalizer,
        args.stage2_checkpoint,
        args.stage2_preprocessor,
    ]
    if all(explicit_paths):
        return TwoStageArtifacts(
            measurement_checkpoint=args.measurement_checkpoint,
            measurement_normalizer=args.measurement_normalizer,
            stage2_checkpoint=args.stage2_checkpoint,
            stage2_preprocessor=args.stage2_preprocessor,
        )
    if any(explicit_paths):
        raise ValueError(
            "Either pass all four two-stage artifact paths, or pass none of them and use --outputs_dir."
        )
    return TwoStageArtifacts.from_outputs_dir(args.outputs_dir)


def run_two_stage(args, device) -> None:
    del device  # service resolves its own device unless explicitly provided
    artifacts = _resolve_two_stage_artifacts(args)
    service = TwoStageInferenceService(artifacts=artifacts, device=args.device)

    result = service.predict(
        front_path=args.front,
        side_path=args.side,
        height_cm=args.height_cm if args.height_cm == args.height_cm else None,
        weight_kg=args.weight_kg if args.weight_kg == args.weight_kg else None,
        age_years=args.age_years if args.age_years == args.age_years else None,
        sex=args.sex,
        run_quality_checks=True,
    )

    print("Predicted measurements:")
    for name, value in result["predicted_measurements"].items():
        if value is None:
            print(f"  {name}: None")
        else:
            print(f"  {name}: {float(value):.2f}")

    print("Stage2 feature vector:")
    for name, value in result["stage2_features"].items():
        if value is None:
            print(f"  {name}: None")
        else:
            print(f"  {name}: {float(value):.4f}")

    if result["warnings"]:
        print("Warnings:")
        for warning in result["warnings"]:
            print(f"  - {warning}")

    print(f"Used side fallback: {bool(result['used_side_fallback'])}")
    print(f"Predicted body fat % (two-stage model): {float(result['body_fat_percent']):.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with the trained BF% model.")
    parser.add_argument("--mode", type=str, default="direct", choices=["direct", "two_stage"])
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint for direct model mode.")
    parser.add_argument("--outputs_dir", type=str, default="./outputs_two_stage_latest")
    parser.add_argument("--measurement_checkpoint", type=str, default=None, help="Stage-1 checkpoint for two-stage mode.")
    parser.add_argument("--measurement_normalizer", type=str, default=None, help="Stage-1 normalizer JSON.")
    parser.add_argument("--stage2_checkpoint", type=str, default=None, help="Stage-2 checkpoint for two-stage mode.")
    parser.add_argument("--stage2_preprocessor", type=str, default=None, help="Stage-2 preprocessor JSON.")
    parser.add_argument("--front", type=str, required=True)
    parser.add_argument("--side", type=str, default=None, help="Optional. If omitted, the front image is reused as a fallback.")
    parser.add_argument("--height_cm", type=float, default=float("nan"))
    parser.add_argument("--weight_kg", type=float, default=float("nan"))
    parser.add_argument("--age_years", type=float, default=float("nan"))
    parser.add_argument("--sex", type=str, default="unknown", help="male, female, or unknown")
    parser.add_argument("--device", type=str, default=None, help="Optional torch device override.")
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.mode == "direct":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for direct mode.")
        run_direct(args, device)
    else:
        run_two_stage(args, device)


if __name__ == "__main__":
    main()