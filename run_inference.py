from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data.datasets import build_metadata_vector
from data.measurement_datasets import MEASUREMENT_TARGET_NAMES, MeasurementTargetNormalizer
from data.preprocess import preprocess_single_image
from data.stage2_tabular import (
    STAGE2_FEATURE_NAMES,
    TabularPreprocessor,
    apply_hard_truth_height_weight,
    build_stage2_feature_dict,
    sanitize_stage2_measurements,
)
from models.architecture import BFMeasurementMLP, BFRegressionModel, MeasurementRegressionModel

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

def run_two_stage(args, device) -> None:
    side_path = args.side if args.side is not None else args.front
    front = torch.from_numpy(preprocess_single_image(args.front)).unsqueeze(0).to(device)
    side = torch.from_numpy(preprocess_single_image(side_path)).unsqueeze(0).to(device)

    meta_vec = build_metadata_vector(args.height_cm, args.weight_kg, args.age_years, args.sex)
    meta_tensor = torch.tensor([meta_vec], dtype=torch.float32, device=device)

    measurement_normalizer = MeasurementTargetNormalizer.from_json(args.measurement_normalizer)
    if list(measurement_normalizer.target_names) != list(MEASUREMENT_TARGET_NAMES):
        print("Warning: measurement target names differ from current defaults.")

    measurement_model = MeasurementRegressionModel(
        in_channels=2,
        num_targets=len(measurement_normalizer.target_names),
        meta_features=len(meta_vec),
    ).to(device)
    state = torch.load(args.measurement_checkpoint, map_location=device)
    measurement_model.load_state_dict(state)
    measurement_model.eval()

    with torch.no_grad():
        pred_norm = measurement_model(front, side, meta_tensor).detach().cpu().numpy()[0]

    pred_measurements = measurement_normalizer.inverse_transform(pred_norm)
    pred_measurement_dict = {
        name: float(pred_measurements[i])
        for i, name in enumerate(measurement_normalizer.target_names)
    }

    pred_measurement_dict = apply_hard_truth_height_weight(
        pred_measurement_dict,
        hard_height_cm=args.height_cm if args.height_cm == args.height_cm else None,
        hard_weight_kg=args.weight_kg if args.weight_kg == args.weight_kg else None,
    )
    pred_measurement_dict = sanitize_stage2_measurements(
        pred_measurement_dict,
        fallback_height_cm=args.height_cm if args.height_cm == args.height_cm else None,
        fallback_weight_kg=args.weight_kg if args.weight_kg == args.weight_kg else None,
    )

    sex_code = -1.0
    if str(args.sex).strip().lower() in {"male", "m", "man", "1"}:
        sex_code = 1.0
    elif str(args.sex).strip().lower() in {"female", "f", "woman", "0", "2"}:
        sex_code = 0.0

    stage2_feat = build_stage2_feature_dict(
        predicted_measurements=pred_measurement_dict,
        age_years=args.age_years if args.age_years == args.age_years else None,
        sex_code=sex_code,
    )

    stage2_preprocessor = TabularPreprocessor.from_json(args.stage2_preprocessor)
    x = stage2_preprocessor.transform_single(stage2_feat)
    x = torch.from_numpy(x).unsqueeze(0).to(device=device, dtype=torch.float32)
    x_tensor = x

    stage2_model = BFMeasurementMLP(in_features=len(stage2_preprocessor.feature_names)).to(device)
    state2 = torch.load(args.stage2_checkpoint, map_location=device)
    stage2_model.load_state_dict(state2)
    stage2_model.eval()

    with torch.no_grad():
        bf_pred = stage2_model(x_tensor).item()

    print("Predicted measurements:")
    for name in measurement_normalizer.target_names:
        print(f"  {name}: {pred_measurement_dict.get(name, float('nan')):.2f}")

    print("Stage2 feature vector:")
    for name in STAGE2_FEATURE_NAMES:
        val = stage2_feat.get(name, float("nan"))
        try:
            print(f"  {name}: {float(val):.4f}")
        except Exception:
            print(f"  {name}: {val}")

    print(f"Predicted body fat % (two-stage model): {bf_pred:.2f}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with the trained BF% model.")
    parser.add_argument("--mode", type=str, default="direct", choices=["direct", "two_stage"])
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint for direct model mode.")
    parser.add_argument("--measurement_checkpoint", type=str, default=None, help="Stage1 checkpoint for two-stage mode.")
    parser.add_argument("--measurement_normalizer", type=str, default=None, help="Stage1 normalizer JSON for two-stage mode.")
    parser.add_argument("--stage2_checkpoint", type=str, default=None, help="Stage2 checkpoint for two-stage mode.")
    parser.add_argument("--stage2_preprocessor", type=str, default=None, help="Stage2 preprocessor JSON for two-stage mode.")
    parser.add_argument("--front", type=str, required=True)
    parser.add_argument("--side", type=str, default=None, help="Optional. If omitted, the front image is reused as a fallback.")
    parser.add_argument("--height_cm", type=float, default=float("nan"))
    parser.add_argument("--weight_kg", type=float, default=float("nan"))
    parser.add_argument("--age_years", type=float, default=float("nan"))
    parser.add_argument("--sex", type=str, default="unknown", help="male, female, or unknown")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "direct":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for direct mode.")
        run_direct(args, device)
    else:
        required = [args.measurement_checkpoint, args.measurement_normalizer, args.stage2_checkpoint, args.stage2_preprocessor]
        if any(x is None for x in required):
            raise ValueError("two_stage mode requires --measurement_checkpoint, --measurement_normalizer, --stage2_checkpoint, and --stage2_preprocessor")
        run_two_stage(args, device)


if __name__ == "__main__":
    main()