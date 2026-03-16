from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data.datasets import build_metadata_vector
from data.preprocess import preprocess_single_image
from models.architecture import BFRegressionModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with the trained BF% model.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--front", type=str, required=True)
    parser.add_argument("--side", type=str, default=None, help="Optional. If omitted, the front image is reused as a fallback.")
    parser.add_argument("--height_cm", type=float, default=float("nan"))
    parser.add_argument("--weight_kg", type=float, default=float("nan"))
    parser.add_argument("--sex", type=str, default="unknown", help="male, female, or unknown")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BFRegressionModel().to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    side_path = args.side if args.side is not None else args.front
    front = torch.from_numpy(preprocess_single_image(args.front)).unsqueeze(0).to(device)
    side = torch.from_numpy(preprocess_single_image(side_path)).unsqueeze(0).to(device)
    meta_vec = build_metadata_vector(args.height_cm, args.weight_kg, args.sex)
    meta = torch.tensor([meta_vec], dtype=torch.float32, device=device)

    with torch.no_grad():
        pred = model(front, side, meta).item()
    print(f"Predicted body fat %: {pred:.2f}")


if __name__ == "__main__":
    main()
