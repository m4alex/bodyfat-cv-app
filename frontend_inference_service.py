from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from capture_quality_checks import run_capture_quality_checks
from data.datasets import build_metadata_vector
from data.measurement_datasets import MEASUREMENT_TARGET_NAMES, MeasurementTargetNormalizer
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

@dataclass
class TwoStageArtifacts:
    measurement_checkpoint: str
    measurement_normalizer: str
    stage2_checkpoint: str
    stage2_preprocessor: str

    @classmethod
    def from_outputs_dir(cls, outputs_dir: str | Path = "./outputs_two_stage_latest") -> "TwoStageArtifacts":
        outputs_dir = Path(outputs_dir)
        return cls(
            measurement_checkpoint=str(outputs_dir / "checkpoints" / "stage1_measurement_model.pt"),
            measurement_normalizer=str(outputs_dir / "artifacts" / "stage1_measurement_normalizer.json"),
            stage2_checkpoint=str(outputs_dir / "checkpoints" / "stage2_bf_model.pt"),
            stage2_preprocessor=str(outputs_dir / "artifacts" / "stage2_tabular_preprocessor.json"),
        )

    def validate(self) -> None:
        missing = [p for p in [
            self.measurement_checkpoint,
            self.measurement_normalizer,
            self.stage2_checkpoint,
            self.stage2_preprocessor,
        ] if not Path(p).exists()]
        if missing:
            joined = "\n".join(f"  - {p}" for p in missing)
            raise FileNotFoundError(f"Missing required two-stage artifact files:\n{joined}")

class TwoStageInferenceService:
    def __init__(self, artifacts: TwoStageArtifacts, device: str | None = None):
        self.artifacts = artifacts
        self.artifacts.validate()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.measurement_normalizer = MeasurementTargetNormalizer.from_json(
            self.artifacts.measurement_normalizer
        )
        self.stage2_preprocessor = TabularPreprocessor.from_json(
            self.artifacts.stage2_preprocessor
        )

        self.measurement_model = MeasurementRegressionModel(
            in_channels=2,
            num_targets=len(self.measurement_normalizer.target_names),
            meta_features=5,
        ).to(self.device)
        self.measurement_model.load_state_dict(
            torch.load(self.artifacts.measurement_checkpoint, map_location=self.device)
        )
        self.measurement_model.eval()

        self.stage2_model = BFMeasurementMLP(
            in_features=len(self.stage2_preprocessor.feature_names)
        ).to(self.device)
        self.stage2_model.load_state_dict(
            torch.load(self.artifacts.stage2_checkpoint, map_location=self.device)
        )
        self.stage2_model.eval()

    def predict(
        self,
        *,
        front_path: str,
        side_path: Optional[str] = None,
        height_cm: float | None = None,
        weight_kg: float | None = None,
        age_years: float | None = None,
        sex: str | None = None,
        run_quality_checks: bool = True,
    ) -> Dict[str, object]:
        front_path = str(front_path)
        side_path = str(side_path) if side_path is not None else None

        quality_report = run_capture_quality_checks(front_path, side_path) if run_quality_checks else None
        warnings: List[str] = []

        used_side_fallback = side_path is None

        if quality_report is not None:
            warnings.extend(quality_report.global_warnings)
            warnings.extend(quality_report.front.warnings)
            if quality_report.front.read_error is not None:
                raise FileNotFoundError(quality_report.front.read_error)

            if quality_report.side is not None:
                if quality_report.side.read_error is not None:
                    used_side_fallback = True
                else:
                    warnings.extend(quality_report.side.warnings)

        effective_side_path = front_path if used_side_fallback else side_path
        if effective_side_path is None:
            effective_side_path = front_path
            used_side_fallback = True

        if not (_is_present_number(height_cm) and _is_present_number(weight_kg) and _is_present_number(age_years) and _sex_to_code(sex) >= 0.0):
            warnings.append(
                "You did not provide all optional data, so the app must estimate more. Accuracy may be lower."
            )

        front = torch.from_numpy(preprocess_single_image(front_path)).unsqueeze(0).to(self.device)
        side = torch.from_numpy(preprocess_single_image(effective_side_path)).unsqueeze(0).to(self.device)

        meta_vec = build_metadata_vector(height_cm, weight_kg, age_years, sex)
        meta_tensor = torch.tensor([meta_vec], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            pred_norm = self.measurement_model(front, side, meta_tensor).detach().cpu().numpy()[0]

        pred_measurements = self.measurement_normalizer.inverse_transform(pred_norm)
        pred_measurement_dict = {
            name: float(pred_measurements[i])
            for i, name in enumerate(self.measurement_normalizer.target_names)
        }

        stage2_measurements = apply_hard_truth_height_weight(
            pred_measurement_dict,
            hard_height_cm=height_cm if _is_present_number(height_cm) else None,
            hard_weight_kg=weight_kg if _is_present_number(weight_kg) else None,
        )
        cleaned_measurements = sanitize_stage2_measurements(
            stage2_measurements,
            fallback_height_cm=height_cm if _is_present_number(height_cm) else None,
            fallback_weight_kg=weight_kg if _is_present_number(weight_kg) else None,
        )

        sex_code = _sex_to_code(sex)
        stage2_features = build_stage2_feature_dict(
            predicted_measurements=cleaned_measurements,
            age_years=age_years if _is_present_number(age_years) else np.nan,
            sex_code=sex_code,
        )
        x = self.stage2_preprocessor.transform_single(stage2_features)
        x_tensor = torch.from_numpy(x).unsqueeze(0).to(device=self.device, dtype=torch.float32)

        with torch.no_grad():
            bf_pred = self.stage2_model(x_tensor).item()

        deduped_warnings: List[str] = []
        seen = set()
        for warning in warnings:
            if warning not in seen:
                deduped_warnings.append(warning)
                seen.add(warning)

        if list(self.measurement_normalizer.target_names) != list(MEASUREMENT_TARGET_NAMES):
            deduped_warnings.append(
                "Measurement target names in the normalizer differ from the current defaults."
            )

        return {
            "body_fat_percent": float(bf_pred),
            "predicted_measurements": {
                key: float(value) if np.isfinite(value) else None
                for key, value in cleaned_measurements.items()
            },
            "stage2_features": {
                key: float(value) if np.isfinite(value) else None
                for key, value in stage2_features.items()
            },
            "quality_report": None if quality_report is None else quality_report.to_dict(),
            "warnings": deduped_warnings,
            "used_side_fallback": bool(used_side_fallback),
        }

def predict_two_stage(
    payload: Dict[str, object],
    service: TwoStageInferenceService,
) -> Dict[str, object]:
    return service.predict(
        front_path=str(payload["front_path"]),
        side_path=str(payload["side_path"]) if payload.get("side_path") else None,
        height_cm=float(payload["height_cm"]) if payload.get("height_cm") is not None else None,
        weight_kg=float(payload["weight_kg"]) if payload.get("weight_kg") is not None else None,
        age_years=float(payload["age_years"]) if payload.get("age_years") is not None else None,
        sex=str(payload["sex"]) if payload.get("sex") is not None else None,
        run_quality_checks=bool(payload.get("run_quality_checks", True)),
    )