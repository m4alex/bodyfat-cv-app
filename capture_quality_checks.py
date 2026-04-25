from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

@dataclass
class CaptureImageChecks:
    path: str
    width: int = 0
    height: int = 0
    is_portrait: bool = False
    brightness_mean: float = float("nan")
    contrast_std: float = float("nan")
    blur_laplacian_var: float = float("nan")
    warnings: List[str] = field(default_factory=list)
    read_error: str | None = None

@dataclass
class CaptureQualityReport:
    ok: bool
    front: CaptureImageChecks
    side: CaptureImageChecks | None
    global_warnings: List[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _load_image(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img

def _check_single_image(path: str | Path) -> CaptureImageChecks:
    path = Path(path)
    checks = CaptureImageChecks(path=str(path))

    try:
        img = _load_image(path)
    except Exception as exc:
        checks.read_error = str(exc)
        checks.warnings.append("Unreadable image file.")
        return checks

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    checks.width = int(w)
    checks.height = int(h)
    checks.is_portrait = bool(h > w)
    checks.brightness_mean = float(gray.mean())
    checks.contrast_std = float(gray.std())
    checks.blur_laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if h < 900 or w < 500:
        checks.warnings.append("Make sure your whole body is visible from head to feet.")
    if w >= h:
        checks.warnings.append("Image should be portrait-oriented.")
    if checks.brightness_mean < 60 or checks.brightness_mean > 210:
        checks.warnings.append("The image is dark or overexposed. Retake in brighter, even light.")
    if checks.contrast_std < 35:
        checks.warnings.append("Use a plain background and avoid heavy shadows.")
    if checks.blur_laplacian_var < 55:
        checks.warnings.append("The image looks blurry. Retake and keep the camera steady.")

    return checks

def run_capture_quality_checks(
    front_path: str | Path,
    side_path: str | Path | None = None,
) -> CaptureQualityReport:
    front = _check_single_image(front_path)
    side = _check_single_image(side_path) if side_path is not None else None

    global_warnings: List[str] = []

    if front.read_error is not None:
        global_warnings.append("Front image could not be read.")
    if side_path is None:
        global_warnings.append(
            "Your side photo is missing, so the app reused the front photo. Accuracy may be lower."
        )
    elif side is not None and side.read_error is not None:
        global_warnings.append(
            "Your side photo could not be read, so the app reused the front photo. Accuracy may be lower."
        )
    elif side is not None:
        global_warnings.append("Use a plain background and stand sideways for the side photo.")

    if front.width and front.height and (front.width < 400 or front.height < 700):
        global_warnings.append("Make sure your whole body is visible from head to feet.")
    if side is not None and side.width and side.height and (side.width < 400 or side.height < 700):
        global_warnings.append("Make sure your whole body is visible from head to feet.")

    ok = front.read_error is None and (side is None or side.read_error is None)

    deduped_global: List[str] = []
    seen = set()
    for warning in global_warnings:
        if warning not in seen:
            deduped_global.append(warning)
            seen.add(warning)

    return CaptureQualityReport(
        ok=ok,
        front=front,
        side=side,
        global_warnings=deduped_global,
    )