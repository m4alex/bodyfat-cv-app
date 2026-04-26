from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List


@dataclass
class CheckResult:
    name: str
    ok: bool
    level: str
    message: str


def count_files(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for p in path.rglob("*") if p.is_file())


def count_matching(path: Path, patterns: Iterable[str]) -> int:
    if not path.exists():
        return 0
    total = 0
    for pattern in patterns:
        total += len(list(path.rglob(pattern)))
    return total


def total_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def fmt_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if value < 1024.0:
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} PB"


def generic_inventory_check(root: Path, dataset_dir: str, label: str) -> List[CheckResult]:
    ds = root / dataset_dir
    results: List[CheckResult] = []
    if not ds.exists():
        return [CheckResult(label, False, "missing", f"{ds} does not exist")]
    images = count_matching(ds, ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.gif", "*.webp"])
    csvs = count_matching(ds, ["*.csv"])
    xlsx = count_matching(ds, ["*.xlsx", "*.xls"])
    jsons = count_matching(ds, ["*.json"])
    zips = count_matching(ds, ["*.zip", "*.tgz", "*.tar", "*.gz"])
    files = count_files(ds)
    size = total_size(ds)
    uploads_dir = ds / "uploads"
    raw_dir = ds / "raw"
    instructions = ds / "UPLOAD_INSTRUCTIONS.txt"
    uploaded = count_files(uploads_dir) if uploads_dir.exists() else 0
    raw_files = count_files(raw_dir) if raw_dir.exists() else 0
    results.append(CheckResult(f"{label} inventory", files > 0, "ok" if files > 0 else "warning", f"{files} files, {images} images, {csvs} csv, {xlsx} xlsx, {jsons} json, {zips} archives, total {fmt_bytes(size)}"))
    if uploads_dir.exists():
        results.append(CheckResult(f"{label} uploads folder", True, "info", f"{uploads_dir} exists with {uploaded} uploaded file(s)"))
    if raw_dir.exists():
        results.append(CheckResult(f"{label} raw folder", raw_files > 0, "ok" if raw_files > 0 else "warning", f"{raw_dir} contains {raw_files} file(s)"))
    results.append(CheckResult(f"{label} upload instructions", instructions.exists(), "info" if instructions.exists() else "warning", f"found {instructions.name}" if instructions.exists() else "missing UPLOAD_INSTRUCTIONS.txt"))
    summary_files = list(ds.glob("*_summary.txt")) + list(ds.glob("*_download_summary.txt"))
    results.append(CheckResult(f"{label} summary", len(summary_files) > 0, "info" if summary_files else "warning", f"found {summary_files[0].name}" if summary_files else "missing summary txt"))
    return results


def check_3dpatbody(root: Path) -> List[CheckResult]:
    ds = root / "3dpatbody"
    results: List[CheckResult] = []
    if not ds.exists():
        return [CheckResult("3DPatBody", False, "missing", f"{ds} does not exist")]
    summary = ds / "3dpatbody_download_summary.txt"
    anthropometric_dir = ds / "anthropometric"
    body_scans_dir = ds / "body_scans"
    pointcloud_dir = ds / "pointcloud"
    sample_dir = ds / "sample"
    results.append(CheckResult("3DPatBody summary", summary.exists(), "info" if summary.exists() else "warning", f"found {summary.name}" if summary.exists() else "missing 3dpatbody_download_summary.txt"))
    extracted_dirs = [p for p in [anthropometric_dir, body_scans_dir, pointcloud_dir, sample_dir] if p.exists()]
    if extracted_dirs:
        desc = ", ".join(f"{p.name} ({count_files(p)} files)" for p in extracted_dirs)
        results.append(CheckResult("3DPatBody extracted content", True, "ok", desc))
    else:
        results.append(CheckResult("3DPatBody extracted content", False, "warning", "no extracted dataset component folders found; dataset is still effectively unavailable"))
    return results


def check_bodym(root: Path) -> List[CheckResult]:
    ds = root / "bodym" / "raw"
    results: List[CheckResult] = []
    if not ds.exists():
        return [CheckResult("BodyM", False, "missing", f"{ds} does not exist")]
    measurements = list(ds.rglob("measurements.csv"))
    subject_maps = list(ds.rglob("subject_to_photo_map.csv"))
    hwg = list(ds.rglob("hwg_metadata.csv"))
    masks = list(ds.rglob("mask"))
    masks_left = list(ds.rglob("mask_left"))
    pngs = count_matching(ds, ["*.png", "*.jpg", "*.jpeg"])
    files = count_files(ds)
    size = total_size(ds)
    if measurements and subject_maps and hwg:
        results.append(CheckResult("BodyM metadata", True, "ok", "found measurements.csv, subject_to_photo_map.csv, and hwg_metadata.csv"))
    else:
        missing = []
        if not measurements:
            missing.append("measurements.csv")
        if not subject_maps:
            missing.append("subject_to_photo_map.csv")
        if not hwg:
            missing.append("hwg_metadata.csv")
        results.append(CheckResult("BodyM metadata", False, "warning", f"missing: {', '.join(missing)}"))
    results.append(CheckResult("BodyM silhouette folders", bool(masks and masks_left), "ok" if masks and masks_left else "warning", "found both mask and mask_left directories" if masks and masks_left else "expected mask and mask_left directories were not both found"))
    results.append(CheckResult("BodyM file inventory", True, "info", f"{files} files, {pngs} image files, total size {fmt_bytes(size)}"))
    return results


def check_dataset_list(root: Path, dataset_names: List[str]) -> int:
    total_bad = 0
    for name in dataset_names:
        label = name.replace("_", " ")
        print(f"\n=== {label} ===")
        if name == "3dpatbody":
            results = check_3dpatbody(root)
        elif name == "bodym":
            results = check_bodym(root)
        else:
            results = generic_inventory_check(root, name, label)
        for item in results:
            mark = {"ok": "[OK]", "info": "[INFO]", "warning": "[WARN]", "missing": "[MISS]"}.get(item.level, "[INFO]")
            print(f"{mark} {item.name}: {item.message}")
            if not item.ok:
                total_bad += 1
    return total_bad


def main() -> None:
    parser = argparse.ArgumentParser(description="Check whether project datasets and expected files are present.")
    parser.add_argument("dataset_arg", nargs="?", default=None)
    parser.add_argument("--root", type=str, default="./datasets")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=[
            "all",
            "3dpatbody",
            "bodym",
            "visualbmi",
            "bodyfat_kaggle",
            "bodyfat_extended_kaggle",
            "bodyfat_csv_local",
            "openicpsr_digital_images",
            "hf_body_measurements",
            "saurabh_body_measurements",
            "tombutton_body_measurements",
            "zenodo_bodyfit",
            "human_body_shape_ncl",
            "figshare_new_body_fat",
            "shapy_model_agency",
            "shapy_hbw",
            "mendeley_body_measurements",
            "mendeley_3d_body_scans",
        ],
    )
    args = parser.parse_args()
    root = Path(args.root)
    dataset_name = args.dataset or args.dataset_arg or "all"

    if dataset_name == "all":
        names = [
            "3dpatbody",
            "bodym",
            "visualbmi",
            "bodyfat_kaggle",
            "bodyfat_extended_kaggle",
            "bodyfat_csv_local",
            "openicpsr_digital_images",
            "hf_body_measurements",
            "saurabh_body_measurements",
            "tombutton_body_measurements",
            "zenodo_bodyfit",
            "human_body_shape_ncl",
            "figshare_new_body_fat",
            "shapy_model_agency",
            "shapy_hbw",
            "mendeley_body_measurements",
            "mendeley_3d_body_scans",
        ]
    else:
        names = [dataset_name]

    total_bad = check_dataset_list(root, names)
    print("\n=== Summary ===")
    if total_bad == 0:
        print("All requested dataset checks passed.")
    else:
        print(f"{total_bad} check(s) need attention.")


if __name__ == "__main__":
    main()