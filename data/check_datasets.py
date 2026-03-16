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


def check_3dpatbody(root: Path) -> List[CheckResult]:
    ds = root / "3dpatbody"
    results: List[CheckResult] = []

    if not ds.exists():
        return [CheckResult("3DPatBody", False, "missing", f"{ds} does not exist")]

    summary = ds / "3dpatbody_download_summary.txt"
    metadata_html = ds / "3dpatbody_metadata_page.html"
    metadata_json = ds / "3dpatbody_metadata.json"
    anthropometric_dir = ds / "anthropometric"
    body_scans_dir = ds / "body_scans"
    pointcloud_dir = ds / "pointcloud"
    sample_dir = ds / "sample"

    results.append(
        CheckResult(
            "3DPatBody summary",
            summary.exists(),
            "info" if summary.exists() else "warning",
            f"found {summary.name}" if summary.exists() else "missing 3dpatbody_download_summary.txt",
        )
    )

    meta_exists = metadata_html.exists() or metadata_json.exists()
    meta_name = metadata_html.name if metadata_html.exists() else metadata_json.name
    results.append(
        CheckResult(
            "3DPatBody metadata artifact",
            meta_exists,
            "info" if meta_exists else "warning",
            f"found {meta_name}" if meta_exists else "missing saved metadata page/json",
        )
    )

    extracted_dirs = [p for p in [anthropometric_dir, body_scans_dir, pointcloud_dir, sample_dir] if p.exists()]
    if extracted_dirs:
        desc = ", ".join(f"{p.name} ({count_files(p)} files)" for p in extracted_dirs)
        results.append(CheckResult("3DPatBody extracted content", True, "ok", desc))
    else:
        results.append(
            CheckResult(
                "3DPatBody extracted content",
                False,
                "warning",
                "no extracted dataset component folders found; dataset is still effectively unavailable",
            )
        )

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
        results.append(
            CheckResult(
                "BodyM metadata",
                True,
                "ok",
                "found measurements.csv, subject_to_photo_map.csv, and hwg_metadata.csv",
            )
        )
    else:
        missing = []
        if not measurements:
            missing.append("measurements.csv")
        if not subject_maps:
            missing.append("subject_to_photo_map.csv")
        if not hwg:
            missing.append("hwg_metadata.csv")
        results.append(CheckResult("BodyM metadata", False, "warning", f"missing: {', '.join(missing)}"))

    if masks and masks_left:
        results.append(CheckResult("BodyM silhouette folders", True, "ok", "found both mask and mask_left directories"))
    else:
        results.append(
            CheckResult(
                "BodyM silhouette folders",
                False,
                "warning",
                "expected mask and mask_left directories were not both found",
            )
        )

    results.append(CheckResult("BodyM file inventory", True, "info", f"{files} files, {pngs} image files, total size {fmt_bytes(size)}"))
    return results


def check_visualbmi(root: Path) -> List[CheckResult]:
    ds = root / "visualbmi"
    results: List[CheckResult] = []

    if not ds.exists():
        return [CheckResult("VisualBMI", False, "missing", f"{ds} does not exist")]

    marker = ds / "visualbmi_kaggle_download.ok"
    summary = ds / "visualbmi_download_summary.txt"
    images = count_matching(ds, ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.gif", "*.webp"])
    csvs = count_matching(ds, ["*.csv"])
    files = count_files(ds)

    results.append(CheckResult("VisualBMI marker", marker.exists(), "ok" if marker.exists() else "warning", f"found {marker.name}" if marker.exists() else "missing visualbmi_kaggle_download.ok"))
    results.append(CheckResult("VisualBMI summary", summary.exists(), "info" if summary.exists() else "warning", f"found {summary.name}" if summary.exists() else "missing visualbmi_download_summary.txt"))
    results.append(CheckResult("VisualBMI inventory", files > 0, "ok" if files > 0 else "warning", f"{files} files, {images} image files, {csvs} csv files"))
    return results


def check_bodyfat_kaggle(root: Path) -> List[CheckResult]:
    ds = root / "bodyfat_kaggle"
    results: List[CheckResult] = []
    if not ds.exists():
        return [CheckResult("BodyFat Kaggle", False, "missing", f"{ds} does not exist")]

    marker = ds / "bodyfat_kaggle_download.ok"
    summary = ds / "bodyfat_kaggle_download_summary.txt"
    csvs = count_matching(ds, ["*.csv"])
    results.append(CheckResult("BodyFat Kaggle marker", marker.exists(), "ok" if marker.exists() else "warning", f"found {marker.name}" if marker.exists() else "missing bodyfat_kaggle_download.ok"))
    results.append(CheckResult("BodyFat Kaggle summary", summary.exists(), "info" if summary.exists() else "warning", f"found {summary.name}" if summary.exists() else "missing bodyfat_kaggle_download_summary.txt"))
    results.append(CheckResult("BodyFat Kaggle csv", csvs > 0, "ok" if csvs > 0 else "warning", f"found {csvs} csv file(s)"))
    return results


def check_openicpsr(root: Path) -> List[CheckResult]:
    ds = root / "openicpsr_digital_images"
    results: List[CheckResult] = []
    if not ds.exists():
        return [CheckResult("openICPSR", False, "missing", f"{ds} does not exist")]

    summary = ds / "openicpsr_download_summary.txt"
    page = ds / "openicpsr_project_page.html"
    manual_dir = ds / "manual_files"
    raw_dir = ds / "raw"

    results.append(CheckResult("openICPSR summary", summary.exists(), "info" if summary.exists() else "warning", f"found {summary.name}" if summary.exists() else "missing openicpsr_download_summary.txt"))
    results.append(CheckResult("openICPSR page", page.exists(), "info" if page.exists() else "warning", f"found {page.name}" if page.exists() else "missing openicpsr_project_page.html"))

    zip_count = count_matching(manual_dir, ["*.zip"]) if manual_dir.exists() else 0
    csv_count = count_matching(raw_dir, ["*.csv"]) if raw_dir.exists() else 0
    xlsx_count = count_matching(raw_dir, ["*.xlsx"]) if raw_dir.exists() else 0
    sas_count = count_matching(raw_dir, ["*.sas7bdat", "*.sas", "*.R"]) if raw_dir.exists() else 0

    results.append(CheckResult("openICPSR manual ZIP", zip_count > 0, "ok" if zip_count > 0 else "warning", f"{zip_count} zip archive(s) in manual_files" if zip_count > 0 else "no zip archive in manual_files"))
    results.append(CheckResult("openICPSR extracted content", (csv_count + xlsx_count + sas_count) > 0, "ok" if (csv_count + xlsx_count + sas_count) > 0 else "warning", f"raw contains {csv_count} csv, {xlsx_count} xlsx, {sas_count} sas/R files"))
    return results


def check_hf_body_measurements(root: Path) -> List[CheckResult]:
    ds = root / "hf_body_measurements"
    results: List[CheckResult] = []
    if not ds.exists():
        return [CheckResult("HF body measurements", False, "missing", f"{ds} does not exist")]

    marker = ds / "hf_body_measurements_download.ok"
    summary = ds / "hf_body_measurements_download_summary.txt"
    images = count_matching(ds, ["*.jpg", "*.jpeg", "*.png", "*.webp"])
    jsons = count_matching(ds, ["*.json"])
    csvs = count_matching(ds, ["*.csv"])

    results.append(CheckResult("HF marker", marker.exists(), "ok" if marker.exists() else "warning", f"found {marker.name}" if marker.exists() else "missing hf_body_measurements_download.ok"))
    results.append(CheckResult("HF summary", summary.exists(), "info" if summary.exists() else "warning", f"found {summary.name}" if summary.exists() else "missing hf_body_measurements_download_summary.txt"))
    results.append(CheckResult("HF inventory", (images + jsons + csvs) > 0, "ok" if (images + jsons + csvs) > 0 else "warning", f"{images} image files, {jsons} json files, {csvs} csv files"))
    return results


def print_results(results: List[CheckResult]) -> int:
    bad = 0
    for item in results:
        mark = {
            "ok": "[OK]",
            "info": "[INFO]",
            "warning": "[WARN]",
            "missing": "[MISS]",
        }.get(item.level, "[INFO]")
        print(f"{mark} {item.name}: {item.message}")
        if not item.ok:
            bad += 1
    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description="Check whether project datasets and expected files are present.")
    parser.add_argument("--root", type=str, default="./datasets")
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=[
            "all",
            "3dpatbody",
            "bodym",
            "visualbmi",
            "bodyfat_kaggle",
            "openicpsr_digital_images",
            "hf_body_measurements",
        ],
    )
    args = parser.parse_args()

    root = Path(args.root)
    total_bad = 0

    if args.dataset in {"all", "3dpatbody"}:
        print("\n=== 3DPatBody ===")
        total_bad += print_results(check_3dpatbody(root))

    if args.dataset in {"all", "bodym"}:
        print("\n=== BodyM ===")
        total_bad += print_results(check_bodym(root))

    if args.dataset in {"all", "visualbmi"}:
        print("\n=== VisualBMI ===")
        total_bad += print_results(check_visualbmi(root))

    if args.dataset in {"all", "bodyfat_kaggle"}:
        print("\n=== BodyFat Kaggle ===")
        total_bad += print_results(check_bodyfat_kaggle(root))

    if args.dataset in {"all", "openicpsr_digital_images"}:
        print("\n=== openICPSR ===")
        total_bad += print_results(check_openicpsr(root))

    if args.dataset in {"all", "hf_body_measurements"}:
        print("\n=== HF Body Measurements ===")
        total_bad += print_results(check_hf_body_measurements(root))

    print("\n=== Summary ===")
    if total_bad == 0:
        print("All requested dataset checks passed.")
    else:
        print(f"{total_bad} check(s) need attention.")


if __name__ == "__main__":
    main()
