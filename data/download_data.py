from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import boto3
import requests
from botocore import UNSIGNED
from botocore.client import Config

THREEDPATBODY_HANDLE = "https://hdl.handle.net/11336/161809"
THREEDPATBODY_PAGE = "https://ri.conicet.gov.ar/handle/11336/161809"
THREEDPATBODY_RESTRICTED_FORM = "https://ri.conicet.gov.ar/handle/11336/161809/restricted-resource"
THREEDPATBODY_DACYTAR_PAGE = "https://dacytar.mincyt.gob.ar/ver/CONICETDig_704d4012e628cd66e864e7f5914a8b84"
THREEDPATBODY_DACYTAR_JSON = "https://dacytar.mincyt.gob.ar/ver/CONICETDig_704d4012e628cd66e864e7f5914a8b84/json"

BODYM_BUCKET = "amazon-bodym"
VISUALBMI_KAGGLE_DATASET = "abidur14004/visual-bmi"
BODYFAT_KAGGLE_DATASET = "fedesoriano/body-fat-prediction-dataset"
BODYFAT_EXTENDED_KAGGLE_DATASET = "simonezappatini/body-fat-extended-dataset"
SAURABH_BODY_MEASUREMENTS_KAGGLE_DATASET = "saurabhshahane/body-measurements-dataset"
TOMBUTTON_BODY_MEASUREMENTS_KAGGLE_DATASET = "tombutton/body-measurements"
HF_BODY_MEASUREMENTS_REPO = "UniqueData/body-measurements-dataset"
OPENICPSR_PROJECT_URL = "https://www.openicpsr.org/openicpsr/project/101343/version/V1/view"
OPENICPSR_PROJECT_DOI = "https://doi.org/10.3886/E101343V1"

ZENODO_BODYFIT_RECORD = "https://zenodo.org/records/5172126"
ZENODO_BODYFIT_FILES = {
    "bodymeasurement_mat": "https://zenodo.org/records/5172126/files/bodymeasurement_mat.zip?download=1",
    "caesar6449v_nicp_fits": "https://zenodo.org/records/5172126/files/caesar6449v_nicp_fits.zip?download=1",
    "rendered_rgb": "https://zenodo.org/records/5172126/files/rendered_rgb.zip?download=1",
    "smpl6890v_lbfgsb_fits": "https://zenodo.org/records/5172126/files/smpl6890v_lbfgsb_fits.zip?download=1",
    "smpl6890v_nicp_fits": "https://zenodo.org/records/5172126/files/smpl6890v_nicp_fits.zip?download=1",
    "smple_lbfgsb_params": "https://zenodo.org/records/5172126/files/smple_lbfgsb_params.zip?download=1",
}
ZENODO_BODYFIT_UPLOAD_FILENAMES = {
    key: Path(url.split("files/")[-1].split("?")[0]).name for key, url in ZENODO_BODYFIT_FILES.items()
}
NCL_BODY_SHAPE_PAGE = "https://data.ncl.ac.uk/articles/dataset/Human_Body_Shape_Classification_Dataset/19307300"
NCL_BODY_SHAPE_URL = "https://data.ncl.ac.uk/ndownloader/files/34292915"
FIGSHARE_NEW_BODY_FAT_PAGE = "https://figshare.com/articles/dataset/DATASET_FOR_NEW_BODY_FAT_MEASUREMENT/12982223"
FIGSHARE_NEW_BODY_FAT_URL = "https://figshare.com/ndownloader/articles/12982223/versions/2"
SHAPY_DATASETS_PAGE = "https://shapy.is.tue.mpg.de/datasets.html"
HBW_EXPECTED_NAMES = {"images", "keypoints", "smplx", "README", "LICENSE", "genders.yaml"}
ARCHIVE_SUFFIXES = {".zip", ".tar", ".tgz", ".gz", ".tar.gz"}

OPENICPSR_KNOWN_FILES = {
    "SixPreds.csv": "31.9 KB",
    "data_for_correlations.xlsx": "52.9 KB",
    "dataforicpsr.sas7bdat": "128 KB",
    "CodeforBlandAltmanPlots.R": "5 KB",
    "CodetoTestCorrelations.R": "3.1 KB",
    "SAS-code-for-ICPSR.sas": "568 bytes",
}

THREEDPATBODY_PARTS: Dict[str, Dict[str, str]] = {
    "pointcloud": {
        "filename": "CONICET_Digital_Nro.e6c7fdd3-b786-434a-a6f1-4b3dbaf29c62_A.zip",
        "label": "body pointcloud (3D)",
        "size": "55.49Mb",
    },
    "anthropometric": {
        "filename": "CONICET_Digital_Nro.e6c7fdd3-b786-434a-a6f1-4b3dbaf29c62_D.zip",
        "label": "anthropometric data",
        "size": "211.4Kb",
    },
    "sample": {
        "filename": "CONICET_Digital_Nro.e6c7fdd3-b786-434a-a6f1-4b3dbaf29c62_G.zip",
        "label": "sample",
        "size": "5.132Mb",
    },
    "body_scans": {
        "filename": "CONICET_Digital_Nro.e6c7fdd3-b786-434a-a6f1-4b3dbaf29c62_J.zip",
        "label": "body scans (3D)",
        "size": "871.6Mb",
    },
}


def log(msg: str) -> None:
    print(msg, flush=True)


def format_bytes(num_bytes: int) -> str:
    num = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if num < 1024.0:
            return f"{num:.1f} {unit}"
        num /= 1024.0
    return f"{num:.1f} PB"


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def count_files(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for p in path.rglob("*") if p.is_file())


def copy_path(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        ensure_parent(dst)
        shutil.copy2(src, dst)


def get_remote_size(url: str, timeout: int = 60) -> Optional[int]:
    try:
        r = requests.head(url, allow_redirects=True, timeout=timeout)
        r.raise_for_status()
        cl = r.headers.get("Content-Length")
        if cl is not None:
            return int(cl)
    except Exception:
        return None
    return None


def download_file(
    url: str,
    out_path: str | Path,
    chunk_size: int = 1024 * 1024,
    skip_existing: bool = True,
    resume: bool = True,
) -> Path:
    out_path = Path(out_path)
    ensure_parent(out_path)
    remote_size = get_remote_size(url)
    local_size = out_path.stat().st_size if out_path.exists() else 0
    if skip_existing and remote_size is not None and out_path.exists() and local_size == remote_size:
        log(f"[skip] {out_path} already exists ({format_bytes(local_size)})")
        return out_path

    headers = {}
    mode = "wb"
    start_byte = 0
    if resume and out_path.exists() and local_size > 0:
        headers["Range"] = f"bytes={local_size}-"
        mode = "ab"
        start_byte = local_size

    with requests.get(url, stream=True, timeout=120, headers=headers, allow_redirects=True) as r:
        r.raise_for_status()
        if start_byte > 0 and r.status_code != 206:
            log(f"[resume-not-supported] restarting full download for {out_path.name}")
            mode = "wb"
            start_byte = 0

        total = None
        if r.status_code == 206:
            content_range = r.headers.get("Content-Range", "")
            m = re.search(r"/(\d+)$", content_range)
            if m:
                total = int(m.group(1))
        elif remote_size is not None:
            total = remote_size
        else:
            cl = r.headers.get("Content-Length")
            if cl is not None:
                total = start_byte + int(cl)

        downloaded = start_byte
        last_report = time.time()
        with open(out_path, mode) as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                now = time.time()
                if now - last_report >= 1.5:
                    if total is not None and total > 0:
                        pct = 100.0 * downloaded / total
                        log(f"[http] {out_path.name}: {pct:6.2f}% ({format_bytes(downloaded)} / {format_bytes(total)})")
                    else:
                        log(f"[http] {out_path.name}: {format_bytes(downloaded)} downloaded")
                    last_report = now

    log(f"[done] {out_path} ({format_bytes(out_path.stat().st_size)})")
    return out_path


def extract_archive(archive_path: str | Path, out_dir: str | Path, skip_existing: bool = True) -> Path:
    archive_path = Path(archive_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if skip_existing and any(out_dir.iterdir()):
        log(f"[skip-extract] {out_dir} already contains files")
        return out_dir
    suffixes = {s.lower() for s in archive_path.suffixes}
    if archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(out_dir)
    elif ".tar" in suffixes or archive_path.suffix.lower() in {".tgz", ".gz"}:
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(out_dir)
    else:
        raise ValueError(f"Unsupported archive type: {archive_path}")
    log(f"[extracted] {archive_path.name} -> {out_dir}")
    return out_dir


def _requests_get(url: str, timeout: int = 60) -> requests.Response:
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0 Safari/537.36"
    }
    return requests.get(url, timeout=timeout, allow_redirects=True, headers=headers)


def _install_local_file(src_path: str | Path, dst_dir: Path, dst_name: str | None = None) -> Path:
    src_path = Path(src_path)
    if not src_path.exists():
        raise FileNotFoundError(src_path)
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / (dst_name or src_path.name)
    shutil.copy2(src_path, dst)
    log(f"[copied] {src_path} -> {dst}")
    return dst


def _install_local_archive(src_path: str | Path, dst_dir: Path, skip_existing: bool = True) -> Path:
    src_path = Path(src_path)
    if not src_path.exists():
        raise FileNotFoundError(src_path)
    archive_copy = _install_local_file(src_path, dst_dir, dst_name=src_path.name)
    extract_archive(archive_copy, dst_dir / "raw", skip_existing=skip_existing)
    return dst_dir / "raw"


def _copy_dir_contents(src_dir: str | Path, dst_dir: Path, skip_existing: bool = True) -> None:
    src_dir = Path(src_dir)
    if not src_dir.exists() or not src_dir.is_dir():
        raise FileNotFoundError(src_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for child in src_dir.iterdir():
        dst = dst_dir / child.name
        if skip_existing and dst.exists():
            continue
        copy_path(child, dst)


def _maybe_flatten_single_nested_dir(dst_dir: Path, expected_names: set[str]) -> None:
    if any((dst_dir / name).exists() for name in expected_names):
        return
    children = [p for p in dst_dir.iterdir() if p.is_dir()]
    if len(children) != 1:
        return
    nested = children[0]
    if not any((nested / name).exists() for name in expected_names):
        return
    for child in list(nested.iterdir()):
        target = dst_dir / child.name
        if not target.exists():
            shutil.move(str(child), str(target))
    try:
        nested.rmdir()
    except OSError:
        pass


def _resolve_hbw_source_dir(src_dir: Path) -> Path:
    if any((src_dir / name).exists() for name in HBW_EXPECTED_NAMES):
        return src_dir
    child_dirs = [p for p in src_dir.iterdir() if p.is_dir()]
    if len(child_dirs) == 1 and any((child_dirs[0] / name).exists() for name in HBW_EXPECTED_NAMES):
        return child_dirs[0]
    return src_dir


def _write_simple_dataset_summary(root: Path, summary_name: str, source_name: str, source_value: str) -> None:
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
    image_files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in image_exts]
    csv_files = list(root.rglob("*.csv"))
    xlsx_files = list(root.rglob("*.xlsx"))
    parquet_files = list(root.rglob("*.parquet"))
    txt_files = list(root.rglob("*.txt"))
    json_files = list(root.rglob("*.json"))
    archive_files = list(root.rglob("*.zip")) + list(root.rglob("*.tar.gz")) + list(root.rglob("*.tgz"))

    summary_path = root / summary_name
    lines = [
        f"{source_name}={source_value}",
        f"image_file_count={len(image_files)}",
        f"csv_file_count={len(csv_files)}",
        f"xlsx_file_count={len(xlsx_files)}",
        f"json_file_count={len(json_files)}",
        f"parquet_file_count={len(parquet_files)}",
        f"txt_file_count={len(txt_files)}",
        f"archive_file_count={len(archive_files)}",
    ]

    if csv_files:
        lines.extend(["", "[csv_files]"] + [str(p.relative_to(root)) for p in csv_files[:50]])
    if xlsx_files:
        lines.extend(["", "[xlsx_files]"] + [str(p.relative_to(root)) for p in xlsx_files[:50]])
    if image_files:
        lines.extend(["", "[sample_images]"] + [str(p.relative_to(root)) for p in image_files[:30]])

    summary_path.write_text("\n".join(lines), encoding="utf-8")
    log(f"[saved] {summary_path}")


def _have_kaggle_credentials() -> bool:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    env_user = bool(os.environ.get("KAGGLE_USERNAME"))
    env_key = bool(os.environ.get("KAGGLE_KEY"))
    return kaggle_json.exists() or (env_user and env_key)


def _download_kaggle_dataset_via_cli(dataset_slug: str, root: Path, marker_name: str, skip_existing: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    marker = root / marker_name
    if skip_existing and marker.exists():
        log(f"[skip] Kaggle dataset already downloaded at {root}")
        return root
    if shutil.which("kaggle") is None:
        raise RuntimeError("Kaggle CLI not found. Install it with: pip install kaggle")
    if not _have_kaggle_credentials():
        raise RuntimeError("Kaggle credentials not found. Put kaggle.json at ~/.kaggle/kaggle.json or set KAGGLE_USERNAME and KAGGLE_KEY.")
    cmd = ["kaggle", "datasets", "download", "-d", dataset_slug, "-p", str(root), "--unzip"]
    log(f"[kaggle] running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    marker.write_text("ok\n", encoding="utf-8")
    return root


def _download_hf_dataset_snapshot(repo_id: str, root: Path, marker_name: str, skip_existing: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    marker = root / marker_name
    if skip_existing and marker.exists():
        log(f"[skip] Hugging Face dataset already downloaded at {root}")
        return root
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise RuntimeError("huggingface_hub not found. Install it with: pip install huggingface_hub") from e
    log(f"[huggingface] downloading dataset repo: {repo_id}")
    cache_path = Path(snapshot_download(repo_id=repo_id, repo_type="dataset"))
    for child in cache_path.iterdir():
        copy_path(child, root / child.name)
    marker.write_text(str(cache_path) + "\n", encoding="utf-8")
    return root


def _unsigned_s3_client():
    return boto3.client("s3", config=Config(signature_version=UNSIGNED), region_name="us-west-2")


def _iter_bodym_objects(client) -> Iterable[dict]:
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BODYM_BUCKET):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            yield obj


def download_bodym(root: str | Path, max_files: int | None = None, skip_existing: bool = True, resume: bool = True, report_every: int = 25) -> Dict[str, Path]:
    _ = resume
    root = Path(root) / "bodym"
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    client = _unsigned_s3_client()
    objects = list(_iter_bodym_objects(client))
    if max_files is not None:
        objects = objects[:max_files]

    total_files = len(objects)
    total_bytes = sum(int(obj.get("Size", 0)) for obj in objects)
    log(f"[bodym] discovered {total_files} files, total size ~ {format_bytes(total_bytes)}")

    completed_bytes = 0
    skipped_files = 0
    skipped_bytes = 0
    downloaded_files = 0
    downloaded_bytes = 0
    saved: Dict[str, Path] = {}
    start_time = time.time()

    for idx, obj in enumerate(objects, start=1):
        key = obj["Key"]
        size = int(obj.get("Size", 0))
        out_path = raw_dir / key
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if skip_existing and out_path.exists() and out_path.stat().st_size == size:
            skipped_files += 1
            skipped_bytes += size
            completed_bytes += size
            saved[key] = out_path
            if idx <= 5 or idx % report_every == 0 or idx == total_files:
                pct = (completed_bytes / total_bytes * 100.0) if total_bytes else 0.0
                log(f"[bodym] {idx}/{total_files} | skipped={skipped_files}, done={pct:6.2f}% ({format_bytes(completed_bytes)} / {format_bytes(total_bytes)})")
            continue

        if out_path.exists() and out_path.stat().st_size != size:
            out_path.unlink()
        client.download_file(BODYM_BUCKET, key, str(out_path))
        final_size = out_path.stat().st_size
        saved[key] = out_path
        completed_bytes += final_size
        downloaded_files += 1
        downloaded_bytes += final_size
        if idx <= 5 or idx % report_every == 0 or idx == total_files:
            elapsed = max(time.time() - start_time, 1e-6)
            rate = completed_bytes / elapsed
            pct = (completed_bytes / total_bytes * 100.0) if total_bytes else 0.0
            eta = (total_bytes - completed_bytes) / rate if rate > 0 and total_bytes > 0 else 0.0
            log(f"[bodym] {idx}/{total_files} | downloaded={downloaded_files}, skipped={skipped_files} | done={pct:6.2f}% ({format_bytes(completed_bytes)} / {format_bytes(total_bytes)}) | rate={format_bytes(int(rate))}/s | eta~{eta/60:.1f} min")

    log(f"[bodym-complete] downloaded={downloaded_files} ({format_bytes(downloaded_bytes)}), skipped={skipped_files} ({format_bytes(skipped_bytes)})")
    return saved


def download_visualbmi(root: str | Path, skip_existing: bool = True, resume: bool = True) -> Path:
    _ = resume
    root = Path(root) / "visualbmi"
    root.mkdir(parents=True, exist_ok=True)
    _download_kaggle_dataset_via_cli(VISUALBMI_KAGGLE_DATASET, root, marker_name="visualbmi_kaggle_download.ok", skip_existing=skip_existing)
    _write_simple_dataset_summary(root, "visualbmi_download_summary.txt", "kaggle_dataset", VISUALBMI_KAGGLE_DATASET)
    return root


def download_bodyfat_kaggle(root: str | Path, skip_existing: bool = True, resume: bool = True) -> Path:
    _ = resume
    root = Path(root) / "bodyfat_kaggle"
    root.mkdir(parents=True, exist_ok=True)
    _download_kaggle_dataset_via_cli(BODYFAT_KAGGLE_DATASET, root, marker_name="bodyfat_kaggle_download.ok", skip_existing=skip_existing)
    _write_simple_dataset_summary(root, "bodyfat_kaggle_download_summary.txt", "kaggle_dataset", BODYFAT_KAGGLE_DATASET)
    return root


def download_bodyfat_extended_kaggle(root: str | Path, skip_existing: bool = True, resume: bool = True) -> Path:
    _ = resume
    root = Path(root) / "bodyfat_extended_kaggle"
    root.mkdir(parents=True, exist_ok=True)
    _download_kaggle_dataset_via_cli(BODYFAT_EXTENDED_KAGGLE_DATASET, root, marker_name="bodyfat_extended_kaggle_download.ok", skip_existing=skip_existing)
    _write_simple_dataset_summary(root, "bodyfat_extended_kaggle_download_summary.txt", "kaggle_dataset", BODYFAT_EXTENDED_KAGGLE_DATASET)
    return root


def download_saurabh_body_measurements(root: str | Path, skip_existing: bool = True, resume: bool = True) -> Path:
    _ = resume
    root = Path(root) / "saurabh_body_measurements"
    root.mkdir(parents=True, exist_ok=True)
    _download_kaggle_dataset_via_cli(SAURABH_BODY_MEASUREMENTS_KAGGLE_DATASET, root, marker_name="saurabh_body_measurements_download.ok", skip_existing=skip_existing)
    _write_simple_dataset_summary(root, "saurabh_body_measurements_download_summary.txt", "kaggle_dataset", SAURABH_BODY_MEASUREMENTS_KAGGLE_DATASET)
    return root


def download_tombutton_body_measurements(root: str | Path, skip_existing: bool = True, resume: bool = True) -> Path:
    _ = resume
    root = Path(root) / "tombutton_body_measurements"
    root.mkdir(parents=True, exist_ok=True)
    _download_kaggle_dataset_via_cli(TOMBUTTON_BODY_MEASUREMENTS_KAGGLE_DATASET, root, marker_name="tombutton_body_measurements_download.ok", skip_existing=skip_existing)
    _write_simple_dataset_summary(root, "tombutton_body_measurements_download_summary.txt", "kaggle_dataset", TOMBUTTON_BODY_MEASUREMENTS_KAGGLE_DATASET)
    return root


def download_hf_body_measurements(root: str | Path, skip_existing: bool = True, resume: bool = True) -> Path:
    _ = resume
    root = Path(root) / "hf_body_measurements"
    root.mkdir(parents=True, exist_ok=True)
    _download_hf_dataset_snapshot(HF_BODY_MEASUREMENTS_REPO, root, marker_name="hf_body_measurements_download.ok", skip_existing=skip_existing)
    _write_simple_dataset_summary(root, "hf_body_measurements_download_summary.txt", "hf_dataset", HF_BODY_MEASUREMENTS_REPO)
    return root


def _is_archive_path(path: Path) -> bool:
    suffixes = {s.lower() for s in path.suffixes}
    return path.suffix.lower() == ".zip" or ".tar" in suffixes or path.suffix.lower() in {".tgz", ".gz"}


def _ensure_upload_dirs(dataset_root: Path) -> tuple[Path, Path]:
    uploads_dir = dataset_root / "uploads"
    raw_dir = dataset_root / "raw"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    return uploads_dir, raw_dir


def _stage_optional_local_input(optional_path: str | Path | None, uploads_dir: Path) -> Optional[Path]:
    if optional_path is None:
        return None
    src = Path(optional_path)
    if not src.exists():
        raise FileNotFoundError(src)
    return _install_local_file(src, uploads_dir, dst_name=src.name)


def _write_upload_instructions(
    dataset_root: Path,
    dataset_label: str,
    source_site: str,
    expected_uploads: Sequence[str] | None = None,
    extra_notes: Sequence[str] | None = None,
) -> Path:
    uploads_dir, raw_dir = _ensure_upload_dirs(dataset_root)
    lines = [
        f"dataset={dataset_label}",
        f"source_site={source_site}",
        f"upload_folder={uploads_dir}",
        f"raw_folder={raw_dir}",
        "",
        "[instructions]",
        "1) Retrieve the dataset from the source_site listed above.",
        f"2) Upload the downloaded file(s) into: {uploads_dir}",
        "3) Re-run the same download_data.py command.",
        "4) The script will detect the uploaded file(s) and extract/copy them into the raw folder.",
    ]
    if expected_uploads:
        lines.extend(["", "[expected_uploads]"])
        lines.extend(expected_uploads)
    if extra_notes:
        lines.extend(["", "[notes]"])
        lines.extend(list(extra_notes))
    path = dataset_root / "UPLOAD_INSTRUCTIONS.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _write_manual_upload_summary(
    dataset_root: Path,
    summary_name: str,
    source_site: str,
    expected_uploads: Sequence[str] | None = None,
    notes: Sequence[str] | None = None,
) -> Path:
    uploads_dir, raw_dir = _ensure_upload_dirs(dataset_root)
    uploaded = sorted(p.name for p in uploads_dir.iterdir() if p.is_file()) if uploads_dir.exists() else []
    raw_files = count_files(raw_dir) if raw_dir.exists() else 0
    lines = [
        f"source_site={source_site}",
        f"upload_folder={uploads_dir}",
        f"raw_folder={raw_dir}",
        f"uploaded_file_count={len(uploaded)}",
        f"raw_file_count={raw_files}",
    ]
    if expected_uploads:
        lines.extend(["", "[expected_uploads]"])
        lines.extend(list(expected_uploads))
    if uploaded:
        lines.extend(["", "[uploaded_files]"])
        lines.extend(uploaded)
    if notes:
        lines.extend(["", "[notes]"])
        lines.extend(list(notes))
    path = dataset_root / summary_name
    path.write_text("\n".join(lines), encoding="utf-8")
    log(f"[saved] {path}")
    return path


def _copy_uploaded_files_by_name(uploads_dir: Path, dest_dir: Path, names: Sequence[str], skip_existing: bool = True) -> Dict[str, Path]:
    copied: Dict[str, Path] = {}
    for name in names:
        src = uploads_dir / name
        if not src.exists() or not src.is_file():
            continue
        dst = dest_dir / name
        if skip_existing and dst.exists():
            copied[name] = dst
            continue
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied[name] = dst
        log(f"[copied] {src} -> {dst}")
    return copied


def _extract_uploaded_archives(
    uploads_dir: Path,
    raw_dir: Path,
    skip_existing: bool = True,
    expected_uploads: Sequence[str] | None = None,
    per_archive_subdirs: bool = False,
    flatten_expected_names: set[str] | None = None,
) -> Dict[str, Path]:
    extracted: Dict[str, Path] = {}
    if not uploads_dir.exists():
        return extracted
    wanted = set(expected_uploads or [])
    for archive in sorted(p for p in uploads_dir.iterdir() if p.is_file() and _is_archive_path(p)):
        if wanted and archive.name not in wanted:
            continue
        out_dir = raw_dir / archive.stem if per_archive_subdirs else raw_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        marker = out_dir / f".{archive.name}.extracted"
        if skip_existing and marker.exists():
            extracted[archive.name] = out_dir
            continue
        extract_archive(archive, out_dir, skip_existing=False)
        if flatten_expected_names:
            _maybe_flatten_single_nested_dir(out_dir, flatten_expected_names)
        marker.write_text("ok\n", encoding="utf-8")
        extracted[archive.name] = out_dir
    return extracted


def _manual_upload_archive_dataset(
    root: str | Path,
    dataset_dir_name: str,
    source_site: str,
    summary_name: str,
    expected_uploads: Sequence[str] | None = None,
    extra_notes: Sequence[str] | None = None,
    per_archive_subdirs: bool = False,
    flatten_expected_names: set[str] | None = None,
    skip_existing: bool = True,
    staged_local_path: str | Path | None = None,
) -> Path:
    dataset_root = Path(root) / dataset_dir_name
    dataset_root.mkdir(parents=True, exist_ok=True)
    uploads_dir, raw_dir = _ensure_upload_dirs(dataset_root)
    _stage_optional_local_input(staged_local_path, uploads_dir)
    _write_upload_instructions(dataset_root, dataset_dir_name, source_site, expected_uploads=expected_uploads, extra_notes=extra_notes)
    extracted = _extract_uploaded_archives(
        uploads_dir,
        raw_dir,
        skip_existing=skip_existing,
        expected_uploads=expected_uploads,
        per_archive_subdirs=per_archive_subdirs,
        flatten_expected_names=flatten_expected_names,
    )
    if not extracted and not any(raw_dir.iterdir()):
        log(f"[{dataset_dir_name}] No uploaded archive detected yet.")
        log(f"[{dataset_dir_name}] Upload the dataset into: {uploads_dir}")
        log(f"[{dataset_dir_name}] Retrieve it from: {source_site}")
    _write_manual_upload_summary(dataset_root, summary_name, source_site, expected_uploads=expected_uploads, notes=extra_notes)
    return dataset_root


def download_bodyfat_csv_local(root: str | Path, local_csv_path: str | Path | None = None, skip_existing: bool = True, resume: bool = True) -> Path:
    _ = resume
    dataset_root = Path(root) / "bodyfat_csv_local"
    dataset_root.mkdir(parents=True, exist_ok=True)
    uploads_dir, raw_dir = _ensure_upload_dirs(dataset_root)
    _stage_optional_local_input(local_csv_path, uploads_dir)
    _write_upload_instructions(
        dataset_root,
        "bodyfat_csv_local",
        "Upload your provided bodyfat.csv file to the upload folder.",
        expected_uploads=["bodyfat.csv"],
        extra_notes=["This dataset is user-provided rather than retrieved from a public website."],
    )
    copied = _copy_uploaded_files_by_name(uploads_dir, dataset_root, ["bodyfat.csv"], skip_existing=skip_existing)
    _copy_uploaded_files_by_name(uploads_dir, raw_dir, ["bodyfat.csv"], skip_existing=skip_existing)
    if not copied and not any(raw_dir.iterdir()):
        log(f"[bodyfat_csv_local] Upload bodyfat.csv into: {uploads_dir}")
    _write_manual_upload_summary(
        dataset_root,
        "bodyfat_csv_local_summary.txt",
        "user_provided_bodyfat.csv",
        expected_uploads=["bodyfat.csv"],
        notes=["Upload bodyfat.csv to uploads/ and rerun this command."],
    )
    return dataset_root


def _write_metadata_only_summary(root: Path, summary_name: str, header_lines: List[str]) -> Path:
    summary_path = root / summary_name
    summary_path.write_text("\n".join(header_lines), encoding="utf-8")
    log(f"[saved] {summary_path}")
    return summary_path


def download_openicpsr_digital_images(root: str | Path, skip_existing: bool = True, resume: bool = True) -> Dict[str, Path]:
    _ = resume
    root = Path(root) / "openicpsr_digital_images"
    root.mkdir(parents=True, exist_ok=True)
    metadata = None
    try:
        metadata = _requests_get(OPENICPSR_PROJECT_URL, timeout=60).text
        (root / "openicpsr_project_page.html").write_text(metadata, encoding="utf-8")
    except Exception as e:
        log(f"[openicpsr] metadata fetch failed: {e}")
    _write_metadata_only_summary(
        root,
        "openicpsr_download_summary.txt",
        [
            f"project_url={OPENICPSR_PROJECT_URL}",
            f"project_doi={OPENICPSR_PROJECT_DOI}",
            "status=manual_files_or_archives_supported",
            "Place 101343-V1.zip or loose files in ./datasets/openicpsr_digital_images/manual_files/.",
            "The script will copy loose files and extract manual ZIP files into ./datasets/openicpsr_digital_images/raw/.",
            "",
            "[known_files]",
        ] + [f"{name} | {size}" for name, size in OPENICPSR_KNOWN_FILES.items()],
    )
    manual_dir = root / "manual_files"
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    copied: Dict[str, Path] = {}
    if manual_dir.exists():
        for item in manual_dir.iterdir():
            if not item.is_file():
                continue
            if item.suffix.lower() == ".zip":
                marker = raw_dir / f".{item.stem}.extracted"
                if not (skip_existing and marker.exists()):
                    extract_archive(item, raw_dir, skip_existing=False)
                    marker.write_text("ok\n", encoding="utf-8")
                copied[item.name] = raw_dir
            else:
                dst = raw_dir / item.name
                if not (skip_existing and dst.exists()):
                    shutil.copy2(item, dst)
                copied[item.name] = dst
    if not copied:
        log("[openicpsr] no files downloaded automatically; place manual files and rerun.")
    return copied


def download_3dpatbody(root: str | Path, include_scans: bool = True, include_pointcloud: bool = False, include_sample: bool = True, skip_existing: bool = True, resume: bool = True, manual_urls: Optional[Dict[str, str]] = None) -> Dict[str, Path]:
    _ = resume
    root = Path(root) / "3dpatbody"
    root.mkdir(parents=True, exist_ok=True)
    metadata = None
    fetch_error = None
    try:
        for url in [THREEDPATBODY_DACYTAR_JSON, THREEDPATBODY_DACYTAR_PAGE, THREEDPATBODY_HANDLE, THREEDPATBODY_PAGE]:
            try:
                r = _requests_get(url, timeout=60)
                r.raise_for_status()
                metadata = r.text
                (root / "3dpatbody_metadata_page.html").write_text(metadata, encoding="utf-8")
                break
            except Exception:
                continue
    except Exception as e:
        fetch_error = str(e)
    _write_metadata_only_summary(
        root,
        "3dpatbody_download_summary.txt",
        [
            f"dataset_handle={THREEDPATBODY_HANDLE}",
            f"repository_page={THREEDPATBODY_PAGE}",
            f"restricted_form={THREEDPATBODY_RESTRICTED_FORM}",
            f"dacytar_page={THREEDPATBODY_DACYTAR_PAGE}",
            f"dacytar_json={THREEDPATBODY_DACYTAR_JSON}",
            "status=restricted_manual_or_approved_links_only",
            f"error={fetch_error}" if fetch_error else "error=none",
            "",
            "[known_parts]",
        ] + [f"{k}: {v['filename']} | {v['label']} | {v['size']}" for k, v in THREEDPATBODY_PARTS.items()],
    )

    downloaded: Dict[str, Path] = {}
    manual_dir = root / "manual_zips"
    if manual_dir.exists():
        suffix_to_part = {"_A.zip": "pointcloud", "_D.zip": "anthropometric", "_G.zip": "sample", "_J.zip": "body_scans"}
        for zip_file in manual_dir.glob("*.zip"):
            matched_part = None
            for suffix, part_name in suffix_to_part.items():
                if zip_file.name.endswith(suffix):
                    matched_part = part_name
                    break
            if matched_part is None:
                continue
            out_dir = root / matched_part
            extract_archive(zip_file, out_dir, skip_existing=skip_existing)
            downloaded[matched_part] = out_dir

    wanted = {"anthropometric": True, "body_scans": include_scans, "pointcloud": include_pointcloud, "sample": include_sample}
    if manual_urls:
        for key, do_it in wanted.items():
            if do_it and key in manual_urls:
                zip_path = root / f"{key}.zip"
                out_dir = root / key
                download_file(manual_urls[key], zip_path, skip_existing=skip_existing, resume=True)
                extract_archive(zip_path, out_dir, skip_existing=skip_existing)
                downloaded[key] = out_dir
    if not downloaded:
        log("[3dpatbody] no files downloaded automatically; dataset is repository-restricted.")
    return downloaded


def download_zenodo_bodyfit(root: str | Path, part: str = "all", skip_existing: bool = True, resume: bool = True) -> Path:
    _ = resume
    expected_parts = list(ZENODO_BODYFIT_FILES) if part == "all" else [part]
    expected_uploads = [ZENODO_BODYFIT_UPLOAD_FILENAMES[p] for p in expected_parts]
    notes = [
        "On the remote cluster, direct Zenodo downloads may fail or produce invalid placeholder files.",
        "Download the listed ZIP files manually from the source_site and upload them into uploads/.",
        "The script will extract each uploaded ZIP into raw/<archive_stem>/.",
    ]
    return _manual_upload_archive_dataset(
        root,
        "zenodo_bodyfit",
        ZENODO_BODYFIT_RECORD,
        "zenodo_bodyfit_download_summary.txt",
        expected_uploads=expected_uploads,
        extra_notes=notes,
        per_archive_subdirs=True,
        skip_existing=skip_existing,
    )


def download_human_body_shape_ncl(root: str | Path, skip_existing: bool = True, resume: bool = True) -> Path:
    _ = resume
    notes = [
        "Direct cluster download may return a placeholder file instead of a real archive.",
        "Retrieve the dataset from the source_site article page, then upload the downloaded archive into uploads/.",
    ]
    return _manual_upload_archive_dataset(
        root,
        "human_body_shape_ncl",
        NCL_BODY_SHAPE_PAGE,
        "human_body_shape_ncl_download_summary.txt",
        expected_uploads=None,
        extra_notes=notes,
        skip_existing=skip_existing,
    )


def download_figshare_new_body_fat(root: str | Path, skip_existing: bool = True, resume: bool = True) -> Path:
    _ = resume
    notes = [
        "Direct cluster download may return a non-archive file.",
        "Retrieve the dataset manually from the Figshare page, then upload the archive into uploads/.",
    ]
    return _manual_upload_archive_dataset(
        root,
        "figshare_new_body_fat",
        FIGSHARE_NEW_BODY_FAT_PAGE,
        "figshare_new_body_fat_download_summary.txt",
        expected_uploads=None,
        extra_notes=notes,
        skip_existing=skip_existing,
    )


def install_shapy_model_agency_local(root: str | Path, local_zip_path: str | Path | None = None, skip_existing: bool = True, resume: bool = True) -> Path:
    _ = resume
    notes = [
        "Retrieve ModelAgencyData.zip from the SHAPY datasets page and upload it into uploads/.",
        "The script will extract it into raw/ when detected.",
    ]
    return _manual_upload_archive_dataset(
        root,
        "shapy_model_agency",
        SHAPY_DATASETS_PAGE,
        "shapy_model_agency_download_summary.txt",
        expected_uploads=["ModelAgencyData.zip"],
        extra_notes=notes,
        skip_existing=skip_existing,
        staged_local_path=local_zip_path,
    )


def install_shapy_hbw_local(root: str | Path, local_path: str | Path | None = None, skip_existing: bool = True, resume: bool = True) -> Path:
    _ = resume
    dataset_root = Path(root) / "shapy_hbw"
    dataset_root.mkdir(parents=True, exist_ok=True)
    uploads_dir, raw_dir = _ensure_upload_dirs(dataset_root)
    _stage_optional_local_input(local_path, uploads_dir)
    notes = [
        "Use the full HBW.zip dataset, not HBW_low_resolution.zip.",
        "Retrieve HBW.zip from the SHAPY datasets page and upload it into uploads/.",
        "After extraction, the script will flatten a single nested HBW folder if needed.",
    ]
    _write_upload_instructions(dataset_root, "shapy_hbw", SHAPY_DATASETS_PAGE, expected_uploads=["HBW.zip"], extra_notes=notes)
    extracted = _extract_uploaded_archives(
        uploads_dir,
        raw_dir,
        skip_existing=skip_existing,
        expected_uploads=["HBW.zip"],
        per_archive_subdirs=False,
        flatten_expected_names=HBW_EXPECTED_NAMES,
    )
    if not extracted and not any(raw_dir.iterdir()):
        log(f"[shapy_hbw] Upload HBW.zip into: {uploads_dir}")
        log(f"[shapy_hbw] Retrieve it from: {SHAPY_DATASETS_PAGE}")
    _maybe_flatten_single_nested_dir(raw_dir, HBW_EXPECTED_NAMES)
    _write_manual_upload_summary(dataset_root, "shapy_hbw_download_summary.txt", SHAPY_DATASETS_PAGE, expected_uploads=["HBW.zip"], notes=notes)
    return dataset_root


def install_mendeley_manual_dataset(
    root: str | Path,
    dataset_dir_name: str,
    source_site: str,
    expected_uploads: Sequence[str] | None = None,
    local_archive_or_file: str | Path | None = None,
    skip_existing: bool = True,
    resume: bool = True,
) -> Path:
    _ = resume
    notes = [
        "This dataset should be downloaded manually from the source_site and uploaded into uploads/.",
        "If the uploaded file is an archive, it will be extracted into raw/.",
    ]
    dataset_root = Path(root) / dataset_dir_name
    dataset_root.mkdir(parents=True, exist_ok=True)
    uploads_dir, raw_dir = _ensure_upload_dirs(dataset_root)
    staged = _stage_optional_local_input(local_archive_or_file, uploads_dir)
    _write_upload_instructions(dataset_root, dataset_dir_name, source_site, expected_uploads=expected_uploads, extra_notes=notes)
    extracted = _extract_uploaded_archives(uploads_dir, raw_dir, skip_existing=skip_existing, expected_uploads=expected_uploads)
    non_archive_uploaded = [p for p in uploads_dir.iterdir() if p.is_file() and not _is_archive_path(p)] if uploads_dir.exists() else []
    for item in non_archive_uploaded:
        if expected_uploads and item.name not in set(expected_uploads):
            continue
        dst = raw_dir / item.name
        if not (skip_existing and dst.exists()):
            shutil.copy2(item, dst)
    if staged is None and not extracted and not any(raw_dir.iterdir()):
        log(f"[{dataset_dir_name}] Upload the manual file(s) into: {uploads_dir}")
        log(f"[{dataset_dir_name}] Retrieve them from: {source_site}")
    _write_manual_upload_summary(dataset_root, f"{dataset_dir_name}_download_summary.txt", source_site, expected_uploads=expected_uploads, notes=notes)
    return dataset_root


def main() -> None:
    valid_datasets = {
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
    }

    parser = argparse.ArgumentParser(description="Download or install datasets for the body-fat project.")
    parser.add_argument("dataset_arg", nargs="?", default=None, help="Optional positional dataset name. Example: python data/download_data.py --root ./datasets all")
    parser.add_argument("--root", type=str, default="./datasets")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--bodym_max_files", type=int, default=None)
    parser.add_argument("--skip_scans", action="store_true")
    parser.add_argument("--include_pointcloud", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip completed files and retry partial files.")
    parser.add_argument("--overwrite", action="store_true", help="Re-download even if files already exist.")
    parser.add_argument("--zenodo_part", type=str, default="all", choices=["all", *sorted(ZENODO_BODYFIT_FILES.keys())])
    parser.add_argument("--bodyfat_csv_local_path", type=str, default=None)
    parser.add_argument("--shapy_model_agency_local_zip", type=str, default=None)
    parser.add_argument("--shapy_hbw_local_path", type=str, default=None)
    parser.add_argument("--mendeley_body_measurements_local", type=str, default=None)
    parser.add_argument("--mendeley_3d_body_scans_local", type=str, default=None)
    parser.add_argument("--patbody_anthropometric_url", type=str, default=None)
    parser.add_argument("--patbody_body_scans_url", type=str, default=None)
    parser.add_argument("--patbody_pointcloud_url", type=str, default=None)
    parser.add_argument("--patbody_sample_url", type=str, default=None)
    args = parser.parse_args()

    dataset_name = args.dataset or args.dataset_arg or "all"
    if dataset_name not in valid_datasets:
        raise SystemExit(f"Unsupported dataset '{dataset_name}'. Valid choices: {sorted(valid_datasets)}")

    skip_existing = not args.overwrite
    resume = args.resume or skip_existing
    continue_on_error = dataset_name == "all"

    manual_urls = {
        "anthropometric": args.patbody_anthropometric_url,
        "body_scans": args.patbody_body_scans_url,
        "pointcloud": args.patbody_pointcloud_url,
        "sample": args.patbody_sample_url,
    }
    manual_urls = {k: v for k, v in manual_urls.items() if v}

    def run_step(label: str, fn) -> None:
        try:
            fn()
        except Exception as e:
            if continue_on_error:
                log(f"[ERROR] {label}: {e}")
            else:
                raise

    if dataset_name in {"all", "3dpatbody"}:
        run_step("3dpatbody", lambda: log(f"3DPatBody processed: {len(download_3dpatbody(args.root, include_scans=not args.skip_scans, include_pointcloud=args.include_pointcloud, include_sample=True, skip_existing=skip_existing, resume=resume, manual_urls=manual_urls if manual_urls else None))} component(s)"))
    if dataset_name in {"all", "bodym"}:
        run_step("bodym", lambda: log(f"BodyM files available: {len(download_bodym(args.root, max_files=args.bodym_max_files, skip_existing=skip_existing, resume=resume))}"))
    if dataset_name in {"all", "visualbmi"}:
        run_step("visualbmi", lambda: log(f"VisualBMI assets available at: {download_visualbmi(args.root, skip_existing=skip_existing, resume=resume)}"))
    if dataset_name in {"all", "bodyfat_kaggle"}:
        run_step("bodyfat_kaggle", lambda: log(f"Body fat Kaggle dataset available at: {download_bodyfat_kaggle(args.root, skip_existing=skip_existing, resume=resume)}"))
    if dataset_name in {"all", "bodyfat_extended_kaggle"}:
        run_step("bodyfat_extended_kaggle", lambda: log(f"Body fat extended Kaggle dataset available at: {download_bodyfat_extended_kaggle(args.root, skip_existing=skip_existing, resume=resume)}"))
    if dataset_name in {"all", "bodyfat_csv_local"}:
        run_step("bodyfat_csv_local", lambda: log(f"bodyfat.csv dataset folder ready at: {download_bodyfat_csv_local(args.root, local_csv_path=args.bodyfat_csv_local_path, skip_existing=skip_existing, resume=resume)}"))
    if dataset_name in {"all", "openicpsr_digital_images"}:
        run_step("openicpsr_digital_images", lambda: log(f"openICPSR files available: {len(download_openicpsr_digital_images(args.root, skip_existing=skip_existing, resume=resume))}"))
    if dataset_name in {"all", "hf_body_measurements"}:
        run_step("hf_body_measurements", lambda: log(f"HF body measurements dataset available at: {download_hf_body_measurements(args.root, skip_existing=skip_existing, resume=resume)}"))
    if dataset_name in {"all", "saurabh_body_measurements"}:
        run_step("saurabh_body_measurements", lambda: log(f"Saurabh body-measurements dataset available at: {download_saurabh_body_measurements(args.root, skip_existing=skip_existing, resume=resume)}"))
    if dataset_name in {"all", "tombutton_body_measurements"}:
        run_step("tombutton_body_measurements", lambda: log(f"Tom Button body-measurements dataset available at: {download_tombutton_body_measurements(args.root, skip_existing=skip_existing, resume=resume)}"))
    if dataset_name in {"all", "zenodo_bodyfit"}:
        run_step("zenodo_bodyfit", lambda: log(f"Zenodo BODY-fit dataset folder ready at: {download_zenodo_bodyfit(args.root, part=args.zenodo_part, skip_existing=skip_existing, resume=resume)}"))
    if dataset_name in {"all", "human_body_shape_ncl"}:
        run_step("human_body_shape_ncl", lambda: log(f"NCL human body shape dataset folder ready at: {download_human_body_shape_ncl(args.root, skip_existing=skip_existing, resume=resume)}"))
    if dataset_name in {"all", "figshare_new_body_fat"}:
        run_step("figshare_new_body_fat", lambda: log(f"Figshare new body-fat dataset folder ready at: {download_figshare_new_body_fat(args.root, skip_existing=skip_existing, resume=resume)}"))
    if dataset_name in {"all", "shapy_model_agency"}:
        run_step("shapy_model_agency", lambda: log(f"SHAPY Model Agency dataset folder ready at: {install_shapy_model_agency_local(args.root, local_zip_path=args.shapy_model_agency_local_zip, skip_existing=skip_existing, resume=resume)}"))
    if dataset_name in {"all", "shapy_hbw"}:
        run_step("shapy_hbw", lambda: log(f"SHAPY HBW dataset folder ready at: {install_shapy_hbw_local(args.root, local_path=args.shapy_hbw_local_path, skip_existing=skip_existing, resume=resume)}"))
    if dataset_name in {"all", "mendeley_body_measurements"}:
        run_step("mendeley_body_measurements", lambda: log(f"Mendeley body-measurements dataset folder ready at: {install_mendeley_manual_dataset(args.root, 'mendeley_body_measurements', 'https://data.mendeley.com/datasets/bjv6c9pmp4/1', local_archive_or_file=args.mendeley_body_measurements_local, skip_existing=skip_existing, resume=resume)}"))
    if dataset_name in {"all", "mendeley_3d_body_scans"}:
        run_step("mendeley_3d_body_scans", lambda: log(f"Mendeley 3D body scans dataset folder ready at: {install_mendeley_manual_dataset(args.root, 'mendeley_3d_body_scans', 'https://data.mendeley.com/datasets/xgrcptfpwt/1', local_archive_or_file=args.mendeley_3d_body_scans_local, skip_existing=skip_existing, resume=resume)}"))


if __name__ == "__main__":
    main()