from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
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
THREEDPATBODY_DACYTAR_PAGE = (
    "https://dacytar.mincyt.gob.ar/ver/CONICETDig_704d4012e628cd66e864e7f5914a8b84"
)
THREEDPATBODY_DACYTAR_JSON = (
    "https://dacytar.mincyt.gob.ar/ver/CONICETDig_704d4012e628cd66e864e7f5914a8b84/json"
)

BODYM_BUCKET = "amazon-bodym"
VISUALBMI_KAGGLE_DATASET = "abidur14004/visual-bmi"
BODYFAT_KAGGLE_DATASET = "fedesoriano/body-fat-prediction-dataset"
OPENICPSR_PROJECT_URL = "https://www.openicpsr.org/openicpsr/project/101343/version/V1/view"
OPENICPSR_PROJECT_DOI = "https://doi.org/10.3886/E101343V1"
HF_BODY_MEASUREMENTS_REPO = "UniqueData/body-measurements-dataset"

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
                        log(
                            f"[http] {out_path.name}: {pct:6.2f}% "
                            f"({format_bytes(downloaded)} / {format_bytes(total)})"
                        )
                    else:
                        log(f"[http] {out_path.name}: {format_bytes(downloaded)} downloaded")
                    last_report = now

    final_size = out_path.stat().st_size
    log(f"[done] {out_path} ({format_bytes(final_size)})")
    return out_path


def extract_zip(zip_path: str | Path, out_dir: str | Path, skip_existing: bool = True) -> Path:
    zip_path = Path(zip_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if skip_existing and any(out_dir.iterdir()):
        log(f"[skip-extract] {out_dir} already contains files")
        return out_dir

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)

    log(f"[extracted] {zip_path.name} -> {out_dir}")
    return out_dir


def _requests_get(url: str, timeout: int = 60) -> requests.Response:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
        )
    }
    return requests.get(url, timeout=timeout, allow_redirects=True, headers=headers)


def _fetch_3dpatbody_metadata() -> Dict[str, object]:
    errors: List[str] = []
    candidates = [
        THREEDPATBODY_DACYTAR_JSON,
        THREEDPATBODY_DACYTAR_PAGE,
        THREEDPATBODY_HANDLE,
        THREEDPATBODY_PAGE,
    ]

    for url in candidates:
        try:
            r = _requests_get(url, timeout=60)
            r.raise_for_status()

            if url.endswith("/json"):
                return {"source_url": url, "kind": "json", "data": r.json()}
            return {"source_url": url, "kind": "html", "data": r.text}
        except Exception as e:
            errors.append(f"{url} -> {e}")

    raise RuntimeError("Could not fetch 3DPatBody metadata.\n" + "\n".join(errors))


def _save_3dpatbody_metadata_artifact(root: Path, metadata: Dict[str, object]) -> None:
    if metadata["kind"] == "json":
        out_path = root / "3dpatbody_metadata.json"
        out_path.write_text(json.dumps(metadata["data"], indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"[saved] {out_path}")
    else:
        out_path = root / "3dpatbody_metadata_page.html"
        out_path.write_text(str(metadata["data"]), encoding="utf-8")
        log(f"[saved] {out_path}")


def _write_3dpatbody_summary(root: Path, metadata: Optional[Dict[str, object]], error: Optional[str]) -> Path:
    summary_path = root / "3dpatbody_download_summary.txt"
    lines = [
        f"dataset_handle={THREEDPATBODY_HANDLE}",
        f"repository_page={THREEDPATBODY_PAGE}",
        f"restricted_form={THREEDPATBODY_RESTRICTED_FORM}",
        f"dacytar_page={THREEDPATBODY_DACYTAR_PAGE}",
        f"dacytar_json={THREEDPATBODY_DACYTAR_JSON}",
        "",
        "[status]",
        "3DPatBody is treated as repository-restricted by this script.",
        "Automatic direct download is not attempted unless you provide approved direct URLs or local ZIP files.",
        "",
        "[known_parts]",
    ]

    for key, info in THREEDPATBODY_PARTS.items():
        lines.append(f"{key}: {info['filename']} | {info['label']} | {info['size']}")

    lines.extend(
        [
            "",
            "[usage_note]",
            "Use one of these options:",
            "1) Request access from the repository form.",
            "2) Download the ZIP files manually after approval and place them locally.",
            "3) Pass approved direct URLs manually if the repository provides them.",
        ]
    )

    if metadata is not None:
        lines.extend(
            [
                "",
                "[metadata_source]",
                str(metadata.get("source_url")),
                f"kind={metadata.get('kind')}",
            ]
        )

    if error:
        lines.extend(["", "[error]", error])

    summary_path.write_text("\n".join(lines), encoding="utf-8")
    log(f"[saved] {summary_path}")
    return summary_path


def _extract_local_3dpatbody_zips(root: Path, skip_existing: bool = True) -> Dict[str, Path]:
    manual_dir = root / "manual_zips"
    extracted: Dict[str, Path] = {}

    if not manual_dir.exists():
        return extracted

    suffix_to_part = {
        "_A.zip": "pointcloud",
        "_D.zip": "anthropometric",
        "_G.zip": "sample",
        "_J.zip": "body_scans",
    }

    for zip_file in manual_dir.glob("*.zip"):
        matched_part = None
        for suffix, part_name in suffix_to_part.items():
            if zip_file.name.endswith(suffix):
                matched_part = part_name
                break

        if matched_part is None:
            continue

        out_dir = root / matched_part
        extract_zip(zip_file, out_dir, skip_existing=skip_existing)
        extracted[matched_part] = out_dir

    return extracted


def download_3dpatbody(
    root: str | Path,
    include_scans: bool = True,
    include_pointcloud: bool = False,
    include_sample: bool = True,
    skip_existing: bool = True,
    resume: bool = True,
    manual_urls: Optional[Dict[str, str]] = None,
) -> Dict[str, Path]:
    _ = resume
    root = Path(root) / "3dpatbody"
    root.mkdir(parents=True, exist_ok=True)

    downloaded: Dict[str, Path] = {}

    metadata = None
    fetch_error = None
    try:
        metadata = _fetch_3dpatbody_metadata()
        log(f"[3dpatbody] metadata fetched from: {metadata['source_url']}")
        _save_3dpatbody_metadata_artifact(root, metadata)
    except Exception as e:
        fetch_error = str(e)
        log(f"[3dpatbody] metadata fetch failed: {e}")

    _write_3dpatbody_summary(root, metadata=metadata, error=fetch_error)
    downloaded.update(_extract_local_3dpatbody_zips(root, skip_existing=skip_existing))

    wanted = {
        "anthropometric": True,
        "body_scans": include_scans,
        "pointcloud": include_pointcloud,
        "sample": include_sample,
    }

    if manual_urls:
        for key, do_it in wanted.items():
            if not do_it:
                continue
            url = manual_urls.get(key)
            if not url:
                continue

            zip_path = root / f"{key}.zip"
            out_dir = root / key
            download_file(url, zip_path, skip_existing=skip_existing, resume=True)
            extract_zip(zip_path, out_dir, skip_existing=skip_existing)
            downloaded[key] = out_dir

    if not downloaded:
        log("[3dpatbody] no files downloaded automatically.")
        log("[3dpatbody] reason: dataset is repository-restricted.")
        log(
            "[3dpatbody] place approved ZIPs in ./datasets/3dpatbody/manual_zips/ "
            "or provide approved direct URLs with CLI overrides."
        )

    return downloaded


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


def download_bodym(
    root: str | Path,
    max_files: int | None = None,
    skip_existing: bool = True,
    resume: bool = True,
    report_every: int = 25,
) -> Dict[str, Path]:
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

        if skip_existing and out_path.exists():
            local_size = out_path.stat().st_size
            if local_size == size:
                skipped_files += 1
                skipped_bytes += size
                completed_bytes += size
                saved[key] = out_path

                if idx <= 5 or idx % report_every == 0 or idx == total_files:
                    pct = (completed_bytes / total_bytes * 100.0) if total_bytes else 0.0
                    log(
                        f"[bodym] {idx}/{total_files} | skipped={skipped_files}, "
                        f"done={pct:6.2f}% ({format_bytes(completed_bytes)} / {format_bytes(total_bytes)})"
                    )
                continue
            else:
                log(
                    f"[bodym] re-downloading partial/mismatched file: {key} "
                    f"(local={format_bytes(local_size)}, remote={format_bytes(size)})"
                )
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

            log(
                f"[bodym] {idx}/{total_files} | downloaded={downloaded_files}, skipped={skipped_files} | "
                f"done={pct:6.2f}% ({format_bytes(completed_bytes)} / {format_bytes(total_bytes)}) | "
                f"rate={format_bytes(int(rate))}/s | eta~{eta/60:.1f} min"
            )

    log(
        f"[bodym-complete] downloaded={downloaded_files} ({format_bytes(downloaded_bytes)}), "
        f"skipped={skipped_files} ({format_bytes(skipped_bytes)})"
    )
    return saved


def _have_kaggle_credentials() -> bool:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    env_user = bool(os.environ.get("KAGGLE_USERNAME"))
    env_key = bool(os.environ.get("KAGGLE_KEY"))
    return kaggle_json.exists() or (env_user and env_key)


def _download_kaggle_dataset_via_cli(
    dataset_slug: str,
    root: Path,
    marker_name: str,
    skip_existing: bool = True,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)

    marker = root / marker_name
    if skip_existing and marker.exists():
        log(f"[skip] Kaggle dataset already downloaded at {root}")
        return root

    if shutil.which("kaggle") is None:
        raise RuntimeError("Kaggle CLI not found. Install it with: pip install kaggle")

    if not _have_kaggle_credentials():
        raise RuntimeError(
            "Kaggle credentials not found. Put kaggle.json at ~/.kaggle/kaggle.json "
            "or set KAGGLE_USERNAME and KAGGLE_KEY."
        )

    cmd = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset_slug,
        "-p",
        str(root),
        "--unzip",
    ]
    log(f"[kaggle] running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    marker.write_text("ok\n", encoding="utf-8")
    return root


def _write_simple_dataset_summary(
    root: Path,
    summary_name: str,
    source_name: str,
    source_value: str,
) -> None:
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
    image_files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in image_exts]
    csv_files = list(root.rglob("*.csv"))
    xlsx_files = list(root.rglob("*.xlsx"))
    parquet_files = list(root.rglob("*.parquet"))
    txt_files = list(root.rglob("*.txt"))
    json_files = list(root.rglob("*.json"))

    summary_path = root / summary_name
    lines = [
        f"{source_name}={source_value}",
        f"image_file_count={len(image_files)}",
        f"csv_file_count={len(csv_files)}",
        f"xlsx_file_count={len(xlsx_files)}",
        f"json_file_count={len(json_files)}",
        f"parquet_file_count={len(parquet_files)}",
        f"txt_file_count={len(txt_files)}",
    ]

    if csv_files:
        lines.append("")
        lines.append("[csv_files]")
        lines.extend(str(p.relative_to(root)) for p in csv_files[:50])

    if xlsx_files:
        lines.append("")
        lines.append("[xlsx_files]")
        lines.extend(str(p.relative_to(root)) for p in xlsx_files[:50])

    if image_files:
        lines.append("")
        lines.append("[sample_images]")
        lines.extend(str(p.relative_to(root)) for p in image_files[:30])

    summary_path.write_text("\n".join(lines), encoding="utf-8")
    log(f"[saved] {summary_path}")


def download_visualbmi(
    root: str | Path,
    skip_existing: bool = True,
    resume: bool = True,
) -> Path:
    _ = resume
    root = Path(root) / "visualbmi"
    root.mkdir(parents=True, exist_ok=True)

    _download_kaggle_dataset_via_cli(
        VISUALBMI_KAGGLE_DATASET,
        root,
        marker_name="visualbmi_kaggle_download.ok",
        skip_existing=skip_existing,
    )
    _write_simple_dataset_summary(root, "visualbmi_download_summary.txt", "kaggle_dataset", VISUALBMI_KAGGLE_DATASET)
    return root


def download_bodyfat_kaggle(
    root: str | Path,
    skip_existing: bool = True,
    resume: bool = True,
) -> Path:
    _ = resume
    root = Path(root) / "bodyfat_kaggle"
    root.mkdir(parents=True, exist_ok=True)

    _download_kaggle_dataset_via_cli(
        BODYFAT_KAGGLE_DATASET,
        root,
        marker_name="bodyfat_kaggle_download.ok",
        skip_existing=skip_existing,
    )
    _write_simple_dataset_summary(root, "bodyfat_kaggle_download_summary.txt", "kaggle_dataset", BODYFAT_KAGGLE_DATASET)
    return root


def _download_hf_dataset_snapshot(
    repo_id: str,
    root: Path,
    marker_name: str,
    skip_existing: bool = True,
) -> Path:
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
    cache_path_str = snapshot_download(repo_id=repo_id, repo_type="dataset")
    cache_path = Path(cache_path_str)

    for child in cache_path.iterdir():
        dst = root / child.name
        copy_path(child, dst)

    marker.write_text(str(cache_path) + "\n", encoding="utf-8")
    log(f"[huggingface] copied snapshot to: {root}")
    return root


def download_hf_body_measurements(
    root: str | Path,
    skip_existing: bool = True,
    resume: bool = True,
) -> Path:
    _ = resume
    root = Path(root) / "hf_body_measurements"
    root.mkdir(parents=True, exist_ok=True)

    _download_hf_dataset_snapshot(
        HF_BODY_MEASUREMENTS_REPO,
        root,
        marker_name="hf_body_measurements_download.ok",
        skip_existing=skip_existing,
    )
    _write_simple_dataset_summary(root, "hf_body_measurements_download_summary.txt", "hf_dataset", HF_BODY_MEASUREMENTS_REPO)
    return root


def _fetch_openicpsr_metadata() -> Dict[str, object]:
    r = _requests_get(OPENICPSR_PROJECT_URL, timeout=60)
    r.raise_for_status()
    return {"source_url": OPENICPSR_PROJECT_URL, "kind": "html", "data": r.text}


def _save_openicpsr_metadata_artifact(root: Path, metadata: Dict[str, object]) -> None:
    out_path = root / "openicpsr_project_page.html"
    out_path.write_text(str(metadata["data"]), encoding="utf-8")
    log(f"[saved] {out_path}")


def _write_openicpsr_summary(root: Path, metadata: Optional[Dict[str, object]], error: Optional[str]) -> Path:
    summary_path = root / "openicpsr_download_summary.txt"
    lines = [
        f"project_url={OPENICPSR_PROJECT_URL}",
        f"project_doi={OPENICPSR_PROJECT_DOI}",
        "",
        "[status]",
        "openICPSR is handled as metadata plus manual archives/files in this script.",
        "Place the downloaded project ZIP (for example 101343-V1.zip) or loose files in ./datasets/openicpsr_digital_images/manual_files/.",
        "The script will copy loose files and extract manual ZIP files into ./datasets/openicpsr_digital_images/raw/.",
        "",
        "[known_files]",
    ]

    for name, size in OPENICPSR_KNOWN_FILES.items():
        lines.append(f"{name} | {size}")

    if metadata is not None:
        lines.extend(["", "[metadata_source]", str(metadata.get("source_url"))])

    if error:
        lines.extend(["", "[error]", error])

    summary_path.write_text("\n".join(lines), encoding="utf-8")
    log(f"[saved] {summary_path}")
    return summary_path


def _copy_openicpsr_manual_files(root: Path, skip_existing: bool = True) -> Dict[str, Path]:
    manual_dir = root / "manual_files"
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    copied: Dict[str, Path] = {}
    if not manual_dir.exists():
        return copied

    for item in manual_dir.iterdir():
        if not item.is_file() or item.suffix.lower() == ".zip":
            continue

        dst = raw_dir / item.name
        if skip_existing and dst.exists():
            copied[item.name] = dst
            continue

        shutil.copy2(item, dst)
        copied[item.name] = dst
        log(f"[copied] {item} -> {dst}")

    return copied


def _extract_openicpsr_manual_archives(root: Path, skip_existing: bool = True) -> Dict[str, Path]:
    manual_dir = root / "manual_files"
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    extracted: Dict[str, Path] = {}
    if not manual_dir.exists():
        return extracted

    for archive in sorted(manual_dir.glob("*.zip")):
        marker = raw_dir / f".{archive.stem}.extracted"
        if skip_existing and marker.exists():
            extracted[archive.name] = raw_dir
            log(f"[skip-extract] {archive.name} already extracted into {raw_dir}")
            continue

        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(raw_dir)
        marker.write_text("ok\n", encoding="utf-8")
        extracted[archive.name] = raw_dir
        log(f"[extracted] {archive} -> {raw_dir}")

    return extracted


def download_openicpsr_digital_images(
    root: str | Path,
    skip_existing: bool = True,
    resume: bool = True,
) -> Dict[str, Path]:
    _ = resume
    root = Path(root) / "openicpsr_digital_images"
    root.mkdir(parents=True, exist_ok=True)

    files: Dict[str, Path] = {}

    metadata = None
    fetch_error = None
    try:
        metadata = _fetch_openicpsr_metadata()
        log(f"[openicpsr] metadata fetched from: {metadata['source_url']}")
        _save_openicpsr_metadata_artifact(root, metadata)
    except Exception as e:
        fetch_error = str(e)
        log(f"[openicpsr] metadata fetch failed: {e}")

    _write_openicpsr_summary(root, metadata=metadata, error=fetch_error)
    files.update(_copy_openicpsr_manual_files(root, skip_existing=skip_existing))
    files.update(_extract_openicpsr_manual_archives(root, skip_existing=skip_existing))

    if not files:
        log("[openicpsr] no files downloaded automatically.")
        log(
            "[openicpsr] place manually downloaded files or 101343-V1.zip in "
            "./datasets/openicpsr_digital_images/manual_files/ and rerun."
        )

    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Download datasets for the body-fat project.")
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
    parser.add_argument("--bodym_max_files", type=int, default=None)
    parser.add_argument("--skip_scans", action="store_true")
    parser.add_argument("--include_pointcloud", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip completed files and retry partial files.")
    parser.add_argument("--overwrite", action="store_true", help="Re-download even if files already exist.")

    parser.add_argument("--patbody_anthropometric_url", type=str, default=None)
    parser.add_argument("--patbody_body_scans_url", type=str, default=None)
    parser.add_argument("--patbody_pointcloud_url", type=str, default=None)
    parser.add_argument("--patbody_sample_url", type=str, default=None)

    args = parser.parse_args()

    skip_existing = not args.overwrite
    resume = args.resume or skip_existing

    manual_urls = {
        "anthropometric": args.patbody_anthropometric_url,
        "body_scans": args.patbody_body_scans_url,
        "pointcloud": args.patbody_pointcloud_url,
        "sample": args.patbody_sample_url,
    }
    manual_urls = {k: v for k, v in manual_urls.items() if v}

    if args.dataset in {"all", "3dpatbody"}:
        result = download_3dpatbody(
            args.root,
            include_scans=not args.skip_scans,
            include_pointcloud=args.include_pointcloud,
            include_sample=True,
            skip_existing=skip_existing,
            resume=resume,
            manual_urls=manual_urls if manual_urls else None,
        )
        log("3DPatBody processed:")
        if result:
            for k, v in result.items():
                log(f"  {k}: {v}")
        else:
            log("  no files were auto-downloaded; check datasets/3dpatbody/3dpatbody_download_summary.txt")

    if args.dataset in {"all", "bodym"}:
        result = download_bodym(
            args.root,
            max_files=args.bodym_max_files,
            skip_existing=skip_existing,
            resume=resume,
        )
        log(f"BodyM files available: {len(result)}")

    if args.dataset in {"all", "visualbmi"}:
        path = download_visualbmi(args.root, skip_existing=skip_existing, resume=resume)
        log(f"VisualBMI assets available at: {path}")

    if args.dataset in {"all", "bodyfat_kaggle"}:
        path = download_bodyfat_kaggle(args.root, skip_existing=skip_existing, resume=resume)
        log(f"Body fat Kaggle dataset available at: {path}")

    if args.dataset in {"all", "openicpsr_digital_images"}:
        files = download_openicpsr_digital_images(args.root, skip_existing=skip_existing, resume=resume)
        log(f"openICPSR files available: {len(files)}")

    if args.dataset in {"all", "hf_body_measurements"}:
        path = download_hf_body_measurements(args.root, skip_existing=skip_existing, resume=resume)
        log(f"Hugging Face body-measurements dataset available at: {path}")


if __name__ == "__main__":
    main()
