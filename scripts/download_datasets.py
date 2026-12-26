"""Automated, resumable dataset downloader for FloraGuard AI.

Primary Dataset: PlantVillage (RGB color, 38 classes across 14 crops)
  - GitHub mirror (no credentials required): spMohanty/PlantVillage-Dataset
  - Optional Kaggle CLI source (requires user's ~/.kaggle/kaggle.json or env vars)

Secondary Dataset: PlantDoc (field-condition external validation)
  - GitHub: pratikkayal/PlantDoc-Dataset (sanitizes Windows-illegal filename chars)

NEVER embeds credentials in source code.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import DOWNLOADS_DIR, RAW_DATASETS_DIR, ensure_directories

PLANTVILLAGE_GITHUB_ZIP = (
    "https://github.com/spMohanty/PlantVillage-Dataset/archive/refs/heads/master.zip"
)
PLANTDOC_GITHUB_ZIP = (
    "https://github.com/pratikkayal/PlantDoc-Dataset/archive/refs/heads/master.zip"
)
KAGGLE_PLANTVILLAGE_SLUG = "abdallahalidev/plantvillage-dataset"


def sanitize_windows_segment(name: str) -> str:
    """Replace characters disallowed in Windows filenames (?, *, :, <, >, |, \")."""
    return re.sub(r'[<>:"|?*]', "_", name).strip().rstrip(".")


def download_file_resumable(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Download URL to dest with HTTP Range resume support and streaming progress."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")
    existing_size = part_path.stat().st_size if part_path.exists() else 0

    headers = {}
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"

    print(f"[download] Fetching {url}")
    if existing_size > 0:
        print(f"[download] Resuming from {existing_size / (1024 * 1024):.1f} MB")

    with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
        if resp.status_code == 416:
            # Already fully downloaded
            part_path.rename(dest)
            return dest
        resp.raise_for_status()

        if resp.status_code == 200 and existing_size > 0:
            # Server ignored Range header; restart cleanly
            existing_size = 0
            mode = "wb"
        else:
            mode = "ab" if existing_size > 0 else "wb"

        total_hdr = resp.headers.get("Content-Length")
        total = int(total_hdr) + existing_size if total_hdr else None

        with open(part_path, mode) as f, tqdm(
            total=total,
            initial=existing_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=dest.name,
        ) as bar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))

    if dest.exists():
        dest.unlink()
    part_path.rename(dest)
    print(f"[download] Saved -> {dest}")
    return dest


def safe_extract_zip(
    zip_path: Path,
    target_dir: Path,
    path_prefix_filter: Optional[str] = None,
) -> int:
    """Safely extract zip archive preventing Zip Slip and Windows-illegal filename crashes."""
    target_dir.mkdir(parents=True, exist_ok=True)
    target_resolved = target_dir.resolve()
    extracted = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        for info in tqdm(members, desc=f"Extracting {zip_path.name}"):
            if info.is_dir():
                continue
            member_path = info.filename.replace("\\", "/")
            if path_prefix_filter and path_prefix_filter not in member_path:
                continue

            # Strip top-level repo folder and sanitize each component
            parts = [p for p in member_path.split("/") if p and p != ".."]
            if len(parts) < 2:
                continue
            # If filtering for raw/color, strip up to and including raw/color/
            if path_prefix_filter and path_prefix_filter in member_path:
                rel_after = member_path.split(path_prefix_filter, 1)[1].lstrip("/")
                rel_parts = [sanitize_windows_segment(p) for p in rel_after.split("/") if p and p != ".."]
            else:
                rel_parts = [sanitize_windows_segment(p) for p in parts[1:]]

            if not rel_parts:
                continue
            out_path = (target_dir.joinpath(*rel_parts)).resolve()
            # Prevent path traversal / Zip Slip
            if not str(out_path).startswith(str(target_resolved)):
                raise RuntimeError(f"Unsafe path in archive rejected: {info.filename}")

            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.exists() and out_path.stat().st_size == info.file_size:
                extracted += 1
                continue
            with zf.open(info, "r") as src, open(out_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted += 1

    print(f"[extract] Extracted {extracted} files into {target_dir}")
    return extracted


def _has_kaggle_credentials() -> bool:
    if os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"):
        return True
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    return kaggle_json.exists()


def download_plantvillage(source: str = "auto", force: bool = False) -> Path:
    """Download PlantVillage RGB color dataset into datasets/raw/plantvillage."""
    dest_dir = RAW_DATASETS_DIR / "plantvillage"
    if dest_dir.exists() and any(dest_dir.iterdir()) and not force:
        class_dirs = [d for d in dest_dir.iterdir() if d.is_dir()]
        if len(class_dirs) >= 10:
            print(f"[plantvillage] Already present at {dest_dir} ({len(class_dirs)} class dirs). Skipping.")
            return dest_dir

    use_kaggle = source == "kaggle" or (source == "auto" and _has_kaggle_credentials() and shutil.which("kaggle"))
    if use_kaggle:
        if not _has_kaggle_credentials():
            print(
                "[error] Kaggle credentials not found.\n"
                "Configure ~/.kaggle/kaggle.json or set KAGGLE_USERNAME and KAGGLE_KEY environment variables.\n"
                "Never commit credentials to Git. Falling back instructions: use --source github."
            )
            sys.exit(2)
        zip_dir = DOWNLOADS_DIR / "kaggle_pv"
        zip_dir.mkdir(parents=True, exist_ok=True)
        cmd = ["kaggle", "datasets", "download", "-d", KAGGLE_PLANTVILLAGE_SLUG, "-p", str(zip_dir)]
        print(f"[kaggle] Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        zips = list(zip_dir.glob("*.zip"))
        if not zips:
            raise FileNotFoundError("Kaggle download completed but no .zip archive was found.")
        safe_extract_zip(zips[0], dest_dir, path_prefix_filter="color/")
        return dest_dir

    # Default credential-free GitHub mirror (spMohanty/PlantVillage-Dataset)
    zip_path = DOWNLOADS_DIR / "PlantVillage-Dataset-master.zip"
    if not zip_path.exists() or force:
        download_file_resumable(PLANTVILLAGE_GITHUB_ZIP, zip_path)
    else:
        print(f"[plantvillage] Using cached archive {zip_path}")

    safe_extract_zip(zip_path, dest_dir, path_prefix_filter="raw/color/")
    return dest_dir


def download_plantdoc(force: bool = False) -> Path:
    """Download PlantDoc field-condition dataset into datasets/raw/plantdoc."""
    dest_dir = RAW_DATASETS_DIR / "plantdoc"
    if dest_dir.exists() and (dest_dir / "test").exists() and not force:
        print(f"[plantdoc] Already present at {dest_dir}. Skipping.")
        return dest_dir

    zip_path = DOWNLOADS_DIR / "PlantDoc-Dataset-master.zip"
    if not zip_path.exists() or force:
        download_file_resumable(PLANTDOC_GITHUB_ZIP, zip_path)
    else:
        print(f"[plantdoc] Using cached archive {zip_path}")

    safe_extract_zip(zip_path, dest_dir)
    return dest_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PlantVillage and PlantDoc datasets.")
    parser.add_argument(
        "--dataset",
        choices=["plantvillage", "plantdoc", "all"],
        default="all",
        help="Which dataset(s) to download.",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "github", "kaggle"],
        default="github",
        help="PlantVillage source (github requires no credentials).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download and re-extract.")
    args = parser.parse_args()

    ensure_directories()
    if args.dataset in ("plantvillage", "all"):
        pv_dir = download_plantvillage(source=args.source, force=args.force)
        n_classes = len([d for d in pv_dir.iterdir() if d.is_dir()])
        print(f"[done] PlantVillage ready: {pv_dir} ({n_classes} classes discovered)")

    if args.dataset in ("plantdoc", "all"):
        pd_dir = download_plantdoc(force=args.force)
        print(f"[done] PlantDoc ready: {pd_dir}")


if __name__ == "__main__":
    main()
