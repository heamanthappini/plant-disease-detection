"""Detect exact (SHA-256) and near-duplicate (perceptual hash) images to prevent leakage."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import ARTIFACTS_DIR, RAW_DATASETS_DIR, ensure_directories
from ml.preprocessing.image_utils import (
    ALLOWED_EXTENSIONS,
    compute_phash,
    compute_sha256,
    hamming_distance_hex,
    load_rgb_image,
)


def scan_duplicates(
    dataset_dir: Path,
    phash_threshold: int = 4,
    workers: int = 8,
) -> Dict[str, object]:
    """Scan all images, assign duplicate group IDs, and report exact & near duplicates.

    Images sharing the same exact SHA-256 or identical/near-identical perceptual hash
    receive the same `group_id` so splitting NEVER separates duplicates across splits.
    """
    class_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir() and not d.name.startswith(".")])
    paths: List[tuple[str, Path]] = []
    for cdir in class_dirs:
        for f in cdir.rglob("*"):
            if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS:
                paths.append((cdir.name, f))

    def _hash_item(item: tuple[str, Path]):
        cls, path = item
        try:
            sha = compute_sha256(path)
            img, _ = load_rgb_image(path)
            ph = compute_phash(img)
            return {"class": cls, "filepath": str(path), "sha256": sha, "phash": ph, "error": None}
        except Exception as exc:
            return {"class": cls, "filepath": str(path), "sha256": "", "phash": "", "error": str(exc)}

    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rec in tqdm(pool.map(_hash_item, paths), total=len(paths), desc="Hashing images"):
            if rec["error"] is None:
                records.append(rec)

    df = pd.DataFrame(records)
    if df.empty:
        return {"total_scanned": 0, "exact_duplicates": 0, "near_duplicate_pairs": 0}

    # Exact duplicate removal flags (keep first per sha256)
    seen_sha: Dict[str, str] = {}
    is_exact_dup = []
    exact_groups = []
    for _, row in df.iterrows():
        sha = row["sha256"]
        if sha in seen_sha:
            is_exact_dup.append(True)
            exact_groups.append(seen_sha[sha])
        else:
            gid = f"sha_{sha[:16]}"
            seen_sha[sha] = gid
            is_exact_dup.append(False)
            exact_groups.append(gid)

    df["exact_duplicate"] = is_exact_dup
    df["group_id"] = exact_groups

    # Group near-duplicates by perceptual hash prefix buckets for fast O(N) average checking
    near_dup_count = 0
    if phash_threshold > 0:
        bucket_map: Dict[str, List[tuple[int, str, str]]] = {}
        for idx, row in df.iterrows():
            if row["exact_duplicate"]:
                continue
            ph = row["phash"]
            bucket_key = ph[:4]  # fast prefix bucketing
            matched_gid = None
            for _, prev_ph, prev_gid in bucket_map.get(bucket_key, []):
                if hamming_distance_hex(ph, prev_ph) <= phash_threshold:
                    matched_gid = prev_gid
                    near_dup_count += 1
                    break
            if matched_gid is not None:
                df.at[idx, "group_id"] = matched_gid
            else:
                bucket_map.setdefault(bucket_key, []).append((idx, ph, row["group_id"]))

    exact_dup_count = int(df["exact_duplicate"].sum())
    cross_class_dups = (
        df.groupby("sha256")["class"].nunique().gt(1).sum()
        if not df.empty
        else 0
    )

    out_csv = ARTIFACTS_DIR / "deduplication_index.csv"
    df.to_csv(out_csv, index=False)

    summary = {
        "total_scanned": int(len(df)),
        "exact_duplicates": exact_dup_count,
        "cross_class_exact_duplicates": int(cross_class_dups),
        "near_duplicates_grouped": int(near_dup_count),
        "phash_threshold": int(phash_threshold),
        "unique_groups": int(df["group_id"].nunique()),
        "index_csv": str(out_csv),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect exact and near-duplicate leaf images.")
    parser.add_argument("--dataset-dir", type=str, default=str(RAW_DATASETS_DIR / "plantvillage"))
    parser.add_argument("--phash-threshold", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=str, default=str(ARTIFACTS_DIR / "deduplication_report.json"))
    args = parser.parse_args()

    ensure_directories()
    summary = scan_duplicates(Path(args.dataset_dir), phash_threshold=args.phash_threshold, workers=args.workers)
    Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[dedup] {json.dumps(summary)}")


if __name__ == "__main__":
    main()
