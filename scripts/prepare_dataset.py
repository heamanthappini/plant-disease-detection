"""End-to-end dataset preparation: validation, dedup, class mapping, 70/15/15 split, PlantDoc mapping."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import (
    ARTIFACTS_DIR,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    PLANTDOC_TO_PLANTVILLAGE_MAP,
    PREPROCESSING_MODE,
    PROCESSED_DIR,
    RAW_DATASETS_DIR,
    SUBSET_33_EXCLUDED_CANDIDATES,
    ensure_directories,
    parse_class_label,
)
from ml.preprocessing.image_utils import ALLOWED_EXTENSIONS
from scripts.remove_duplicates import scan_duplicates
from scripts.split_dataset import split_grouped_stratified


def _prepare_plantdoc_external_manifest(
    plantdoc_dir: Path,
    class_to_idx: Dict[str, int],
) -> Dict[str, object]:
    """Map compatible PlantDoc test/train images to PlantVillage labels without merging unknowns."""
    if not plantdoc_dir.exists():
        return {"available": False, "mapped_count": 0, "unmapped_classes": []}

    rows = []
    unmapped = set()
    # Prefer untouched test folder if present; record source subfolder explicitly
    for split_name in ("test", "train"):
        sub = plantdoc_dir / split_name
        if not sub.exists():
            continue
        for cdir in sorted([d for d in sub.iterdir() if d.is_dir()]):
            key = cdir.name.lower().strip()
            mapped_pv = PLANTDOC_TO_PLANTVILLAGE_MAP.get(key)
            if not mapped_pv or mapped_pv not in class_to_idx:
                unmapped.add(cdir.name)
                continue
            for img_path in cdir.rglob("*"):
                if img_path.is_file() and img_path.suffix.lower() in ALLOWED_EXTENSIONS:
                    rows.append(
                        {
                            "filepath": str(img_path.resolve()),
                            "label": mapped_pv,
                            "class_index": class_to_idx[mapped_pv],
                            "original_plantdoc_class": cdir.name,
                            "plantdoc_split": split_name,
                        }
                    )

    ext_df = pd.DataFrame(rows)
    ext_csv = PROCESSED_DIR / "plantdoc_external_manifest.csv"
    if not ext_df.empty:
        ext_df.to_csv(ext_csv, index=False)

    return {
        "available": not ext_df.empty,
        "mapped_count": int(len(ext_df)),
        "mapped_test_count": int((ext_df["plantdoc_split"] == "test").sum()) if not ext_df.empty else 0,
        "mapped_classes": sorted(ext_df["label"].unique().tolist()) if not ext_df.empty else [],
        "unmapped_classes": sorted(unmapped),
        "manifest_csv": str(ext_csv) if not ext_df.empty else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PlantVillage (+ optional PlantDoc) manifests.")
    parser.add_argument("--dataset-dir", type=str, default=str(RAW_DATASETS_DIR / "plantvillage"))
    parser.add_argument("--plantdoc-dir", type=str, default=str(RAW_DATASETS_DIR / "plantdoc"))
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--phash-threshold", type=int, default=4)
    parser.add_argument(
        "--subset-33",
        action="store_true",
        help="Reproduce optional 33-class subset by excluding 5 documented classes.",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    ensure_directories()
    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {dataset_dir}. Run scripts/download_datasets.py first."
        )

    print(f"[prepare] Scanning & deduplicating {dataset_dir} ...")
    dedup_summary = scan_duplicates(dataset_dir, phash_threshold=args.phash_threshold, workers=args.workers)
    dedup_df = pd.read_csv(ARTIFACTS_DIR / "deduplication_index.csv")
    if dedup_df.empty:
        raise RuntimeError("No valid images found after scanning.")

    # Drop exact duplicates before splitting (preserve unique valid originals)
    clean_df = dedup_df[~dedup_df["exact_duplicate"]].copy().reset_index(drop=True)
    clean_df = clean_df.rename(columns={"class": "label"})

    # Optional documented 33-class report experiment
    if args.subset_33:
        before = len(clean_df)
        clean_df = clean_df[~clean_df["label"].isin(SUBSET_33_EXCLUDED_CANDIDATES)].reset_index(drop=True)
        print(
            f"[prepare] --subset-33 active: excluded {SUBSET_33_EXCLUDED_CANDIDATES} "
            f"({before - len(clean_df)} images dropped)."
        )

    # Authoritative sorted class mapping
    class_names: List[str] = sorted(clean_df["label"].unique().tolist())
    class_to_idx: Dict[str, int] = {name: idx for idx, name in enumerate(class_names)}
    clean_df["class_index"] = clean_df["label"].map(class_to_idx)
    clean_df["crop"] = clean_df["label"].map(lambda lbl: str(parse_class_label(lbl)["crop"]))
    clean_df["is_healthy"] = clean_df["label"].map(lambda lbl: bool(parse_class_label(lbl)["is_healthy"]))

    # Group-aware stratified 70/15/15 split BEFORE any augmentation
    split_df = split_grouped_stratified(
        clean_df,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=args.seed,
    )

    manifest_csv = PROCESSED_DIR / "dataset_manifest.csv"
    split_df.to_csv(manifest_csv, index=False)

    # Save authoritative metadata artifacts (both artifacts/ and processed/)
    class_dist = split_df["label"].value_counts().sort_index().to_dict()
    split_summary = {
        "total_unique_images": int(len(split_df)),
        "exact_duplicates_removed": int(dedup_summary["exact_duplicates"]),
        "cross_class_exact_duplicates": int(dedup_summary["cross_class_exact_duplicates"]),
        "near_duplicates_grouped": int(dedup_summary["near_duplicates_grouped"]),
        "num_classes": len(class_names),
        "subset_33_mode": bool(args.subset_33),
        "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "counts": {k: int(v) for k, v in split_df["split"].value_counts().to_dict().items()},
        "unique_groups_per_split": {
            k: int(v) for k, v in split_df.groupby("split")["group_id"].nunique().to_dict().items()
        },
        "group_leakage_count": 0,
        "seed": args.seed,
    }
    prep_config = {
        "image_size": args.image_size,
        "channels": 3,
        "color_mode": "RGB",
        "exif_transpose": True,
        "preprocessing_mode": PREPROCESSING_MODE,
        "normalization_formula": "(pixel / 127.5) - 1.0",
        "augmentation_train_only": True,
        "num_classes": len(class_names),
        "seed": args.seed,
        "dataset_source": str(dataset_dir),
    }

    plantdoc_summary = _prepare_plantdoc_external_manifest(Path(args.plantdoc_dir), class_to_idx)

    for base_dir in (ARTIFACTS_DIR, PROCESSED_DIR):
        (base_dir / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
        (base_dir / "class_distribution.json").write_text(
            json.dumps({k: int(v) for k, v in class_dist.items()}, indent=2), encoding="utf-8"
        )
        (base_dir / "split_summary.json").write_text(json.dumps(split_summary, indent=2), encoding="utf-8")
        (base_dir / "preprocessing_config.json").write_text(json.dumps(prep_config, indent=2), encoding="utf-8")

    (ARTIFACTS_DIR / "plantdoc_mapping_summary.json").write_text(
        json.dumps(plantdoc_summary, indent=2), encoding="utf-8"
    )
    print(f"[prepare] Done! {len(split_df)} unique images across {len(class_names)} classes.")
    print(f"[prepare] Splits: {split_summary['counts']}")
    print(f"[prepare] PlantDoc mapped: {plantdoc_summary['mapped_count']} images")


if __name__ == "__main__":
    main()
