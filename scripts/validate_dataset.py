"""Validate raw datasets: discover classes, detect corrupt files, and check structure."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import ARTIFACTS_DIR, RAW_DATASETS_DIR, ensure_directories, parse_class_label
from ml.preprocessing.image_utils import ALLOWED_EXTENSIONS, verify_image_file


def validate_directory(dataset_dir: Path, workers: int = 8) -> Dict[str, object]:
    """Inspect class folders and verify every image file."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    class_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir() and not d.name.startswith(".")])
    if not class_dirs:
        raise ValueError(f"No class subdirectories found inside {dataset_dir}")

    all_tasks: List[tuple[str, Path]] = []
    for cdir in class_dirs:
        for f in cdir.rglob("*"):
            if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS:
                all_tasks.append((cdir.name, f))

    corrupt_files: List[Dict[str, str]] = []
    valid_counts: Dict[str, int] = {d.name: 0 for d in class_dirs}

    def _check(item: tuple[str, Path]):
        cls, path = item
        ok, reason = verify_image_file(path)
        return cls, path, ok, reason

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for cls, path, ok, reason in tqdm(
            pool.map(_check, all_tasks),
            total=len(all_tasks),
            desc=f"Validating {dataset_dir.name}",
        ):
            if ok:
                valid_counts[cls] += 1
            else:
                corrupt_files.append({"class": cls, "path": str(path), "reason": reason})

    crops = sorted({str(parse_class_label(c)["crop"]) for c in valid_counts})
    total_valid = sum(valid_counts.values())
    report = {
        "dataset_dir": str(dataset_dir),
        "discovered_classes": len(class_dirs),
        "discovered_crops": crops,
        "crop_count": len(crops),
        "total_candidate_files": len(all_tasks),
        "total_valid_images": total_valid,
        "corrupt_count": len(corrupt_files),
        "corrupt_files": corrupt_files[:200],
        "class_counts": dict(sorted(valid_counts.items())),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate raw plant disease dataset.")
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=str(RAW_DATASETS_DIR / "plantvillage"),
        help="Path to raw class-folder dataset directory.",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--output",
        type=str,
        default=str(ARTIFACTS_DIR / "validation_report.json"),
    )
    args = parser.parse_args()

    ensure_directories()
    report = validate_directory(Path(args.dataset_dir), workers=args.workers)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[validate] Classes: {report['discovered_classes']} | "
        f"Crops: {report['crop_count']} | "
        f"Valid: {report['total_valid_images']} | "
        f"Corrupt: {report['corrupt_count']}"
    )
    print(f"[validate] Report saved -> {out}")


if __name__ == "__main__":
    main()
