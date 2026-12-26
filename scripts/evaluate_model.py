"""Evaluate a trained FloraGuard AI model strictly on the untouched test split (+ PlantDoc)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import ARTIFACTS_DIR, DEFAULT_IMAGE_SIZE, MODELS_DIR, PROCESSED_DIR
from ml.evaluation.evaluator import evaluate_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained MobileNetV2 on held-out test set.")
    parser.add_argument("--model", type=str, default=str(MODELS_DIR / "floraguard_mobilenetv2.keras"))
    parser.add_argument("--manifest", type=str, default=str(PROCESSED_DIR / "dataset_manifest.csv"))
    parser.add_argument("--class-names", type=str, default=str(ARTIFACTS_DIR / "class_names.json"))
    parser.add_argument("--external-manifest", type=str, default=str(PROCESSED_DIR / "plantdoc_external_manifest.csv"))
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-test-per-class", type=int, default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.manifest)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if args.max_test_per_class:
        test_df = pd.concat(
            [g.sample(n=min(len(g), args.max_test_per_class), random_state=42) for _, g in test_df.groupby("class_index")],
            ignore_index=True,
        )

    class_names = json.loads(Path(args.class_names).read_text(encoding="utf-8"))
    ext_df = None
    ext_path = Path(args.external_manifest)
    if ext_path.exists():
        ext_all = pd.read_csv(ext_path)
        # Prefer untouched PlantDoc test split if available
        if "plantdoc_split" in ext_all.columns and (ext_all["plantdoc_split"] == "test").any():
            ext_df = ext_all[ext_all["plantdoc_split"] == "test"].reset_index(drop=True)
        else:
            ext_df = ext_all

    metrics = evaluate_model(
        model_path=Path(args.model),
        test_df=test_df,
        class_names=class_names,
        image_size=args.image_size,
        batch_size=args.batch_size,
        artifacts_dir=ARTIFACTS_DIR,
        external_test_df=ext_df,
        is_smoke_test=args.smoke_test,
    )
    print(f"[evaluate] Results:\n{json.dumps(metrics, indent=2)}")


if __name__ == "__main__":
    main()
