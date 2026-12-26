"""Evaluate the federated global model on the isolated test set and compare vs centralized."""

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
    parser = argparse.ArgumentParser(description="Evaluate Federated global model and compare with centralized.")
    parser.add_argument("--model", type=str, default=str(MODELS_DIR / "floraguard_mobilenetv2_federated.keras"))
    parser.add_argument("--manifest", type=str, default=str(PROCESSED_DIR / "dataset_manifest.csv"))
    parser.add_argument("--class-names", type=str, default=str(ARTIFACTS_DIR / "class_names.json"))
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    df = pd.read_csv(args.manifest)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    class_names = json.loads(Path(args.class_names).read_text(encoding="utf-8"))

    fed_dir = ARTIFACTS_DIR / "federated_eval"
    fed_metrics = evaluate_model(
        model_path=Path(args.model),
        test_df=test_df,
        class_names=class_names,
        image_size=args.image_size,
        batch_size=args.batch_size,
        artifacts_dir=fed_dir,
    )

    # Compare against centralized metrics if available
    central_path = ARTIFACTS_DIR / "metrics.json"
    comparison = {"federated": fed_metrics, "centralized": None}
    if central_path.exists():
        central = json.loads(central_path.read_text(encoding="utf-8"))
        comparison["centralized"] = {
            "accuracy": central.get("accuracy"),
            "macro_f1": central.get("macro_f1"),
            "model_size_mb": central.get("model_size_mb"),
        }
        comparison["accuracy_gap_fed_minus_central"] = round(
            float(fed_metrics["accuracy"]) - float(central.get("accuracy", 0.0)), 5
        )

    out_path = ARTIFACTS_DIR / "centralized_vs_federated.json"
    out_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(f"[eval-fed] Comparison saved -> {out_path}\n{json.dumps(comparison, indent=2)}")


if __name__ == "__main__":
    main()
