"""CLI entrypoint for training FloraGuard AI MobileNetV2 (two-stage transfer learning)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import (
    ARTIFACTS_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    MODELS_DIR,
    PROCESSED_DIR,
)
from ml.training.trainer import TrainingConfig, train_mobilenetv2


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FloraGuard AI MobileNetV2 model.")
    parser.add_argument("--manifest", type=str, default=str(PROCESSED_DIR / "dataset_manifest.csv"))
    parser.add_argument("--class-names", type=str, default=str(ARTIFACTS_DIR / "class_names.json"))
    parser.add_argument("--arch", type=str, default="mobilenetv2", choices=["mobilenetv2", "efficientnetb0", "mobilenetv3small"])
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--stage1-epochs", type=int, default=12)
    parser.add_argument("--stage2-epochs", type=int, default=25)
    parser.add_argument("--stage1-lr", type=float, default=1e-3)
    parser.add_argument("--stage2-lr", type=float, default=3e-5)
    parser.add_argument("--unfreeze-layers", type=int, default=40)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--mixup", action="store_true")
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--gpu", type=str, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint .keras file to resume from.")
    parser.add_argument("--output", type=str, default=str(MODELS_DIR / "floraguard_mobilenetv2.keras"))
    parser.add_argument("--run-name", type=str, default="mobilenetv2_primary")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a lightweight pipeline verification on a tiny subset (DO NOT report as benchmark!).",
    )
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet weights (offline test only).")
    args = parser.parse_args()

    max_per_class = args.max_per_class
    stage1_epochs = args.stage1_epochs
    stage2_epochs = args.stage2_epochs
    output_path = args.output
    run_name = args.run_name
    if args.smoke_test:
        max_per_class = max_per_class or 8
        stage1_epochs = min(stage1_epochs, 2)
        stage2_epochs = min(stage2_epochs, 1)
        run_name = "mobilenetv2_smoke_test"
        if output_path == str(MODELS_DIR / "floraguard_mobilenetv2.keras"):
            output_path = str(MODELS_DIR / "floraguard_mobilenetv2_smoke.keras")
        print("[train] WARNING: Running in --smoke-test mode. Do NOT report smoke-test accuracy as benchmark accuracy.")

    cfg = TrainingConfig(
        manifest_csv=args.manifest,
        class_names_json=args.class_names,
        architecture=args.arch,
        image_size=args.image_size,
        batch_size=args.batch_size,
        stage1_epochs=stage1_epochs,
        stage2_epochs=stage2_epochs,
        stage1_lr=args.stage1_lr,
        stage2_lr=args.stage2_lr,
        unfreeze_layers=args.unfreeze_layers,
        dropout_rate=args.dropout,
        label_smoothing=args.label_smoothing,
        use_class_weights=not args.no_class_weights,
        use_mixup=args.mixup,
        mixed_precision=args.mixed_precision,
        seed=args.seed,
        gpu_id=args.gpu,
        weights=None if args.no_pretrained else "imagenet",
        resume_checkpoint=args.resume,
        output_model_path=output_path,
        run_name=run_name,
        max_samples_per_class=max_per_class,
        is_smoke_test=args.smoke_test,
    )
    meta = train_mobilenetv2(cfg)
    print(f"[train] Complete:\n{json.dumps(meta, indent=2)}")


if __name__ == "__main__":
    main()
