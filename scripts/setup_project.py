"""Unified orchestration script for FloraGuard AI pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str]) -> None:
    print(f"\n=== Running: {' '.join(cmd)} ===", flush=True)
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified setup: download, prepare, train, evaluate, export.")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--stage1-epochs", type=int, default=12)
    parser.add_argument("--stage2-epochs", type=int, default=25)
    parser.add_argument("--source", choices=["github", "kaggle", "auto"], default="github")
    args = parser.parse_args()

    py = sys.executable
    if args.download:
        _run([py, "scripts/download_datasets.py", "--source", args.source])
    if args.prepare:
        _run([py, "scripts/prepare_dataset.py", "--image-size", str(args.image_size)])
    if args.analyze or args.prepare:
        _run([py, "scripts/analyze_dataset.py"])
    if args.train:
        cmd = [
            py,
            "scripts/train_model.py",
            "--image-size",
            str(args.image_size),
            "--stage1-epochs",
            str(args.stage1_epochs),
            "--stage2-epochs",
            str(args.stage2_epochs),
        ]
        if args.smoke_test:
            cmd.append("--smoke-test")
        _run(cmd)
    if args.evaluate:
        cmd = [py, "scripts/evaluate_model.py", "--image-size", str(args.image_size)]
        if args.smoke_test:
            cmd += ["--smoke-test", "--model", "models/floraguard_mobilenetv2_smoke.keras"]
        _run(cmd)
    if args.export:
        model_path = "models/floraguard_mobilenetv2_smoke.keras" if args.smoke_test else "models/floraguard_mobilenetv2.keras"
        _run([py, "scripts/export_model.py", "--model", model_path, "--image-size", str(args.image_size)])


if __name__ == "__main__":
    main()
