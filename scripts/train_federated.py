"""CLI entrypoint for optional multi-client Federated Learning simulation (Weighted FedAvg)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import ARTIFACTS_DIR, DEFAULT_IMAGE_SIZE, DEFAULT_SEED, MODELS_DIR, PROCESSED_DIR
from ml.federated.orchestrator import FederatedConfig, run_federated_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FloraGuard AI Federated Learning simulation.")
    parser.add_argument("--manifest", type=str, default=str(PROCESSED_DIR / "dataset_manifest.csv"))
    parser.add_argument("--class-names", type=str, default=str(ARTIFACTS_DIR / "class_names.json"))
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=2, help="Local epochs per round (use 10 to reproduce detailed report).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=5e-5)
    parser.add_argument("--finetune-after-round", type=int, default=5)
    parser.add_argument("--partition", choices=["iid", "non_iid"], default="iid")
    parser.add_argument("--dirichlet-alpha", type=float, default=0.5)
    parser.add_argument("--dropout-prob", type=float, default=0.0)
    parser.add_argument("--dp-noise", type=float, default=0.0)
    parser.add_argument("--resume-round", type=int, default=0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=str, default=str(MODELS_DIR / "floraguard_mobilenetv2_federated.keras"))
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    max_per_class = 8 if args.smoke_test else None
    rounds = min(args.rounds, 2) if args.smoke_test else args.rounds
    local_epochs = 1 if args.smoke_test else args.local_epochs

    cfg = FederatedConfig(
        manifest_csv=args.manifest,
        class_names_json=args.class_names,
        num_clients=args.clients,
        num_rounds=rounds,
        local_epochs=local_epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        learning_rate=args.lr,
        finetune_lr=args.finetune_lr,
        finetune_after_round=args.finetune_after_round,
        partition_strategy=args.partition,
        dirichlet_alpha=args.dirichlet_alpha,
        dropout_probability=args.dropout_prob,
        dp_noise_multiplier=args.dp_noise,
        seed=args.seed,
        weights=None if args.no_pretrained else "imagenet",
        resume_from_round=args.resume_round,
        max_samples_per_class=max_per_class,
        is_smoke_test=args.smoke_test,
        output_model_path=args.output,
    )
    summary = run_federated_training(
        cfg,
        progress_callback=lambda ev: print(f"[FL] {json.dumps(ev)}", flush=True),
    )
    print(f"[FL] Finished. Best val accuracy: {summary.get('best_val_accuracy')} at round {summary.get('best_round')}")


if __name__ == "__main__":
    main()
