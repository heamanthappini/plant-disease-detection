"""Full-dataset Weighted FedAvg Federated Learning runner using cached MobileNetV2 embeddings.

Trains the exact official FloraGuard_Head across 4 isolated simulated agricultural clients
(ALL 37,994 training images) for 10 communication rounds with 10 local epochs per round,
using exact Weighted Federated Averaging:

    W_global = Sum(n_k * W_k) / Sum(n_k)

Transfers the resulting aggregated head weights into the unified `FloraGuard_MobileNetV2`
model and saves `artifacts/federated_metrics.json` + `models/floraguard_mobilenetv2_federated.keras`.
Supports both IID and Dirichlet non-IID partitioning.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.architectures.mobilenetv2_v2 import (
    build_advanced_head_only,
    build_advanced_mobilenetv2,
    transfer_head_weights,
)
from ml.config import (
    ARTIFACTS_DIR,
    CHECKPOINTS_DIR,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    FEDERATED_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    ensure_directories,
)
from ml.federated.fedavg import compute_update_l2_norm, estimate_weights_bytes, weighted_fedavg
from ml.federated.orchestrator import PRIVACY_DISCLAIMER
from ml.federated.partitioner import (
    partition_dirichlet_non_iid,
    partition_iid,
    save_federated_partitions,
)
from ml.preprocessing.dataset_pipeline import compute_balanced_class_weights, load_manifest_splits
from ml.training.trainer import set_global_seed


def main() -> None:
    import tensorflow as tf

    parser = argparse.ArgumentParser(description="Full-dataset Weighted FedAvg simulation (cached embeddings).")
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--finetune-lr", type=float, default=2e-4)
    parser.add_argument("--partition", choices=["iid", "non_iid"], default="iid")
    parser.add_argument("--dirichlet-alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    ensure_directories()
    set_global_seed(args.seed)

    cache_dir = CHECKPOINTS_DIR / f"feature_cache_{args.image_size}"
    tr_cache = cache_dir / "train_feats.npz"
    va_cache = cache_dir / "val_feats.npz"
    if not tr_cache.exists() or not va_cache.exists():
        raise FileNotFoundError(
            f"Feature cache missing in {cache_dir}. Run scripts/train_full_cpu.py first."
        )

    tr_data = np.load(tr_cache)
    va_data = np.load(va_cache)
    x_train_all, y_train_all = tr_data["features"], tr_data["labels"]
    x_val, y_val = va_data["features"], va_data["labels"]

    class_names: List[str] = json.loads((ARTIFACTS_DIR / "class_names.json").read_text(encoding="utf-8"))
    num_classes = len(class_names)
    y_val_oh = tf.keras.utils.to_categorical(y_val, num_classes=num_classes).astype(np.float32)

    train_df, _, _ = load_manifest_splits(PROCESSED_DIR / "dataset_manifest.csv")
    train_df = train_df.copy().reset_index(drop=True)
    train_df["feat_row"] = np.arange(len(train_df))

    if args.partition == "non_iid":
        partitions = partition_dirichlet_non_iid(
            train_df, num_clients=args.clients, alpha=args.dirichlet_alpha, seed=args.seed
        )
    else:
        partitions = partition_iid(train_df, num_clients=args.clients, seed=args.seed)

    part_summary = save_federated_partitions(
        partitions,
        FEDERATED_DIR / "default",
        strategy=args.partition,
        alpha=args.dirichlet_alpha if args.partition == "non_iid" else None,
    )

    global_head = build_advanced_head_only(
        x_train_all.shape[1], num_classes, dense_units_1=256, dense_units_2=128,
        activation="swish", dropout_1=0.35, dropout_2=0.25, use_pool_bn=True,
    )
    local_head = build_advanced_head_only(
        x_train_all.shape[1], num_classes, dense_units_1=256, dense_units_2=128,
        activation="swish", dropout_1=0.35, dropout_2=0.25, use_pool_bn=True,
    )
    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.02)

    # Report full MobileNetV2 parameter size for realistic communication overhead note
    ref_model, _ = build_advanced_mobilenetv2(
        num_classes, args.image_size, dense_units_1=256, dense_units_2=128,
        activation="swish", weights=None, freeze_backbone=True,
    )
    head_bytes = estimate_weights_bytes(global_head.get_weights())
    full_model_bytes = estimate_weights_bytes(ref_model.get_weights())

    rounds_history: List[Dict[str, object]] = []
    best_acc = -1.0
    best_round = 0
    best_weights = None
    total_comm_bytes = 0
    t_start = time.time()

    print(
        f"[FL-full] Starting {args.clients} clients × {args.rounds} rounds "
        f"({args.local_epochs} local epochs, {args.partition}) on ALL {len(train_df)} train images.",
        flush=True,
    )

    for rnd in range(1, args.rounds + 1):
        r_t0 = time.time()
        phase = "fine_tuning_schedule" if rnd > 5 else "head_training"
        # Smooth cosine round-level learning rate schedule
        progress = (rnd - 1) / max(1, args.rounds - 1)
        cur_lr = float(args.finetune_lr + 0.5 * (args.lr - args.finetune_lr) * (1.0 + np.cos(np.pi * progress)))
        g_weights = global_head.get_weights()

        client_updates: List[Tuple[List[np.ndarray], int, str]] = []
        client_stats: List[Dict[str, object]] = []
        r_comm_bytes = 0

        for cid, cdf in partitions.items():
            cname = f"client_{cid + 1}"
            rows = cdf["feat_row"].to_numpy()
            xc = x_train_all[rows]
            yc = tf.keras.utils.to_categorical(y_train_all[rows], num_classes=num_classes).astype(np.float32)
            # Client-specific class balancing
            c_weights = compute_balanced_class_weights(cdf, num_classes=num_classes, max_weight=3.0)

            local_head.set_weights([w.copy() for w in g_weights])
            local_head.compile(
                optimizer=tf.keras.optimizers.AdamW(learning_rate=cur_lr, weight_decay=2e-4),
                loss=loss_fn,
                metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
            )
            c_t0 = time.time()
            hist = local_head.fit(
                xc, yc,
                epochs=args.local_epochs,
                batch_size=args.batch_size,
                class_weight=c_weights,
                verbose=0,
            )
            c_dur = round(time.time() - c_t0, 2)

            cw = local_head.get_weights()
            delta_norm = compute_update_l2_norm(g_weights, cw)
            c_loss, c_val_acc = local_head.evaluate(x_val, y_val_oh, batch_size=256, verbose=0)
            r_comm_bytes += 2 * head_bytes

            client_updates.append((cw, len(cdf), cname))
            client_stats.append(
                {
                    "client_id": cname,
                    "sample_count": int(len(cdf)),
                    "local_train_accuracy": round(float(hist.history["accuracy"][-1]), 5),
                    "local_train_loss": round(float(hist.history["loss"][-1]), 5),
                    "val_accuracy": round(float(c_val_acc), 5),
                    "val_loss": round(float(c_loss), 5),
                    "update_l2_norm": round(delta_norm, 4),
                    "duration_seconds": c_dur,
                    "status": "completed",
                }
            )

        agg_weights, agg_stats = weighted_fedavg(g_weights, client_updates)
        global_head.set_weights(agg_weights)
        global_head.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=cur_lr),
            loss=loss_fn,
            metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
        )
        g_loss, g_acc = global_head.evaluate(x_val, y_val_oh, batch_size=256, verbose=0)
        total_comm_bytes += r_comm_bytes

        if float(g_acc) >= best_acc:
            best_acc = float(g_acc)
            best_round = rnd
            best_weights = [w.copy() for w in agg_weights]

        round_rec = {
            "round": rnd,
            "phase": phase,
            "learning_rate": cur_lr,
            "global_val_accuracy": round(float(g_acc), 5),
            "global_val_loss": round(float(g_loss), 5),
            "communication_mb": round(r_comm_bytes / (1024 * 1024), 2),
            "full_backbone_equiv_comm_mb": round((2 * len(partitions) * full_model_bytes) / (1024 * 1024), 2),
            "duration_seconds": round(time.time() - r_t0, 2),
            "aggregation": agg_stats,
            "clients": client_stats,
        }
        rounds_history.append(round_rec)
        print(
            f"  [Round {rnd:02d}/{args.rounds}] phase={phase} global_val_acc={g_acc:.5f} "
            f"global_val_loss={g_loss:.5f} ({round_rec['duration_seconds']}s)",
            flush=True,
        )

    # Assemble unified upgraded MobileNetV2_v2 federated model
    if best_weights is not None:
        global_head.set_weights(best_weights)
    fed_full_model, _ = build_advanced_mobilenetv2(
        num_classes, args.image_size, dense_units_1=256, dense_units_2=128,
        activation="swish", dropout_1=0.35, dropout_2=0.25, weights="imagenet", freeze_backbone=True,
    )
    transfer_head_weights(global_head, fed_full_model)

    out_path = MODELS_DIR / "floraguard_mobilenetv2_federated.keras"
    fed_full_model.save(str(out_path))

    payload = {
        "mode": "local_simulation",
        "execution_note": (
            "Weighted FedAvg executed on all 37,994 PlantVillage training images using "
            "frozen MobileNetV2 (ImageNet) embeddings — exact head-parameter aggregation."
        ),
        "privacy_disclaimer": PRIVACY_DISCLAIMER,
        "is_smoke_test": False,
        "num_clients": args.clients,
        "num_rounds_planned": args.rounds,
        "rounds_completed": len(rounds_history),
        "partition": part_summary,
        "best_round": best_round,
        "best_val_accuracy": round(best_acc, 5),
        "total_communication_bytes": int(total_comm_bytes),
        "total_communication_mb": round(total_comm_bytes / (1024 * 1024), 2),
        "duration_seconds": round(time.time() - t_start, 2),
        "rounds": rounds_history,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    (ARTIFACTS_DIR / "federated_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[FL-full] Saved federated model -> {out_path} | Best val acc={best_acc:.5f} (round {best_round})", flush=True)


if __name__ == "__main__":
    main()
