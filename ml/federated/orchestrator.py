"""Federated Learning simulation orchestrator (MobileNetV2 + Weighted FedAvg).

Default report-aligned configuration:
- 4 simulated agricultural clients
- 10 communication rounds
- Progressive MobileNetV2 fine-tuning after Round 5 (BN kept frozen)
- Weighted FedAvg using actual client sample counts
- Global validation split isolated; held-out test set kept untouched

Privacy note:
    Local simulation runs all clients on the same machine for research/demo.
    Keeping raw images local reduces direct exposure, but model weight updates
    can still leak information via gradient inversion or membership inference
    without secure aggregation or calibrated differential privacy.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ml.architectures.mobilenetv2 import build_mobilenetv2, configure_finetuning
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
from ml.federated.fedavg import (
    apply_optional_dp_noise,
    compute_update_l2_norm,
    estimate_weights_bytes,
    weighted_fedavg,
)
from ml.federated.partitioner import (
    partition_dirichlet_non_iid,
    partition_iid,
    save_federated_partitions,
)
from ml.preprocessing.dataset_pipeline import create_tf_dataset, load_manifest_splits
from ml.training.trainer import configure_device, set_global_seed


@dataclass
class FederatedConfig:
    manifest_csv: str = str(PROCESSED_DIR / "dataset_manifest.csv")
    class_names_json: str = str(ARTIFACTS_DIR / "class_names.json")
    num_clients: int = 4
    num_rounds: int = 10
    local_epochs: int = 2
    batch_size: int = 32
    image_size: int = DEFAULT_IMAGE_SIZE
    learning_rate: float = 1e-3
    finetune_lr: float = 5e-5
    finetune_after_round: int = 5
    unfreeze_layers: int = 30
    partition_strategy: str = "iid"  # "iid" or "non_iid"
    dirichlet_alpha: float = 0.5
    dropout_rate: float = 0.3
    dropout_probability: float = 0.0  # simulated client dropout rate [0, 0.5]
    dp_noise_multiplier: float = 0.0  # optional experimental DP noise
    seed: int = DEFAULT_SEED
    weights: Optional[str] = "imagenet"
    resume_from_round: int = 0
    max_samples_per_class: Optional[int] = None
    is_smoke_test: bool = False
    output_model_path: str = str(MODELS_DIR / "floraguard_mobilenetv2_federated.keras")


PRIVACY_DISCLAIMER = (
    "This module executes a LOCAL multi-client federated learning simulation on a single "
    "machine — not a production distributed deployment. While raw images remain inside "
    "each simulated client partition, raw model updates can still leak information without "
    "cryptographic secure aggregation and formally accounted differential privacy."
)


def _subsample(df: pd.DataFrame, max_per_class: int, seed: int) -> pd.DataFrame:
    return pd.concat(
        [g.sample(n=min(len(g), max_per_class), random_state=seed) for _, g in df.groupby("class_index")],
        ignore_index=True,
    )


def run_federated_training(
    config: FederatedConfig,
    progress_callback: Optional[Callable[[Dict[str, object]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, object]:
    """Run multi-client Weighted FedAvg training with round checkpointing & recovery."""
    import tensorflow as tf

    ensure_directories()
    set_global_seed(config.seed)
    device_info = configure_device()
    rng = random.Random(config.seed)

    manifest_path = Path(config.manifest_csv)
    class_names_path = Path(config.class_names_json)
    if not manifest_path.exists() or not class_names_path.exists():
        raise FileNotFoundError("Prepared dataset manifest or class_names.json not found.")

    class_names: List[str] = json.loads(class_names_path.read_text(encoding="utf-8"))
    num_classes = len(class_names)

    train_df, val_df, _ = load_manifest_splits(manifest_path)
    if config.max_samples_per_class:
        train_df = _subsample(train_df, config.max_samples_per_class, config.seed)
        val_df = _subsample(val_df, max(2, config.max_samples_per_class // 2), config.seed)

    # Partition ONLY the training split
    if config.partition_strategy.lower() == "non_iid":
        partitions = partition_dirichlet_non_iid(
            train_df,
            num_clients=config.num_clients,
            alpha=config.dirichlet_alpha,
            seed=config.seed,
        )
    else:
        partitions = partition_iid(train_df, num_clients=config.num_clients, seed=config.seed)

    fed_part_dir = FEDERATED_DIR / ("smoke" if config.is_smoke_test else "default")
    part_summary = save_federated_partitions(
        partitions,
        fed_part_dir,
        strategy=config.partition_strategy,
        alpha=config.dirichlet_alpha if config.partition_strategy == "non_iid" else None,
    )

    val_ds = create_tf_dataset(
        val_df,
        num_classes=num_classes,
        image_size=config.image_size,
        batch_size=config.batch_size,
        training=False,
        cache_in_memory=len(val_df) <= 3000,
    )

    ckpt_dir = CHECKPOINTS_DIR / ("federated_smoke" if config.is_smoke_test else "federated")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_json_path = ARTIFACTS_DIR / (
        "federated_metrics_smoke.json" if config.is_smoke_test else "federated_metrics.json"
    )

    # Initialize or resume global model
    global_model, _ = build_mobilenetv2(
        num_classes=num_classes,
        image_size=config.image_size,
        dropout_rate=config.dropout_rate,
        weights=config.weights,
        freeze_backbone=True,
    )
    rounds_history: List[Dict[str, object]] = []
    start_round = 1
    total_comm_bytes = 0

    if config.resume_from_round > 0:
        resume_ckpt = ckpt_dir / f"global_round_{config.resume_from_round}.keras"
        if resume_ckpt.exists():
            global_model = tf.keras.models.load_model(str(resume_ckpt), compile=False)
            start_round = config.resume_from_round + 1
            if state_json_path.exists():
                prev = json.loads(state_json_path.read_text(encoding="utf-8"))
                rounds_history = prev.get("rounds", [])[: config.resume_from_round]
                total_comm_bytes = int(prev.get("total_communication_bytes", 0))

    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05)
    t_start = time.time()
    best_val_acc = -1.0
    best_round = 0
    best_ckpt = ckpt_dir / "global_best.keras"

    def _emit(payload: Dict[str, object]) -> None:
        if progress_callback:
            progress_callback(payload)

    for rnd in range(start_round, config.num_rounds + 1):
        if cancel_check and cancel_check():
            break

        r_start = time.time()
        is_finetune_phase = rnd > config.finetune_after_round
        if is_finetune_phase:
            configure_finetuning(
                global_model,
                unfreeze_last_n_layers=config.unfreeze_layers,
                keep_bn_frozen=True,
            )
            current_lr = config.finetune_lr
        else:
            current_lr = config.learning_rate

        global_weights = global_model.get_weights()
        model_bytes = estimate_weights_bytes(global_weights)

        # Simulate optional client dropout (always keep at least 1 client active)
        participating_ids = list(range(config.num_clients))
        dropped_ids: List[int] = []
        if config.dropout_probability > 0 and config.num_clients > 1:
            kept = []
            for cid in participating_ids:
                if rng.random() >= config.dropout_probability:
                    kept.append(cid)
                else:
                    dropped_ids.append(cid)
            if not kept:
                kept.append(dropped_ids.pop(0))
            participating_ids = kept

        _emit(
            {
                "event": "round_start",
                "round": rnd,
                "total_rounds": config.num_rounds,
                "phase": "fine_tuning" if is_finetune_phase else "head_training",
                "learning_rate": current_lr,
                "participating_clients": [f"client_{c + 1}" for c in participating_ids],
                "dropped_clients": [f"client_{c + 1}" for c in dropped_ids],
            }
        )

        client_updates: List[Tuple[List[np.ndarray], int, str]] = []
        client_metrics: List[Dict[str, object]] = []
        round_comm_bytes = 0

        # Build reusable local worker model with identical architecture & parameter ordering
        local_model, _ = build_mobilenetv2(
            num_classes=num_classes,
            image_size=config.image_size,
            dropout_rate=config.dropout_rate,
            weights=None,
            freeze_backbone=not is_finetune_phase,
        )
        if is_finetune_phase:
            configure_finetuning(
                local_model,
                unfreeze_last_n_layers=config.unfreeze_layers,
                keep_bn_frozen=True,
            )

        for cid in participating_ids:
            client_name = f"client_{cid + 1}"
            client_df = partitions[cid]
            n_samples = len(client_df)
            if n_samples == 0:
                continue

            # Transmit global model -> client
            round_comm_bytes += model_bytes
            local_model.set_weights([w.copy() for w in global_weights])
            local_model.compile(
                optimizer=tf.keras.optimizers.AdamW(learning_rate=current_lr, weight_decay=1e-4),
                loss=loss_fn,
                metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
            )

            _emit({"event": "client_training", "round": rnd, "client_id": client_name, "samples": n_samples})

            c_ds = create_tf_dataset(
                client_df,
                num_classes=num_classes,
                image_size=config.image_size,
                batch_size=config.batch_size,
                training=True,
                seed=config.seed + rnd * 10 + cid,
            )
            c_t0 = time.time()
            hist = local_model.fit(c_ds, epochs=config.local_epochs, verbose=0)
            c_dur = round(time.time() - c_t0, 2)

            updated_weights = local_model.get_weights()
            if config.dp_noise_multiplier > 0:
                updated_weights = apply_optional_dp_noise(
                    global_weights,
                    updated_weights,
                    noise_multiplier=config.dp_noise_multiplier,
                    seed=config.seed + rnd * 100 + cid,
                )

            update_norm = compute_update_l2_norm(global_weights, updated_weights)
            # Transmit client weights -> server
            round_comm_bytes += model_bytes

            # Optional local evaluation on global validation set for dashboard visibility
            val_loss_c, val_acc_c = local_model.evaluate(val_ds, verbose=0)
            train_acc_c = float(hist.history["accuracy"][-1])
            train_loss_c = float(hist.history["loss"][-1])

            client_updates.append((updated_weights, n_samples, client_name))
            c_stat = {
                "client_id": client_name,
                "sample_count": int(n_samples),
                "local_train_accuracy": round(train_acc_c, 5),
                "local_train_loss": round(train_loss_c, 5),
                "val_accuracy": round(float(val_acc_c), 5),
                "val_loss": round(float(val_loss_c), 5),
                "update_l2_norm": round(update_norm, 4),
                "duration_seconds": c_dur,
                "status": "completed",
            }
            client_metrics.append(c_stat)
            _emit({"event": "client_done", "round": rnd, **c_stat})

        # Weighted FedAvg aggregation
        _emit({"event": "aggregating", "round": rnd})
        new_global_weights, agg_stats = weighted_fedavg(global_weights, client_updates)
        global_model.set_weights(new_global_weights)

        global_model.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=current_lr),
            loss=loss_fn,
            metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
        )
        g_loss, g_acc = global_model.evaluate(val_ds, verbose=0)
        r_dur = round(time.time() - r_start, 2)
        total_comm_bytes += round_comm_bytes

        # Save per-round checkpoint for restart/recovery
        global_model.save(str(ckpt_dir / f"global_round_{rnd}.keras"))
        if float(g_acc) >= best_val_acc:
            best_val_acc = float(g_acc)
            best_round = rnd
            global_model.save(str(best_ckpt))

        round_record = {
            "round": rnd,
            "phase": "fine_tuning" if is_finetune_phase else "head_training",
            "learning_rate": current_lr,
            "global_val_accuracy": round(float(g_acc), 5),
            "global_val_loss": round(float(g_loss), 5),
            "communication_mb": round(round_comm_bytes / (1024 * 1024), 2),
            "duration_seconds": r_dur,
            "dropped_clients": [f"client_{c + 1}" for c in dropped_ids],
            "aggregation": agg_stats,
            "clients": client_metrics,
        }
        rounds_history.append(round_record)
        _emit({"event": "round_complete", **round_record})

        # Persist progressive state JSON after each round
        payload = {
            "mode": "local_simulation",
            "privacy_disclaimer": PRIVACY_DISCLAIMER,
            "is_smoke_test": bool(config.is_smoke_test),
            "num_clients": config.num_clients,
            "num_rounds_planned": config.num_rounds,
            "rounds_completed": len(rounds_history),
            "partition": part_summary,
            "best_round": best_round,
            "best_val_accuracy": round(best_val_acc, 5),
            "total_communication_bytes": int(total_comm_bytes),
            "total_communication_mb": round(total_comm_bytes / (1024 * 1024), 2),
            "duration_seconds": round(time.time() - t_start, 2),
            "device": device_info,
            "config": asdict(config),
            "rounds": rounds_history,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        state_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Save best global model to configured output path
    out_path = Path(config.output_model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if best_ckpt.exists():
        best_model = tf.keras.models.load_model(str(best_ckpt), compile=False)
        best_model.save(str(out_path))
    else:
        global_model.save(str(out_path))

    final_payload = json.loads(state_json_path.read_text(encoding="utf-8")) if state_json_path.exists() else {}
    return final_payload
