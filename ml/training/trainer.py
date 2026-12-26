"""Two-stage MobileNetV2 training pipeline with GPU/CPU fallback, resume, and logging."""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from ml.architectures.mobilenetv2 import build_comparison_model, configure_finetuning
from ml.config import (
    ARTIFACTS_DIR,
    CHECKPOINTS_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    MODELS_DIR,
    PREPROCESSING_MODE,
    PROCESSED_DIR,
    ensure_directories,
)
from ml.preprocessing.dataset_pipeline import (
    compute_balanced_class_weights,
    create_tf_dataset,
    load_manifest_splits,
)


@dataclass
class TrainingConfig:
    manifest_csv: str = str(PROCESSED_DIR / "dataset_manifest.csv")
    class_names_json: str = str(ARTIFACTS_DIR / "class_names.json")
    architecture: str = "mobilenetv2"
    image_size: int = DEFAULT_IMAGE_SIZE
    batch_size: int = DEFAULT_BATCH_SIZE
    stage1_epochs: int = 12
    stage2_epochs: int = 25
    stage1_lr: float = 1e-3
    stage2_lr: float = 3e-5
    unfreeze_layers: int = 40
    dropout_rate: float = 0.3
    l2_reg: float = 1e-4
    label_smoothing: float = 0.05
    use_class_weights: bool = True
    use_mixup: bool = False
    mixed_precision: bool = False
    seed: int = DEFAULT_SEED
    gpu_id: Optional[str] = None
    weights: Optional[str] = "imagenet"
    resume_checkpoint: Optional[str] = None
    output_model_path: str = str(MODELS_DIR / "floraguard_mobilenetv2.keras")
    run_name: str = "mobilenetv2_primary"
    max_samples_per_class: Optional[int] = None  # Smoke-test only; never for official benchmark
    is_smoke_test: bool = False


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf

    tf.random.set_seed(seed)


def configure_device(gpu_id: Optional[str] = None, mixed_precision: bool = False) -> Dict[str, object]:
    """Detect GPU devices, enable memory growth, or cleanly fall back to CPU."""
    import tensorflow as tf

    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    gpus = tf.config.list_physical_devices("GPU")
    device_type = "GPU" if gpus else "CPU"
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except Exception:
                pass
        if mixed_precision:
            try:
                tf.keras.mixed_precision.set_global_policy("mixed_float16")
            except Exception:
                pass
    return {
        "device_type": device_type,
        "gpu_count": len(gpus),
        "gpu_names": [g.name for g in gpus],
        "mixed_precision_policy": tf.keras.mixed_precision.global_policy().name,
        "tf_version": tf.__version__,
    }


def _subsample_for_smoke_test(df: pd.DataFrame, max_per_class: int, seed: int) -> pd.DataFrame:
    parts = []
    for _, grp in df.groupby("class_index"):
        parts.append(grp.sample(n=min(len(grp), max_per_class), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def _create_macro_f1_callback(val_ds, num_classes: int, stage_name: str, status_cb=None):
    """Compute genuine validation Macro F1-score at end of each epoch."""
    import tensorflow as tf
    from sklearn.metrics import f1_score

    class MacroF1Callback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            y_true = []
            y_pred = []
            for x_batch, y_batch in val_ds:
                preds = self.model.predict(x_batch, verbose=0)
                y_pred.extend(np.argmax(preds, axis=1).tolist())
                y_true.extend(np.argmax(y_batch.numpy(), axis=1).tolist())
            macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
            logs["val_macro_f1"] = macro_f1
            if status_cb:
                status_cb(
                    {
                        "stage": stage_name,
                        "epoch": int(epoch + 1),
                        "metrics": {k: float(v) for k, v in logs.items() if isinstance(v, (int, float, np.floating))},
                    }
                )

    return MacroF1Callback()


def train_mobilenetv2(
    config: TrainingConfig,
    progress_callback: Optional[Callable[[Dict[str, object]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, object]:
    """Execute full two-stage training and save checkpoints, logs, and metadata."""
    import tensorflow as tf

    ensure_directories()
    set_global_seed(config.seed)
    device_info = configure_device(config.gpu_id, config.mixed_precision)

    manifest_path = Path(config.manifest_csv)
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Dataset manifest not found at {manifest_path}. Run scripts/prepare_dataset.py first."
        )

    class_names_path = Path(config.class_names_json)
    if not class_names_path.exists():
        raise FileNotFoundError(
            f"Class mapping not found at {class_names_path}. Run scripts/prepare_dataset.py first."
        )

    with open(class_names_path, "r", encoding="utf-8") as f:
        class_names: List[str] = json.load(f)
    num_classes = len(class_names)

    train_df, val_df, _ = load_manifest_splits(manifest_path)
    if config.max_samples_per_class:
        train_df = _subsample_for_smoke_test(train_df, config.max_samples_per_class, config.seed)
        val_df = _subsample_for_smoke_test(
            val_df, max(2, config.max_samples_per_class // 2), config.seed
        )

    if len(train_df) == 0 or len(val_df) == 0:
        raise ValueError("Training or validation split is empty.")

    cache_mem = len(train_df) <= 6000
    train_ds = create_tf_dataset(
        train_df,
        num_classes=num_classes,
        image_size=config.image_size,
        batch_size=config.batch_size,
        training=True,
        seed=config.seed,
        cache_in_memory=cache_mem,
        use_mixup=config.use_mixup,
        label_smoothing_compat=True,
    )
    val_ds = create_tf_dataset(
        val_df,
        num_classes=num_classes,
        image_size=config.image_size,
        batch_size=config.batch_size,
        training=False,
        seed=config.seed,
        cache_in_memory=cache_mem,
        label_smoothing_compat=True,
    )

    class_weights = None
    if config.use_class_weights and not config.use_mixup:
        class_weights = compute_balanced_class_weights(train_df, num_classes=num_classes)

    run_ckpt_dir = CHECKPOINTS_DIR / config.run_name
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = run_ckpt_dir / "tensorboard"
    stage1_ckpt = run_ckpt_dir / "stage1_best.keras"
    stage2_ckpt = run_ckpt_dir / "stage2_best.keras"
    csv_log_path = ARTIFACTS_DIR / (
        "training_history_smoke.csv" if config.is_smoke_test else "training_history.csv"
    )

    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=config.label_smoothing)
    history_rows: List[Dict[str, object]] = []
    start_time = time.time()

    class CancelCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if cancel_check and cancel_check():
                self.model.stop_training = True

    def _emit_status(payload: Dict[str, object]) -> None:
        if progress_callback:
            progress_callback(payload)

    # Load or build model
    if config.resume_checkpoint and Path(config.resume_checkpoint).exists():
        model = tf.keras.models.load_model(config.resume_checkpoint, compile=False)
        resumed = True
    else:
        model, _ = build_comparison_model(
            arch=config.architecture,
            num_classes=num_classes,
            image_size=config.image_size,
            dropout_rate=config.dropout_rate,
            weights=config.weights,
        )
        resumed = False

    # Save model summary text
    summary_lines: List[str] = []
    model.summary(print_fn=summary_lines.append)
    summary_path = ARTIFACTS_DIR / (
        "model_summary_smoke.txt" if config.is_smoke_test else "model_summary.txt"
    )
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    def _record_history(hist, stage_name: str, epoch_offset: int) -> None:
        epochs_ran = len(hist.history.get("loss", []))
        for i in range(epochs_ran):
            row = {"epoch": epoch_offset + i + 1, "stage": stage_name}
            for k, vals in hist.history.items():
                if i < len(vals):
                    row[k] = round(float(vals[i]), 6)
            history_rows.append(row)

    # --- STAGE 1: Frozen backbone transfer learning ---
    if config.stage1_epochs > 0 and not resumed:
        optimizer1 = tf.keras.optimizers.AdamW(learning_rate=config.stage1_lr, weight_decay=1e-4)
        model.compile(
            optimizer=optimizer1,
            loss=loss_fn,
            metrics=[
                tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
                tf.keras.metrics.TopKCategoricalAccuracy(k=min(3, num_classes), name="top3_accuracy"),
            ],
        )
        callbacks1 = [
            _create_macro_f1_callback(val_ds, num_classes, "stage1", _emit_status),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(stage1_ckpt),
                monitor="val_macro_f1",
                mode="max",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-6,
                verbose=1,
            ),
            tf.keras.callbacks.TensorBoard(log_dir=str(tb_dir / "stage1")),
            CancelCallback(),
        ]
        _emit_status({"stage": "stage1", "message": "Starting Stage 1 transfer learning (frozen backbone)."})
        hist1 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=config.stage1_epochs,
            class_weight=class_weights,
            callbacks=callbacks1,
            verbose=2,
        )
        _record_history(hist1, "stage1", 0)
        if stage1_ckpt.exists():
            model = tf.keras.models.load_model(str(stage1_ckpt), compile=False)

    # --- STAGE 2: Fine-tuning upper backbone layers (keep BN frozen) ---
    epoch_offset = len(history_rows)
    if config.stage2_epochs > 0 and not (cancel_check and cancel_check()):
        trainable_layers, frozen_layers = configure_finetuning(
            model,
            unfreeze_last_n_layers=config.unfreeze_layers,
            keep_bn_frozen=True,
        )
        optimizer2 = tf.keras.optimizers.AdamW(learning_rate=config.stage2_lr, weight_decay=1e-4)
        model.compile(
            optimizer=optimizer2,
            loss=loss_fn,
            metrics=[
                tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
                tf.keras.metrics.TopKCategoricalAccuracy(k=min(3, num_classes), name="top3_accuracy"),
            ],
        )
        callbacks2 = [
            _create_macro_f1_callback(val_ds, num_classes, "stage2", _emit_status),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(stage2_ckpt),
                monitor="val_macro_f1",
                mode="max",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=7,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1,
            ),
            tf.keras.callbacks.TensorBoard(log_dir=str(tb_dir / "stage2")),
            CancelCallback(),
        ]
        _emit_status(
            {
                "stage": "stage2",
                "message": (
                    f"Starting Stage 2 fine-tuning ({trainable_layers} trainable, "
                    f"{frozen_layers} frozen backbone layers; BatchNorm frozen)."
                ),
            }
        )
        hist2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=config.stage2_epochs,
            class_weight=class_weights,
            callbacks=callbacks2,
            verbose=2,
        )
        _record_history(hist2, "stage2", epoch_offset)
        if stage2_ckpt.exists():
            model = tf.keras.models.load_model(str(stage2_ckpt), compile=False)

    # Save final selected best model
    output_path = Path(config.output_model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_path))

    # Persist real training history CSV
    hist_df = pd.DataFrame(history_rows)
    hist_df.to_csv(csv_log_path, index=False)

    elapsed_sec = round(time.time() - start_time, 2)
    metadata = {
        "model_path": str(output_path),
        "architecture": config.architecture,
        "run_name": config.run_name,
        "num_classes": num_classes,
        "image_size": config.image_size,
        "preprocessing_mode": PREPROCESSING_MODE,
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "total_epochs_completed": int(len(history_rows)),
        "duration_seconds": elapsed_sec,
        "device": device_info,
        "is_smoke_test": bool(config.is_smoke_test),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
    }
    meta_path = output_path.with_suffix(".metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
