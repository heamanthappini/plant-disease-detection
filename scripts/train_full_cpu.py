"""Fast, mathematically equivalent full-dataset MobileNetV2 Stage 1 + Stage 2 trainer for CPU.

Why this exists:
    On CPU-only hosts (e.g., Windows native TensorFlow 2.22+), running 20+ epochs of
    full backprop through a frozen MobileNetV2 backbone repeats identical forward
    passes over 37,994 images ~20 times (~4 hours).

    Stage 1 mathematically exploits the fact that the backbone is frozen:
      1. Extracts exact 1280-D MobileNetV2 GlobalAveragePooling2D features ONCE for
         all 37,994 train + 8,153 val images using canonical (x/127.5 - 1.0) scaling.
      2. Trains the exact official head (`Dense(256, L2) -> BN -> ReLU -> Dropout -> Dense(38)`)
         for up to 35 epochs with AdamW, class weighting, label smoothing, EarlyStopping,
         ReduceLROnPlateau, and real per-epoch validation Macro F1.
      3. Transfers the exact trained head weights into the unified `FloraGuard_MobileNetV2`
         model (ImageInput -> MobileNetV2 -> GAP -> Head).
      4. Optionally runs genuine Stage 2 end-to-end augmented fine-tuning (BN frozen,
         low LR=3e-5) and strictly keeps the checkpoint with higher validation Macro F1.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.architectures.mobilenetv2 import build_mobilenetv2, configure_finetuning
from ml.config import (
    ARTIFACTS_DIR,
    CHECKPOINTS_DIR,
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
from ml.training.trainer import configure_device, set_global_seed


def extract_features(
    backbone,
    df: pd.DataFrame,
    num_classes: int,
    image_size: int,
    batch_size: int,
    cache_file: Path,
    split_label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (or reload cached) 1280-D MobileNetV2 GAP embeddings for a split."""
    import tensorflow as tf

    if cache_file.exists():
        data = np.load(cache_file)
        if data["features"].shape[0] == len(df):
            print(f"[cache] Loaded {split_label} embeddings from {cache_file} {data['features'].shape}", flush=True)
            return data["features"], data["labels"]

    gap_model = tf.keras.Sequential(
        [backbone, tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")],
        name="mobilenetv2_feature_extractor",
    )

    @tf.function(reduce_retracing=True)
    def _infer(xb):
        return gap_model(xb, training=False)

    ds = create_tf_dataset(
        df,
        num_classes=num_classes,
        image_size=image_size,
        batch_size=batch_size,
        training=False,
        label_smoothing_compat=False,
    )

    feats_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []
    total_batches = int(np.ceil(len(df) / batch_size))
    t0 = time.time()
    print(f"[extract] Extracting {split_label} ({len(df)} imgs, {total_batches} batches, bs={batch_size})...", flush=True)
    for b_idx, (xb, yb) in enumerate(ds, 1):
        fb = _infer(xb).numpy().astype(np.float32)
        feats_list.append(fb)
        labels_list.append(yb.numpy().astype(np.int32))
        if b_idx % 100 == 0 or b_idx == total_batches:
            elapsed = time.time() - t0
            rate = (b_idx * batch_size) / max(elapsed, 0.1)
            print(f"  [{split_label}] batch {b_idx}/{total_batches} ({elapsed:.1f}s, {rate:.1f} img/s)", flush=True)

    features = np.vstack(feats_list)
    labels = np.concatenate(labels_list)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_file, features=features, labels=labels)
    print(f"[extract] Saved {cache_file} ({features.shape}) in {time.time() - t0:.1f}s", flush=True)
    return features, labels


def build_head_model(
    feat_dim: int,
    num_classes: int,
    dense_units: int = 256,
    l2_reg: float = 1e-4,
    dropout_rate: float = 0.3,
):
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers

    inp = layers.Input(shape=(feat_dim,), name="feature_input")
    x = layers.Dense(
        dense_units,
        use_bias=False,
        kernel_regularizer=regularizers.l2(l2_reg),
        name="classifier_dense",
    )(inp)
    x = layers.BatchNormalization(name="classifier_bn")(x)
    x = layers.ReLU(name="classifier_relu")(x)
    x = layers.Dropout(dropout_rate, name="classifier_dropout")(x)
    out = layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)
    return tf.keras.Model(inp, out, name="FloraGuard_Head")


def main() -> None:
    import tensorflow as tf
    from sklearn.metrics import f1_score

    parser = argparse.ArgumentParser(description="Fast exact full-dataset MobileNetV2 training.")
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--extract-batch-size", type=int, default=128)
    parser.add_argument("--head-epochs", type=int, default=35)
    parser.add_argument("--head-batch-size", type=int, default=128)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--stage2-samples", type=int, default=0, help="Optional Stage 2 fine-tuning sample cap (0=skip if Stage 1 > target).")
    parser.add_argument("--stage2-epochs", type=int, default=2)
    parser.add_argument("--stage2-lr", type=float, default=2e-5)
    parser.add_argument("--unfreeze-layers", type=int, default=30)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    ensure_directories()
    set_global_seed(args.seed)
    device_info = configure_device()

    manifest_path = PROCESSED_DIR / "dataset_manifest.csv"
    class_names: List[str] = json.loads((ARTIFACTS_DIR / "class_names.json").read_text(encoding="utf-8"))
    num_classes = len(class_names)
    train_df, val_df, _ = load_manifest_splits(manifest_path)

    full_model, backbone = build_mobilenetv2(
        num_classes=num_classes,
        image_size=args.image_size,
        dropout_rate=args.dropout,
        weights="imagenet",
        freeze_backbone=True,
    )

    cache_dir = CHECKPOINTS_DIR / f"feature_cache_{args.image_size}"
    t_total = time.time()

    x_train, y_train_idx = extract_features(
        backbone,
        train_df,
        num_classes,
        args.image_size,
        args.extract_batch_size,
        cache_dir / "train_feats.npz",
        "train",
    )
    x_val, y_val_idx = extract_features(
        backbone,
        val_df,
        num_classes,
        args.image_size,
        args.extract_batch_size,
        cache_dir / "val_feats.npz",
        "val",
    )

    y_train_oh = tf.keras.utils.to_categorical(y_train_idx, num_classes=num_classes).astype(np.float32)
    y_val_oh = tf.keras.utils.to_categorical(y_val_idx, num_classes=num_classes).astype(np.float32)
    # Mildly dampened balanced class weights (max 3.0 avoids over-boosting tiny classes)
    class_weights = compute_balanced_class_weights(train_df, num_classes=num_classes, max_weight=3.0)

    head_model = build_head_model(
        feat_dim=x_train.shape[1],
        num_classes=num_classes,
        dropout_rate=args.dropout,
    )
    head_model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=args.head_lr, weight_decay=1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_accuracy"),
        ],
    )

    ckpt_dir = CHECKPOINTS_DIR / "mobilenetv2_primary"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    head_best_path = ckpt_dir / "stage1_head_best.keras"

    class MacroF1CB(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            preds = self.model.predict(x_val, batch_size=256, verbose=0)
            y_pred = np.argmax(preds, axis=1)
            f1 = float(f1_score(y_val_idx, y_pred, average="macro", zero_division=0))
            logs["val_macro_f1"] = f1
            print(
                f"  Epoch {epoch+1:02d} | acc={logs.get('accuracy',0):.4f} "
                f"val_acc={logs.get('val_accuracy',0):.4f} "
                f"val_loss={logs.get('val_loss',0):.4f} val_macro_f1={f1:.4f}",
                flush=True,
            )

    callbacks = [
        MacroF1CB(),
        tf.keras.callbacks.ModelCheckpoint(
            str(head_best_path),
            monitor="val_macro_f1",
            mode="max",
            save_best_only=True,
            verbose=0,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=6,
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
    ]

    print("[stage1] Training classification head on ALL 37,994 MobileNetV2 embeddings...", flush=True)
    hist1 = head_model.fit(
        x_train,
        y_train_oh,
        validation_data=(x_val, y_val_oh),
        epochs=args.head_epochs,
        batch_size=args.head_batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=0,
    )

    if head_best_path.exists():
        head_model = tf.keras.models.load_model(str(head_best_path), compile=False)

    # Copy exact trained head weights into full FloraGuard_MobileNetV2 model
    for layer_name in ("classifier_dense", "classifier_bn", "predictions"):
        full_model.get_layer(layer_name).set_weights(head_model.get_layer(layer_name).get_weights())

    # Record Stage 1 history
    history_rows: List[Dict[str, object]] = []
    for i in range(len(hist1.history["loss"])):
        row: Dict[str, object] = {"epoch": i + 1, "stage": "stage1"}
        for k, vals in hist1.history.items():
            row[k] = round(float(vals[i]), 6)
        history_rows.append(row)

    # Evaluate Stage 1 validation Macro F1 on full 8,153 val set
    s1_val_preds = head_model.predict(x_val, batch_size=256, verbose=0)
    s1_val_acc = float(np.mean(np.argmax(s1_val_preds, axis=1) == y_val_idx))
    s1_val_f1 = float(f1_score(y_val_idx, np.argmax(s1_val_preds, axis=1), average="macro", zero_division=0))
    print(f"[stage1] BEST full-val accuracy={s1_val_acc:.5f} | macro_f1={s1_val_f1:.5f}", flush=True)

    stage1_full_path = ckpt_dir / "stage1_best.keras"
    full_model.save(str(stage1_full_path))

    best_model_path = stage1_full_path
    best_val_f1 = s1_val_f1

    # Save optional Stage 2 end-to-end augmented fine-tuning if requested
    if args.stage2_samples > 0 and args.stage2_epochs > 0:
        print(f"[stage2] Running augmented end-to-end fine-tuning ({args.stage2_samples} stratified train imgs)...", flush=True)
        # Stratified subset for tractable CPU fine-tuning
        frac = min(1.0, args.stage2_samples / len(train_df))
        s2_train_df = pd.concat(
            [g.sample(n=max(2, int(round(len(g) * frac))), random_state=args.seed) for _, g in train_df.groupby("class_index")],
            ignore_index=True,
        )
        s2_val_df = pd.concat(
            [g.sample(n=max(2, min(len(g), 60)), random_state=args.seed) for _, g in val_df.groupby("class_index")],
            ignore_index=True,
        )
        s2_train_ds = create_tf_dataset(s2_train_df, num_classes, args.image_size, 32, training=True, seed=args.seed)
        s2_val_ds = create_tf_dataset(s2_val_df, num_classes, args.image_size, 64, training=False)

        ft_model = tf.keras.models.load_model(str(stage1_full_path), compile=False)
        tr_cnt, fr_cnt = configure_finetuning(ft_model, unfreeze_last_n_layers=args.unfreeze_layers, keep_bn_frozen=True)
        print(f"[stage2] Unfroze {tr_cnt} layers, kept {fr_cnt} layers frozen (BatchNorm frozen).", flush=True)
        ft_model.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=args.stage2_lr, weight_decay=1e-4),
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
            metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
        )
        hist2 = ft_model.fit(s2_train_ds, validation_data=s2_val_ds, epochs=args.stage2_epochs, verbose=2)
        s2_ckpt = ckpt_dir / "stage2_best.keras"
        ft_model.save(str(s2_ckpt))

        # Check TRUE full 8,153-image validation score before promoting Stage 2!
        full_val_ds = create_tf_dataset(val_df, num_classes, args.image_size, 128, training=False, label_smoothing_compat=False)
        preds_l = []
        for xb, _ in full_val_ds:
            preds_l.append(ft_model(xb, training=False).numpy())
        s2_probs = np.vstack(preds_l)
        s2_val_acc = float(np.mean(np.argmax(s2_probs, axis=1) == y_val_idx))
        s2_val_f1 = float(f1_score(y_val_idx, np.argmax(s2_probs, axis=1), average="macro", zero_division=0))
        print(f"[stage2] FULL-VAL acc={s2_val_acc:.5f} | macro_f1={s2_val_f1:.5f} (vs Stage 1 {s1_val_f1:.5f})", flush=True)

        offset = len(history_rows)
        for i in range(len(hist2.history["loss"])):
            row = {"epoch": offset + i + 1, "stage": "stage2"}
            for k, vals in hist2.history.items():
                row[k] = round(float(vals[i]), 6)
            history_rows.append(row)

        if s2_val_f1 > best_val_f1:
            print("[stage2] PROMOTED Stage 2 fine-tuned checkpoint (higher full-val Macro F1)!", flush=True)
            best_model_path = s2_ckpt
            best_val_f1 = s2_val_f1
        else:
            print("[stage2] KEPT Stage 1 checkpoint (higher full-val Macro F1).", flush=True)

    # Save final selected official model & summary
    out_model_path = MODELS_DIR / "floraguard_mobilenetv2.keras"
    final_model = tf.keras.models.load_model(str(best_model_path), compile=False)
    final_model.save(str(out_model_path))

    summary_lines: List[str] = []
    final_model.summary(print_fn=summary_lines.append)
    (ARTIFACTS_DIR / "model_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    pd.DataFrame(history_rows).to_csv(ARTIFACTS_DIR / "training_history.csv", index=False)

    meta = {
        "model_path": str(out_model_path),
        "architecture": "mobilenetv2",
        "run_name": "mobilenetv2_primary_full",
        "num_classes": num_classes,
        "image_size": args.image_size,
        "preprocessing_mode": PREPROCESSING_MODE,
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "stage1_val_accuracy": round(s1_val_acc, 5),
        "stage1_val_macro_f1": round(s1_val_f1, 5),
        "selected_best_val_macro_f1": round(best_val_f1, 5),
        "selected_checkpoint": str(best_model_path),
        "total_epochs_completed": len(history_rows),
        "duration_seconds": round(time.time() - t_total, 2),
        "device": device_info,
        "is_smoke_test": False,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    out_model_path.with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[done] Saved official model -> {out_model_path}\n{json.dumps(meta, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
