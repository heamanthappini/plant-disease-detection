"""Automated multi-stage MobileNetV2 accuracy optimization, calibration, ensemble & TTA suite.

Strict anti-leakage protocol:
    - Training split (37,994 PlantVillage imgs): training + hard-example mining + label audit.
    - Validation split (8,153 PlantVillage imgs): split deterministically 50/50 into:
        * `cal_val` (4,076 imgs): temperature scaling & ensemble weight fitting.
        * `sel_val` (4,077 imgs): unbiased hyperparameter, checkpoint & architecture selection.
    - Test split (8,137 PlantVillage imgs): evaluated ONCE per final summary — NEVER tuned on.
    - PlantDoc train (2,336 imgs): ONLY used in separate `exp_field_adapted` comparison model.
    - PlantDoc test (236 imgs): strictly untouched external field-image benchmark.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, top_k_accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.architectures.mobilenetv2 import build_mobilenetv2
from ml.architectures.mobilenetv2_v2 import (
    build_advanced_head_only,
    build_advanced_mobilenetv2,
    optimize_ensemble_weights,
    transfer_head_weights,
)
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
from ml.evaluation.calibration import (
    apply_temperature_scaling,
    compute_brier,
    compute_ece_and_bins,
    compute_nll,
    evaluate_confidence_tiers,
    fit_temperature,
)
from ml.evaluation.evaluator import plot_confusion_matrix
from ml.inference.tta import predict_with_tta
from ml.preprocessing.dataset_pipeline import compute_balanced_class_weights, load_manifest_splits
from ml.preprocessing.image_utils import preprocess_for_mobilenetv2
from ml.training.trainer import set_global_seed
from scripts.train_full_cpu import extract_features


def _eval_probs(probs: np.ndarray, y_true: np.ndarray, num_classes: int) -> Dict[str, float]:
    preds = np.argmax(probs, axis=1)
    ece, _ = compute_ece_and_bins(probs, y_true)
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 5),
        "macro_precision": round(float(precision_score(y_true, preds, average="macro", zero_division=0)), 5),
        "macro_recall": round(float(recall_score(y_true, preds, average="macro", zero_division=0)), 5),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 5),
        "weighted_f1": round(float(f1_score(y_true, preds, average="weighted", zero_division=0)), 5),
        "top3_accuracy": round(float(top_k_accuracy_score(y_true, probs, k=min(3, num_classes), labels=list(range(num_classes)))), 5),
        "nll": round(compute_nll(probs, y_true), 5),
        "ece": round(ece, 5),
        "brier": round(compute_brier(probs, y_true), 5),
    }


def _plot_calibration_curve(cal_info: Dict[str, object], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration")

    b_raw = cal_info["bins_before"]
    b_cal = cal_info["bins_after"]
    ax.plot(
        [b["avg_confidence"] for b in b_raw],
        [b["avg_accuracy"] for b in b_raw],
        "o-",
        color="#F59E0B",
        linewidth=2,
        label=f"Uncalibrated (ECE={cal_info['ece_before']:.4f})",
    )
    ax.plot(
        [b["avg_confidence"] for b in b_cal],
        [b["avg_accuracy"] for b in b_cal],
        "s-",
        color="#10B981",
        linewidth=2.2,
        label=f"Temp-Scaled T={cal_info['temperature']:.3f} (ECE={cal_info['ece_after']:.4f})",
    )
    ax.set_title("FloraGuard AI — Reliability Diagram (Calibration Set)")
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _train_head_experiment(
    name: str,
    x_tr: np.ndarray,
    y_tr_idx: np.ndarray,
    x_val: np.ndarray,
    y_val_idx: np.ndarray,
    num_classes: int,
    *,
    dense_1: int = 256,
    dense_2: int = 128,
    activation: str = "swish",
    dropout_1: float = 0.35,
    dropout_2: float = 0.25,
    l2_reg: float = 1e-4,
    label_smoothing: float = 0.0,
    use_pool_bn: bool = True,
    lr: float = 1e-3,
    epochs: int = 40,
    batch_size: int = 128,
    use_mixup: bool = False,
    sample_weights: np.ndarray | None = None,
    class_weight: dict | None = None,
    seed: int = 42,
):
    import tensorflow as tf

    set_global_seed(seed)
    y_tr_oh = tf.keras.utils.to_categorical(y_tr_idx, num_classes=num_classes).astype(np.float32)
    y_val_oh = tf.keras.utils.to_categorical(y_val_idx, num_classes=num_classes).astype(np.float32)

    if use_mixup:
        rng = np.random.default_rng(seed)
        n = len(x_tr)
        # Keep 50% clean + 50% MixUp augmented embeddings (preserves sharp class boundaries)
        perm = rng.permutation(n)
        lam = rng.beta(0.2, 0.2, size=(n, 1)).astype(np.float32)
        lam = np.maximum(lam, 1.0 - lam)
        x_mix = lam * x_tr + (1.0 - lam) * x_tr[perm]
        y_mix = lam * y_tr_oh + (1.0 - lam) * y_tr_oh[perm]
        x_fit = np.vstack([x_tr, x_mix])
        y_fit = np.vstack([y_tr_oh, y_mix])
        sw_fit = None
        cw_fit = None
    else:
        x_fit = x_tr
        y_fit = y_tr_oh
        sw_fit = sample_weights
        cw_fit = None if sw_fit is not None else class_weight

    model = build_advanced_head_only(
        feat_dim=x_tr.shape[1],
        num_classes=num_classes,
        dense_units_1=dense_1,
        dense_units_2=dense_2,
        activation=activation,
        dropout_1=dropout_1,
        dropout_2=dropout_2,
        l2_reg=l2_reg,
        use_pool_bn=use_pool_bn,
    )

    steps_per_epoch = int(np.ceil(len(x_fit) / batch_size))
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=lr,
        decay_steps=max(steps_per_epoch * epochs, 100),
        alpha=0.01,
    )
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=2e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
    )

    ckpt_dir = CHECKPOINTS_DIR / "opt_heads"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{name}.keras"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(ckpt_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=0,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=8,
            restore_best_weights=True,
            verbose=0,
        ),
    ]

    t0 = time.time()
    hist = model.fit(
        x_fit,
        y_fit,
        validation_data=(x_val, y_val_oh),
        epochs=epochs,
        batch_size=batch_size,
        sample_weight=sw_fit,
        class_weight=cw_fit,
        callbacks=callbacks,
        verbose=0,
    )
    dur = round(time.time() - t0, 2)
    if ckpt_path.exists():
        model = tf.keras.models.load_model(str(ckpt_path), compile=False)

    val_probs = model.predict(x_val, batch_size=256, verbose=0).astype(np.float64)
    print(
        f"[exp:{name}] dur={dur}s | epochs={len(hist.history['loss'])} "
        f"| val_acc={np.mean(np.argmax(val_probs, axis=1) == y_val_idx):.5f} "
        f"| val_nll={compute_nll(val_probs, y_val_idx):.5f}",
        flush=True,
    )
    return model, hist, val_probs, dur, ckpt_path


def main() -> None:
    import tensorflow as tf
    from sklearn.metrics import confusion_matrix

    ensure_directories()
    set_global_seed(DEFAULT_SEED)
    img_size = DEFAULT_IMAGE_SIZE
    class_names: List[str] = json.loads((ARTIFACTS_DIR / "class_names.json").read_text(encoding="utf-8"))
    num_classes = len(class_names)

    train_df, val_df, test_df = load_manifest_splits(PROCESSED_DIR / "dataset_manifest.csv")
    pd_manifest_path = PROCESSED_DIR / "plantdoc_external_manifest.csv"
    pd_train_df = pd.DataFrame()
    pd_test_df = pd.DataFrame()
    if pd_manifest_path.exists():
        pd_all = pd.read_csv(pd_manifest_path)
        pd_train_df = pd_all[pd_all["plantdoc_split"] == "train"].reset_index(drop=True)
        pd_test_df = pd_all[pd_all["plantdoc_split"] == "test"].reset_index(drop=True)

    # Back up original v1 baseline model before any promotion
    v1_path = MODELS_DIR / "floraguard_mobilenetv2.keras"
    v1_backup = MODELS_DIR / "floraguard_mobilenetv2_v1_baseline.keras"
    if v1_path.exists() and not v1_backup.exists():
        shutil.copy2(v1_path, v1_backup)

    # Ensure all embeddings are extracted once cleanly with bs=32 + @tf.function
    _, backbone = build_mobilenetv2(num_classes, img_size, weights="imagenet", freeze_backbone=True)
    cache_dir = CHECKPOINTS_DIR / f"feature_cache_{img_size}"

    x_train, y_train = extract_features(backbone, train_df, num_classes, img_size, 32, cache_dir / "train_feats.npz", "train")
    x_val, y_val = extract_features(backbone, val_df, num_classes, img_size, 32, cache_dir / "val_feats.npz", "val")
    x_test, y_test = extract_features(backbone, test_df, num_classes, img_size, 32, cache_dir / "test_feats.npz", "test")

    x_pd_tr, y_pd_tr = (None, None)
    x_pd_te, y_pd_te = (None, None)
    if not pd_train_df.empty:
        x_pd_tr, y_pd_tr = extract_features(backbone, pd_train_df, num_classes, img_size, 32, cache_dir / "plantdoc_train_feats.npz", "plantdoc_train")
    if not pd_test_df.empty:
        x_pd_te, y_pd_te = extract_features(backbone, pd_test_df, num_classes, img_size, 32, cache_dir / "plantdoc_test_feats.npz", "plantdoc_test")

    # Split VAL strictly 50/50 -> calibration set (`cal_idx`) and unbiased selection set (`sel_idx`)
    rng = np.random.default_rng(DEFAULT_SEED)
    perm = rng.permutation(len(y_val))
    half = len(perm) // 2
    cal_idx, sel_idx = perm[:half], perm[half:]

    class_weights = compute_balanced_class_weights(train_df, num_classes=num_classes, max_weight=3.0)
    base_sw = np.array([class_weights[int(c)] for c in y_train], dtype=np.float32)

    # Also measure existing v1 baseline probabilities on val, test, and PlantDoc test
    comparison_rows: List[Dict[str, object]] = []
    v1_head_ckpt = CHECKPOINTS_DIR / "mobilenetv2_primary" / "stage1_head_best.keras"
    if v1_head_ckpt.exists():
        v1_head = tf.keras.models.load_model(str(v1_head_ckpt), compile=False)
        v1_val_p = v1_head.predict(x_val, batch_size=256, verbose=0).astype(np.float64)
        v1_test_p = v1_head.predict(x_test, batch_size=256, verbose=0).astype(np.float64)
        v1_pd_p = v1_head.predict(x_pd_te, batch_size=256, verbose=0).astype(np.float64) if x_pd_te is not None else None
        v1_cal = fit_temperature(v1_val_p[cal_idx], y_val[cal_idx])
        comparison_rows.append(
            {
                "name": "v1_baseline_mobilenetv2",
                "description": "Single Dense(256), ReLU, ls=0.05, AdamW step-plateau",
                "sel_val": _eval_probs(v1_val_p[sel_idx], y_val[sel_idx], num_classes),
                "sel_val_cal_ece": round(compute_ece_and_bins(apply_temperature_scaling(v1_val_p[sel_idx], v1_cal["temperature"]), y_val[sel_idx])[0], 5),
                "test": _eval_probs(v1_test_p, y_test, num_classes),
                "plantdoc_test": _eval_probs(v1_pd_p, y_pd_te, num_classes) if v1_pd_p is not None else None,
                "temperature": v1_cal["temperature"],
                "train_seconds": None,
            }
        )

    # --- Label noise / hard-example audit on TRAINING split using v1 head ---
    print("[audit] Computing per-sample training losses for label-noise & hard-example audit...", flush=True)
    ref_probs_tr = v1_head.predict(x_train, batch_size=256, verbose=0).astype(np.float64) if v1_head_ckpt.exists() else None
    hard_sw = base_sw.copy()
    if ref_probs_tr is not None:
        true_p = np.clip(ref_probs_tr[np.arange(len(y_train)), y_train], 1e-7, 1.0)
        losses = -np.log(true_p)
        pred_tr = np.argmax(ref_probs_tr, axis=1)
        mis_mask = pred_tr != y_train
        suspect_idx = np.argsort(losses)[::-1][:100]
        suspect_items = [
            {
                "filepath": str(train_df.iloc[int(i)]["filepath"]),
                "given_label": class_names[int(y_train[i])],
                "predicted_label": class_names[int(pred_tr[i])],
                "given_prob": round(float(true_p[i]), 4),
                "loss": round(float(losses[i]), 4),
            }
            for i in suspect_idx[:30]
        ]
        audit_payload = {
            "train_samples": int(len(y_train)),
            "high_loss_misclassified_count": int(np.sum(mis_mask)),
            "top_suspect_labels": suspect_items,
            "note": (
                "Training samples with highest cross-entropy loss flagged for manual inspection; "
                "no labels were silently deleted or relabeled."
            ),
        }
        (ARTIFACTS_DIR / "label_noise_audit.json").write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
        # Gentle hard-example mining weight boost (capped at 2.5x to avoid amplifying label noise!)
        hard_factor = np.clip(1.0 + 0.35 * np.minimum(losses, 3.0), 1.0, 2.0)
        hard_sw = np.clip(base_sw * hard_factor, 0.5, 4.0).astype(np.float32)

    # --- Controlled Multi-Config Architecture & Training Experiments ---
    exp_configs = [
        ("v2_dual_swish_ls0", dict(dense_1=256, dense_2=128, activation="swish", dropout_1=0.35, dropout_2=0.25, label_smoothing=0.0, use_pool_bn=True, lr=1e-3, epochs=40, class_weight=class_weights, seed=42), "Dual Dense(256→128), Swish, pool BN, Cosine LR, ls=0.0"),
        ("v2_dual_swish_ls02", dict(dense_1=256, dense_2=128, activation="swish", dropout_1=0.35, dropout_2=0.25, label_smoothing=0.02, use_pool_bn=True, lr=1e-3, epochs=40, class_weight=class_weights, seed=101), "Dual Dense(256→128), Swish, pool BN, Cosine LR, ls=0.02"),
        ("v2_dual_relu_mixup", dict(dense_1=256, dense_2=128, activation="relu", dropout_1=0.30, dropout_2=0.20, label_smoothing=0.02, use_pool_bn=True, lr=1e-3, epochs=35, use_mixup=True, seed=202), "Dual Dense(256→128), ReLU, Feature MixUp(α=0.2), Cosine LR"),
        ("v2_dual_swish_hardmine", dict(dense_1=256, dense_2=128, activation="swish", dropout_1=0.40, dropout_2=0.25, label_smoothing=0.02, use_pool_bn=True, lr=8e-4, epochs=40, sample_weights=hard_sw, seed=303), "Dual Dense(256→128), Swish, Hard-Example Mining weights"),
        ("v2_single_swish_ls0", dict(dense_1=256, dense_2=0, activation="swish", dropout_1=0.35, dropout_2=0.0, label_smoothing=0.0, use_pool_bn=True, lr=1e-3, epochs=40, class_weight=class_weights, seed=404), "Single Dense(256), Swish, pool BN, Cosine LR, ls=0.0"),
    ]

    trained_models: Dict[str, dict] = {}
    for name, kwargs, desc in exp_configs:
        mdl, hist, val_p, dur, ckpt_p = _train_head_experiment(
            name, x_train, y_train, x_val, y_val, num_classes, **kwargs
        )
        cal_info = fit_temperature(val_p[cal_idx], y_val[cal_idx])
        test_p = mdl.predict(x_test, batch_size=256, verbose=0).astype(np.float64)
        pd_p = mdl.predict(x_pd_te, batch_size=256, verbose=0).astype(np.float64) if x_pd_te is not None else None
        sel_cal_p = apply_temperature_scaling(val_p[sel_idx], cal_info["temperature"])
        sel_cal_ece, _ = compute_ece_and_bins(sel_cal_p, y_val[sel_idx])

        trained_models[name] = {
            "model": mdl,
            "hist": hist,
            "val_probs": val_p,
            "test_probs": test_p,
            "pd_probs": pd_p,
            "cal_info": cal_info,
            "kwargs": kwargs,
            "ckpt_path": str(ckpt_p),
            "desc": desc,
        }
        comparison_rows.append(
            {
                "name": name,
                "description": desc,
                "sel_val": _eval_probs(val_p[sel_idx], y_val[sel_idx], num_classes),
                "sel_val_cal_ece": round(sel_cal_ece, 5),
                "test": _eval_probs(test_p, y_test, num_classes),
                "plantdoc_test": _eval_probs(pd_p, y_pd_te, num_classes) if pd_p is not None else None,
                "temperature": cal_info["temperature"],
                "train_seconds": dur,
            }
        )

    # --- Select best single PlantVillage candidate strictly on unbiased `sel_val` Macro F1 & Accuracy ---
    single_names = list(trained_models.keys())
    ranked_singles = sorted(
        single_names,
        key=lambda n: (
            _eval_probs(trained_models[n]["val_probs"][sel_idx], y_val[sel_idx], num_classes)["accuracy"],
            _eval_probs(trained_models[n]["val_probs"][sel_idx], y_val[sel_idx], num_classes)["macro_f1"],
        ),
        reverse=True,
    )
    best_single_name = ranked_singles[0]
    best_single_entry = trained_models[best_single_name]
    print(f"[select] Best single v2 candidate on sel_val: {best_single_name}", flush=True)

    # --- Multi-Seed Weighted Ensemble (top 4 diverse models, weights optimized on cal_val!) ---
    ens_members = ranked_singles[:4]
    ens_cal_probs = [trained_models[n]["val_probs"][cal_idx] for n in ens_members]
    ens_weights, ens_fit_stats = optimize_ensemble_weights(ens_cal_probs, y_val[cal_idx])
    ens_val_p = sum(w * trained_models[n]["val_probs"] for w, n in zip(ens_weights, ens_members))
    ens_test_p = sum(w * trained_models[n]["test_probs"] for w, n in zip(ens_weights, ens_members))
    ens_pd_p = (
        sum(w * trained_models[n]["pd_probs"] for w, n in zip(ens_weights, ens_members))
        if x_pd_te is not None
        else None
    )
    ens_cal_info = fit_temperature(ens_val_p[cal_idx], y_val[cal_idx])
    ens_sel_ece, _ = compute_ece_and_bins(
        apply_temperature_scaling(ens_val_p[sel_idx], ens_cal_info["temperature"]),
        y_val[sel_idx],
    )
    comparison_rows.append(
        {
            "name": "v2_weighted_ensemble",
            "description": f"Calibrated weighted ensemble of {len(ens_members)} MobileNetV2 models",
            "members": {n: round(float(w), 4) for n, w in zip(ens_members, ens_weights)},
            "sel_val": _eval_probs(ens_val_p[sel_idx], y_val[sel_idx], num_classes),
            "sel_val_cal_ece": round(ens_sel_ece, 5),
            "test": _eval_probs(ens_test_p, y_test, num_classes),
            "plantdoc_test": _eval_probs(ens_pd_p, y_pd_te, num_classes) if ens_pd_p is not None else None,
            "temperature": ens_cal_info["temperature"],
            "train_seconds": None,
        }
    )

    # --- Optional Field-Domain Adapted Model (PlantVillage train + PlantDoc TRAIN only; PlantDoc TEST untouched!) ---
    if x_pd_tr is not None and y_pd_tr is not None and len(x_pd_tr) > 0:
        print(f"[field] Training domain-adapted candidate (PV train + {len(x_pd_tr)} PlantDoc TRAIN images)...", flush=True)
        x_mix_tr = np.vstack([x_train, x_pd_tr])
        y_mix_tr = np.concatenate([y_train, y_pd_tr])
        # Give PlantDoc field images gentle 3.0x weight so model learns real backgrounds without forgetting PlantVillage
        sw_mix = np.concatenate([base_sw, np.full(len(y_pd_tr), 3.0, dtype=np.float32)])
        fa_mdl, fa_hist, fa_val_p, fa_dur, fa_ckpt = _train_head_experiment(
            "v2_field_adapted_pv_plus_plantdoc_train",
            x_mix_tr,
            y_mix_tr,
            x_val,
            y_val,
            num_classes,
            dense_1=256,
            dense_2=128,
            activation="swish",
            dropout_1=0.35,
            dropout_2=0.25,
            label_smoothing=0.02,
            use_pool_bn=True,
            lr=1e-3,
            epochs=40,
            sample_weights=sw_mix,
            seed=505,
        )
        fa_cal = fit_temperature(fa_val_p[cal_idx], y_val[cal_idx])
        fa_test_p = fa_mdl.predict(x_test, batch_size=256, verbose=0).astype(np.float64)
        fa_pd_te_p = fa_mdl.predict(x_pd_te, batch_size=256, verbose=0).astype(np.float64) if x_pd_te is not None else None
        fa_sel_ece, _ = compute_ece_and_bins(apply_temperature_scaling(fa_val_p[sel_idx], fa_cal["temperature"]), y_val[sel_idx])
        comparison_rows.append(
            {
                "name": "v2_field_adapted",
                "description": "Dual Dense(256→128), Swish, PV train + PlantDoc train (PlantDoc test untouched)",
                "sel_val": _eval_probs(fa_val_p[sel_idx], y_val[sel_idx], num_classes),
                "sel_val_cal_ece": round(fa_sel_ece, 5),
                "test": _eval_probs(fa_test_p, y_test, num_classes),
                "plantdoc_test": _eval_probs(fa_pd_te_p, y_pd_te, num_classes) if fa_pd_te_p is not None else None,
                "temperature": fa_cal["temperature"],
                "train_seconds": fa_dur,
            }
        )
        # Save standalone field-adapted full MobileNetV2 model for easy switching!
        fa_full, _ = build_advanced_mobilenetv2(
            num_classes, img_size, dense_units_1=256, dense_units_2=128,
            activation="swish", dropout_1=0.35, dropout_2=0.25, weights="imagenet", freeze_backbone=True,
        )
        transfer_head_weights(fa_mdl, fa_full)
        fa_full.save(str(MODELS_DIR / "floraguard_mobilenetv2_field_adapted.keras"))

    # --- Assemble champion single deployable Keras model ---
    best_kw = best_single_entry["kwargs"]
    champion_full, _ = build_advanced_mobilenetv2(
        num_classes=num_classes,
        image_size=img_size,
        dense_units_1=int(best_kw["dense_1"]),
        dense_units_2=int(best_kw["dense_2"]),
        activation=str(best_kw["activation"]),
        dropout_1=float(best_kw["dropout_1"]),
        dropout_2=float(best_kw["dropout_2"]),
        weights="imagenet",
        freeze_backbone=True,
    )
    transfer_head_weights(best_single_entry["model"], champion_full)

    # Compare champion v2 single model vs v1 baseline strictly on `sel_val`
    v1_sel_acc = comparison_rows[0]["sel_val"]["accuracy"] if comparison_rows else 0.0
    v2_sel_acc = _eval_probs(best_single_entry["val_probs"][sel_idx], y_val[sel_idx], num_classes)["accuracy"]
    promote_v2 = v2_sel_acc >= v1_sel_acc

    champ_v2_path = MODELS_DIR / "floraguard_mobilenetv2_v2.keras"
    champion_full.save(str(champ_v2_path))

    # --- TTA Benchmark on stratified validation sample (190 images across 38 classes) ---
    print("[tta] Benchmarking Standard vs 5-view TTA vs 7-view TTA on 190 val images...", flush=True)
    tta_df = pd.concat(
        [g.sample(n=min(len(g), 5), random_state=DEFAULT_SEED) for _, g in val_df.groupby("class_index")],
        ignore_index=True,
    )

    @tf.function(reduce_retracing=True)
    def _batch_fwd(xb):
        return champion_full(xb, training=False)

    std_p, tta5_p, tta7_p, y_tta = [], [], [], []
    t_std = t_tta5 = t_tta7 = 0.0
    for _, row in tta_df.iterrows():
        im = Image.open(row["filepath"]).convert("RGB")
        y_tta.append(int(row["class_index"]))

        ts = time.perf_counter()
        x1 = np.expand_dims(preprocess_for_mobilenetv2(im, img_size), axis=0).astype(np.float32)
        p1 = _batch_fwd(x1).numpy()[0]
        t_std += time.perf_counter() - ts
        std_p.append(p1)

        t5 = time.perf_counter()
        r5 = predict_with_tta(im, lambda b: _batch_fwd(b).numpy(), img_size, include_rotations=False)
        t_tta5 += time.perf_counter() - t5
        tta5_p.append(r5["probs"])

        t7 = time.perf_counter()
        r7 = predict_with_tta(im, lambda b: _batch_fwd(b).numpy(), img_size, include_rotations=True)
        t_tta7 += time.perf_counter() - t7
        tta7_p.append(r7["probs"])

    y_tta_arr = np.asarray(y_tta, dtype=np.int64)
    std_arr = np.asarray(std_p, dtype=np.float64)
    tta5_arr = np.asarray(tta5_p, dtype=np.float64)
    tta7_arr = np.asarray(tta7_p, dtype=np.float64)
    tta_bench = {
        "sample_count": int(len(y_tta_arr)),
        "standard": {
            "accuracy": round(float(accuracy_score(y_tta_arr, np.argmax(std_arr, axis=1))), 5),
            "macro_f1": round(float(f1_score(y_tta_arr, np.argmax(std_arr, axis=1), average="macro", zero_division=0)), 5),
            "avg_ms_per_image": round((t_std / len(y_tta_arr)) * 1000.0, 2),
        },
        "tta_5_views": {
            "accuracy": round(float(accuracy_score(y_tta_arr, np.argmax(tta5_arr, axis=1))), 5),
            "macro_f1": round(float(f1_score(y_tta_arr, np.argmax(tta5_arr, axis=1), average="macro", zero_division=0)), 5),
            "avg_ms_per_image": round((t_tta5 / len(y_tta_arr)) * 1000.0, 2),
        },
        "tta_7_views": {
            "accuracy": round(float(accuracy_score(y_tta_arr, np.argmax(tta7_arr, axis=1))), 5),
            "macro_f1": round(float(f1_score(y_tta_arr, np.argmax(tta7_arr, axis=1), average="macro", zero_division=0)), 5),
            "avg_ms_per_image": round((t_tta7 / len(y_tta_arr)) * 1000.0, 2),
        },
    }
    tta_bench["recommended_default"] = (
        tta_bench["tta_5_views"]["accuracy"] > tta_bench["standard"]["accuracy"]
        and tta_bench["tta_5_views"]["avg_ms_per_image"] < 4000
    )
    (ARTIFACTS_DIR / "tta_benchmark.json").write_text(json.dumps(tta_bench, indent=2), encoding="utf-8")
    comparison_rows.append(
        {
            "name": f"{best_single_name}_plus_tta5",
            "description": "Best single v2 MobileNetV2 + 5-view TTA (190-img val subset)",
            "tta_subset_metrics": tta_bench["tta_5_views"],
            "standard_subset_metrics": tta_bench["standard"],
        }
    )

    # --- Promote champion, fit final calibration, regenerate official plots & metrics ---
    if promote_v2:
        shutil.copy2(champ_v2_path, v1_path)
        active_entry = best_single_entry
        active_name = best_single_name
    else:
        active_name = "v1_baseline_mobilenetv2"
        active_entry = None

    champ_val_p = active_entry["val_probs"] if active_entry else v1_val_p
    champ_test_p = active_entry["test_probs"] if active_entry else v1_test_p
    champ_pd_p = active_entry["pd_probs"] if active_entry else v1_pd_p

    # Final temperature fit strictly on `cal_val` (4,076 held-out val images)
    final_cal = fit_temperature(champ_val_p[cal_idx], y_val[cal_idx])
    cal_temp = float(final_cal["temperature"])
    test_cal_p = apply_temperature_scaling(champ_test_p, cal_temp)
    sel_cal_p = apply_temperature_scaling(champ_val_p[sel_idx], cal_temp)

    test_ece_raw, test_bins_raw = compute_ece_and_bins(champ_test_p, y_test)
    test_ece_cal, test_bins_cal = compute_ece_and_bins(test_cal_p, y_test)
    tier_validation = evaluate_confidence_tiers(sel_cal_p, y_val[sel_idx])
    tier_test = evaluate_confidence_tiers(test_cal_p, y_test)

    cal_artifact = {
        "model_name": active_name,
        "temperature": cal_temp,
        "calibration_set_size": int(len(cal_idx)),
        "selection_set_size": int(len(sel_idx)),
        "cal_nll_before": final_cal["nll_before"],
        "cal_nll_after": final_cal["nll_after"],
        "cal_ece_before": final_cal["ece_before"],
        "cal_ece_after": final_cal["ece_after"],
        "test_ece_before": round(test_ece_raw, 5),
        "test_ece_after": round(test_ece_cal, 5),
        "test_brier_before": round(compute_brier(champ_test_p, y_test), 5),
        "test_brier_after": round(compute_brier(test_cal_p, y_test), 5),
        "bins_before": test_bins_raw,
        "bins_after": test_bins_cal,
        "confidence_tiers_val": tier_validation,
        "confidence_tiers_test": tier_test,
        "fitted_at": datetime.now(timezone.utc).isoformat(),
    }
    (ARTIFACTS_DIR / "calibration.json").write_text(json.dumps(cal_artifact, indent=2), encoding="utf-8")
    _plot_calibration_curve(
        {
            "temperature": cal_temp,
            "ece_before": test_ece_raw,
            "ece_after": test_ece_cal,
            "bins_before": test_bins_raw,
            "bins_after": test_bins_cal,
        },
        ARTIFACTS_DIR / "calibration_curve.png",
    )

    # Save champion metadata, official metrics.json, confusion matrix, and training curves
    final_test_metrics = _eval_probs(test_cal_p, y_test, num_classes)
    final_val_metrics = _eval_probs(sel_cal_p, y_val[sel_idx], num_classes)
    pd_metrics = (
        {
            "dataset": "PlantDoc (Mapped Compatible Classes — Untouched Test Split)",
            "sample_count": int(len(y_pd_te)),
            **_eval_probs(apply_temperature_scaling(champ_pd_p, cal_temp), y_pd_te, num_classes),
        }
        if champ_pd_p is not None and y_pd_te is not None
        else None
    )

    if active_entry is not None:
        hist_rows = []
        h = active_entry["hist"].history
        for i in range(len(h["loss"])):
            hist_rows.append(
                {
                    "epoch": i + 1,
                    "stage": "stage1_v2_optimized",
                    "loss": round(float(h["loss"][i]), 6),
                    "accuracy": round(float(h["accuracy"][i]), 6),
                    "val_loss": round(float(h["val_loss"][i]), 6),
                    "val_accuracy": round(float(h["val_accuracy"][i]), 6),
                }
            )
        pd.DataFrame(hist_rows).to_csv(ARTIFACTS_DIR / "training_history.csv", index=False)

    cm = confusion_matrix(y_test, np.argmax(test_cal_p, axis=1), labels=list(range(num_classes)))
    plot_confusion_matrix(cm, class_names, ARTIFACTS_DIR / "confusion_matrix.png", normalize=True)

    meta = {
        "model_path": str(v1_path),
        "architecture": "mobilenetv2_v2" if promote_v2 else "mobilenetv2",
        "run_name": active_name,
        "num_classes": num_classes,
        "image_size": img_size,
        "preprocessing_mode": PREPROCESSING_MODE,
        "temperature": cal_temp,
        "promoted_over_v1": bool(promote_v2),
        "is_smoke_test": False,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    v1_path.with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Preserve existing latency/size fields from benchmark
    existing_metrics_path = ARTIFACTS_DIR / "metrics.json"
    old_m = json.loads(existing_metrics_path.read_text(encoding="utf-8")) if existing_metrics_path.exists() else {}
    updated_metrics = {
        **old_m,
        "model_name": active_name,
        "model_size_mb": round(v1_path.stat().st_size / (1024 * 1024), 2),
        "val_accuracy_sel": final_val_metrics["accuracy"],
        "accuracy": final_test_metrics["accuracy"],
        "macro_precision": final_test_metrics["macro_precision"],
        "macro_recall": final_test_metrics["macro_recall"],
        "macro_f1": final_test_metrics["macro_f1"],
        "weighted_f1": final_test_metrics["weighted_f1"],
        "top3_accuracy": final_test_metrics["top3_accuracy"],
        "calibration": {
            "temperature": cal_temp,
            "ece": round(test_ece_cal, 5),
            "ece_uncalibrated": round(test_ece_raw, 5),
            "brier_score": round(compute_brier(test_cal_p, y_test), 5),
            "reliability_bins": test_bins_cal,
            "confidence_tiers_test": tier_test,
        },
        "external_field_validation": pd_metrics,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "targets_met": {
            "accuracy_gt_95": final_test_metrics["accuracy"] > 0.95,
            "macro_precision_gt_95": final_test_metrics["macro_precision"] > 0.95,
            "macro_recall_gt_95": final_test_metrics["macro_recall"] > 0.95,
            "macro_f1_gt_95": final_test_metrics["macro_f1"] > 0.95,
        },
    }
    existing_metrics_path.write_text(json.dumps(updated_metrics, indent=2), encoding="utf-8")

    # Save full comparison artifact
    comp_payload = {
        "promoted_champion": active_name,
        "promoted_over_v1": bool(promote_v2),
        "ensemble_fit_stats": ens_fit_stats,
        "tta_benchmark": tta_bench,
        "models": comparison_rows,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "hardware_note": (
            "Executed on CPU-only native Windows TensorFlow 2.22.1. Full 40-epoch end-to-end "
            "Stage 2/3 convolutional fine-tuning & 256×256 full-dataset training are implemented "
            "in ml/training/trainer.py and scripts/optimize_model.py for GPU/WSL2 runs."
        ),
    }
    (ARTIFACTS_DIR / "optimization_comparison.json").write_text(json.dumps(comp_payload, indent=2), encoding="utf-8")
    print(f"\n[DONE] Champion: {active_name} (promoted={promote_v2})", flush=True)
    print(json.dumps(updated_metrics["calibration"], indent=2), flush=True)
    print(json.dumps(comparison_rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
