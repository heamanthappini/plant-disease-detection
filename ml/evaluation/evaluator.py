"""Comprehensive evaluation suite on untouched test set + external PlantDoc validation."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    top_k_accuracy_score,
)
from sklearn.preprocessing import label_binarize

from ml.config import ARTIFACTS_DIR, DEFAULT_IMAGE_SIZE, ensure_directories
from ml.preprocessing.dataset_pipeline import create_tf_dataset


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> Dict[str, object]:
    """Compute Expected Calibration Error (ECE) and multi-class Brier score."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correctness = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(correctness[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
            bins.append(
                {
                    "bin_low": round(float(lo), 3),
                    "bin_high": round(float(hi), 3),
                    "count": count,
                    "avg_confidence": round(avg_conf, 4),
                    "avg_accuracy": round(avg_acc, 4),
                }
            )

    # Multi-class Brier score
    num_classes = probs.shape[1]
    one_hot = np.eye(num_classes, dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return {
        "ece": round(float(ece), 5),
        "brier_score": round(brier, 5),
        "reliability_bins": bins,
    }


def plot_training_curves(history_csv: Path, artifacts_dir: Path) -> None:
    """Generate accuracy_curve.png and loss_curve.png from actual training history CSV."""
    if not history_csv.exists():
        return
    df = pd.read_csv(history_csv)
    if df.empty or "epoch" not in df.columns:
        return

    sns.set_theme(style="whitegrid")

    # Accuracy curve
    fig, ax = plt.subplots(figsize=(9, 5))
    if "accuracy" in df.columns:
        ax.plot(df["epoch"], df["accuracy"], label="Train Accuracy", color="#16A34A", linewidth=2)
    if "val_accuracy" in df.columns:
        ax.plot(df["epoch"], df["val_accuracy"], label="Val Accuracy", color="#052E16", linewidth=2, linestyle="--")
    if "val_macro_f1" in df.columns:
        ax.plot(df["epoch"], df["val_macro_f1"], label="Val Macro F1", color="#A3E635", linewidth=2)
    ax.set_title("FloraGuard AI — Training & Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.03)
    ax.legend()
    plt.tight_layout()
    fig.savefig(artifacts_dir / "accuracy_curve.png", dpi=160)
    plt.close(fig)

    # Loss curve
    fig, ax = plt.subplots(figsize=(9, 5))
    if "loss" in df.columns:
        ax.plot(df["epoch"], df["loss"], label="Train Loss", color="#DC2626", linewidth=2)
    if "val_loss" in df.columns:
        ax.plot(df["epoch"], df["val_loss"], label="Val Loss", color="#795548", linewidth=2, linestyle="--")
    ax.set_title("FloraGuard AI — Training & Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Categorical Cross-Entropy Loss")
    ax.legend()
    plt.tight_layout()
    fig.savefig(artifacts_dir / "loss_curve.png", dpi=160)
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    output_path: Path,
    normalize: bool = True,
) -> None:
    """Save readable confusion matrix heatmap PNG."""
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        matrix = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        fmt = ".2f"
        vmax = 1.0
        title = "FloraGuard AI — Normalized Confusion Matrix (Test Split)"
    else:
        matrix = cm
        fmt = "d"
        vmax = None
        title = "FloraGuard AI — Confusion Matrix (Counts)"

    size = max(10, min(26, int(len(class_names) * 0.55)))
    fig, ax = plt.subplots(figsize=(size, size))
    short_names = [c.replace("___", " | ")[:34] for c in class_names]
    sns.heatmap(
        matrix,
        annot=len(class_names) <= 20,
        fmt=fmt,
        cmap="Greens",
        xticklabels=short_names,
        yticklabels=short_names,
        vmax=vmax,
        cbar=True,
        ax=ax,
    )
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.xticks(rotation=65, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def evaluate_model(
    model_path: Path,
    test_df: pd.DataFrame,
    class_names: List[str],
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
    artifacts_dir: Path = ARTIFACTS_DIR,
    history_csv: Optional[Path] = None,
    external_test_df: Optional[pd.DataFrame] = None,
    is_smoke_test: bool = False,
) -> Dict[str, object]:
    """Evaluate trained Keras model strictly on held-out test set and save all artifacts."""
    import tensorflow as tf

    ensure_directories()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if test_df.empty:
        raise ValueError("Test split DataFrame is empty.")

    model = tf.keras.models.load_model(str(model_path), compile=False)
    num_classes = len(class_names)
    test_ds = create_tf_dataset(
        test_df,
        num_classes=num_classes,
        image_size=image_size,
        batch_size=batch_size,
        training=False,
        label_smoothing_compat=False,
    )

    # Batched prediction & latency measurement (compiled @tf.function for fast CPU inference)
    @tf.function(reduce_retracing=True)
    def _eval_step(xb):
        return model(xb, training=False)

    probs_list: List[np.ndarray] = []
    y_true_list: List[int] = []
    t0 = time.perf_counter()
    for x_batch, y_batch in test_ds:
        batch_probs = _eval_step(x_batch).numpy()
        probs_list.append(batch_probs)
        y_true_list.extend(y_batch.numpy().tolist())
    total_infer_s = time.perf_counter() - t0

    probs = np.vstack(probs_list)
    y_true = np.asarray(y_true_list, dtype=np.int64)
    y_pred = np.argmax(probs, axis=1)

    # Core metrics
    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    labels_all = list(range(num_classes))
    k_val = min(3, num_classes)
    top3_acc = float(top_k_accuracy_score(y_true, probs, k=k_val, labels=labels_all))

    # One-vs-rest ROC-AUC (only when every class appears at least once in y_true)
    present_classes = np.unique(y_true)
    roc_auc_macro: Optional[float] = None
    if len(present_classes) == num_classes and num_classes >= 2:
        try:
            y_bin = label_binarize(y_true, classes=labels_all)
            roc_auc_macro = round(float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr")), 5)
        except Exception:
            roc_auc_macro = None

    calibration = compute_ece(probs, y_true)

    # Single-image latency warm-up + benchmark
    dummy = np.zeros((1, image_size, image_size, 3), dtype=np.float32)
    for _ in range(5):
        _ = model(dummy, training=False)
    runs = 20
    t_single = time.perf_counter()
    for _ in range(runs):
        _ = model(dummy, training=False).numpy()
    single_latency_ms = ((time.perf_counter() - t_single) / runs) * 1000.0

    # Per-class report CSV
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels_all,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).transpose()
    report_path = artifacts_dir / (
        "classification_report_smoke.csv" if is_smoke_test else "classification_report.csv"
    )
    report_df.to_csv(report_path, index_label="class_name")

    # Confusion matrix PNG
    cm = confusion_matrix(y_true, y_pred, labels=labels_all)
    cm_path = artifacts_dir / (
        "confusion_matrix_smoke.png" if is_smoke_test else "confusion_matrix.png"
    )
    plot_confusion_matrix(cm, class_names, cm_path, normalize=True)

    # Training curves
    hist_path = history_csv or (
        artifacts_dir / ("training_history_smoke.csv" if is_smoke_test else "training_history.csv")
    )
    plot_training_curves(hist_path, artifacts_dir)

    # Optional external PlantDoc field-image validation
    external_metrics = None
    if external_test_df is not None and not external_test_df.empty:
        ext_ds = create_tf_dataset(
            external_test_df,
            num_classes=num_classes,
            image_size=image_size,
            batch_size=batch_size,
            training=False,
            label_smoothing_compat=False,
        )
        ext_probs_l, ext_true_l = [], []
        for xb, yb in ext_ds:
            ext_probs_l.append(model(xb, training=False).numpy())
            ext_true_l.extend(yb.numpy().tolist())
        ext_probs = np.vstack(ext_probs_l)
        ext_true = np.asarray(ext_true_l, dtype=np.int64)
        ext_pred = np.argmax(ext_probs, axis=1)
        external_metrics = {
            "dataset": "PlantDoc (Mapped Compatible Classes)",
            "sample_count": int(len(ext_true)),
            "accuracy": round(float(accuracy_score(ext_true, ext_pred)), 5),
            "macro_f1": round(float(f1_score(ext_true, ext_pred, average="macro", zero_division=0)), 5),
            "weighted_f1": round(float(f1_score(ext_true, ext_pred, average="weighted", zero_division=0)), 5),
            "note": (
                "Field-condition generalization test across real-world backgrounds. "
                "Drop vs PlantVillage laboratory accuracy reflects domain shift."
            ),
        }

    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)
    metrics_payload = {
        "model_path": str(model_path),
        "model_size_mb": model_size_mb,
        "num_classes": num_classes,
        "image_size": image_size,
        "test_samples": int(len(y_true)),
        "accuracy": round(acc, 5),
        "macro_precision": round(macro_p, 5),
        "macro_recall": round(macro_r, 5),
        "macro_f1": round(macro_f1, 5),
        "weighted_f1": round(weighted_f1, 5),
        "top3_accuracy": round(top3_acc, 5),
        "roc_auc_ovr_macro": roc_auc_macro,
        "calibration": calibration,
        "batch_inference_seconds": round(total_infer_s, 3),
        "avg_image_latency_ms_batched": round((total_infer_s / len(y_true)) * 1000.0, 2),
        "single_image_latency_ms": round(single_latency_ms, 2),
        "external_field_validation": external_metrics,
        "is_smoke_test": bool(is_smoke_test),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "targets_met": {
            "accuracy_gt_95": acc > 0.95,
            "macro_precision_gt_95": macro_p > 0.95,
            "macro_recall_gt_95": macro_r > 0.95,
            "macro_f1_gt_95": macro_f1 > 0.95,
        },
        "confusion_matrix_top_pairs": _extract_top_confusions(cm, class_names, top_k=10),
    }
    out_json = artifacts_dir / ("metrics_smoke.json" if is_smoke_test else "metrics.json")
    out_json.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def _extract_top_confusions(cm: np.ndarray, class_names: List[str], top_k: int = 10) -> List[Dict[str, object]]:
    pairs = []
    n = cm.shape[0]
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {
                        "true_label": class_names[i],
                        "predicted_label": class_names[j],
                        "count": int(cm[i, j]),
                    }
                )
    pairs.sort(key=lambda d: d["count"], reverse=True)
    return pairs[:top_k]
