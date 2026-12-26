"""Temperature scaling, probability calibration, NLL/ECE/Brier, and 5-tier reliability validation.

Mathematical principle:
    Given raw softmax probabilities p, convert to centered log-probabilities
    z = log(clip(p, eps, 1)), then apply a single scalar temperature T > 0:
        p_cal = softmax(z / T)

    Temperature scaling preserves argmax (top-1 accuracy unchanged) while minimizing
    Negative Log-Likelihood (NLL) on held-out calibration data. It NEVER artificially
    inflates confidence scores or forces predictions above 95%.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

CONFIDENCE_TIERS: List[Tuple[float, float, str, str]] = [
    (0.95, 1.01, "very_high", "Very high confidence"),
    (0.85, 0.95, "high", "High confidence"),
    (0.70, 0.85, "moderate", "Moderate confidence"),
    (0.50, 0.70, "low", "Low confidence"),
    (0.00, 0.50, "unreliable", "Unable to identify reliably"),
]

UNCERTAIN_MESSAGE_V2 = (
    "Unable to confidently identify the plant disease. Please upload a clearer leaf image."
)


def probs_to_log_probs(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Safely convert softmax probabilities into log-probabilities."""
    clipped = np.clip(probs.astype(np.float64), eps, 1.0)
    clipped = clipped / np.sum(clipped, axis=-1, keepdims=True)
    return np.log(clipped)


def apply_temperature_scaling(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply scalar temperature scaling to softmax probability array [..., C]."""
    t = max(float(temperature), 0.05)
    log_p = probs_to_log_probs(probs) / t
    log_p = log_p - np.max(log_p, axis=-1, keepdims=True)
    exp_p = np.exp(log_p)
    return (exp_p / np.sum(exp_p, axis=-1, keepdims=True)).astype(np.float64)


def compute_nll(probs: np.ndarray, y_true: np.ndarray, eps: float = 1e-7) -> float:
    """Mean multi-class Negative Log-Likelihood (cross-entropy)."""
    p = np.clip(probs.astype(np.float64), eps, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    chosen = p[np.arange(len(y_true)), y_true]
    return float(-np.mean(np.log(chosen)))


def compute_brier(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Multi-class Brier score."""
    num_classes = probs.shape[1]
    oh = np.eye(num_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs.astype(np.float64) - oh) ** 2, axis=1)))


def compute_ece_and_bins(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
) -> Tuple[float, List[Dict[str, float | int]]]:
    """Expected Calibration Error (ECE) and reliability diagram bin statistics."""
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = float(len(y_true))
    ece = 0.0
    bins: List[Dict[str, float | int]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_c = float(np.mean(confs[mask]))
            avg_a = float(np.mean(correct[mask]))
            ece += (cnt / n) * abs(avg_a - avg_c)
            bins.append(
                {
                    "bin_low": round(lo, 3),
                    "bin_high": round(hi, 3),
                    "count": cnt,
                    "avg_confidence": round(avg_c, 4),
                    "avg_accuracy": round(avg_a, 4),
                }
            )
    return float(ece), bins


def fit_temperature(
    cal_probs: np.ndarray,
    cal_labels: np.ndarray,
    bounds: Tuple[float, float] = (0.15, 5.0),
) -> Dict[str, object]:
    """Fit optimal scalar temperature T minimizing NLL on held-out calibration data."""
    nll_before = compute_nll(cal_probs, cal_labels)
    ece_before, bins_before = compute_ece_and_bins(cal_probs, cal_labels)
    brier_before = compute_brier(cal_probs, cal_labels)

    res = minimize_scalar(
        lambda t: compute_nll(apply_temperature_scaling(cal_probs, t), cal_labels),
        bounds=bounds,
        method="bounded",
    )
    opt_t = float(res.x)
    cal_scaled = apply_temperature_scaling(cal_probs, opt_t)

    nll_after = compute_nll(cal_scaled, cal_labels)
    ece_after, bins_after = compute_ece_and_bins(cal_scaled, cal_labels)
    brier_after = compute_brier(cal_scaled, cal_labels)

    # Guard: only adopt scaling if NLL actually improved
    if nll_after >= nll_before:
        opt_t = 1.0
        cal_scaled = cal_probs
        nll_after, ece_after, brier_after, bins_after = nll_before, ece_before, brier_before, bins_before

    return {
        "temperature": round(opt_t, 5),
        "nll_before": round(nll_before, 5),
        "nll_after": round(nll_after, 5),
        "ece_before": round(ece_before, 5),
        "ece_after": round(ece_after, 5),
        "brier_before": round(brier_before, 5),
        "brier_after": round(brier_after, 5),
        "bins_before": bins_before,
        "bins_after": bins_after,
    }


def get_confidence_tier(confidence: float) -> Dict[str, object]:
    """Map calibrated probability [0, 1] to documented 5-tier reliability classification."""
    c = float(np.clip(confidence, 0.0, 1.0))
    for lo, hi, key, label in CONFIDENCE_TIERS:
        if lo <= c < hi:
            return {
                "tier_key": key,
                "tier_label": label,
                "is_reliable": key != "unreliable",
                "requires_review": key in ("low", "unreliable"),
            }
    return {
        "tier_key": "unreliable",
        "tier_label": "Unable to identify reliably",
        "is_reliable": False,
        "requires_review": True,
    }


def evaluate_confidence_tiers(probs: np.ndarray, y_true: np.ndarray) -> List[Dict[str, object]]:
    """Empirically validate actual accuracy and coverage inside every confidence tier."""
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    total = float(len(y_true))
    results: List[Dict[str, object]] = []
    for lo, hi, key, label in CONFIDENCE_TIERS:
        mask = (confs >= lo) & (confs < hi)
        cnt = int(np.sum(mask))
        emp_acc = float(np.mean(preds[mask] == y_true[mask])) if cnt > 0 else None
        results.append(
            {
                "tier_key": key,
                "tier_label": label,
                "range_label": f"{int(lo * 100)}–{min(100, int(round(hi * 100)))}%",
                "count": cnt,
                "coverage_pct": round((cnt / total) * 100.0, 2) if total > 0 else 0.0,
                "empirical_accuracy": round(emp_acc, 5) if emp_acc is not None else None,
            }
        )
    return results
