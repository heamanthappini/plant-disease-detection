"""Weighted Federated Averaging (FedAvg) aggregator and validation utilities."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def estimate_weights_bytes(weights: List[np.ndarray]) -> int:
    """Estimate payload size in bytes for one transmission of model parameters."""
    return int(sum(arr.nbytes for arr in weights))


def validate_client_weights(
    global_weights: List[np.ndarray],
    client_weights: List[np.ndarray],
) -> Tuple[bool, str]:
    """Verify exact layer count, parameter shapes, and finite values (no NaN/Inf)."""
    if len(client_weights) != len(global_weights):
        return False, f"layer_count_mismatch:{len(client_weights)}!={len(global_weights)}"
    for idx, (gw, cw) in enumerate(zip(global_weights, client_weights)):
        if gw.shape != cw.shape:
            return False, f"shape_mismatch_at_{idx}:{cw.shape}!={gw.shape}"
        if not np.all(np.isfinite(cw)):
            return False, f"non_finite_values_at_{idx}"
    return True, "ok"


def compute_update_l2_norm(
    global_weights: List[np.ndarray],
    client_weights: List[np.ndarray],
) -> float:
    """Compute L2 norm of parameter delta (client - global)."""
    sq_sum = 0.0
    for gw, cw in zip(global_weights, client_weights):
        diff = (cw.astype(np.float64) - gw.astype(np.float64)).ravel()
        sq_sum += float(np.dot(diff, diff))
    return float(np.sqrt(sq_sum))


def apply_optional_dp_noise(
    global_weights: List[np.ndarray],
    client_weights: List[np.ndarray],
    clip_norm: float = 5.0,
    noise_multiplier: float = 0.0,
    seed: int = 42,
) -> List[np.ndarray]:
    """Optional experimental L2-clipped Gaussian noise on client weight deltas.

    NOTE: This is an educational DP-FedAvg extension. Full formal (epsilon, delta)-DP
    accounting requires verified privacy accountants and larger client populations.
    """
    if noise_multiplier <= 0.0:
        return client_weights
    rng = np.random.default_rng(seed)
    norm = compute_update_l2_norm(global_weights, client_weights)
    scale = min(1.0, clip_norm / (norm + 1e-12))
    sigma = noise_multiplier * clip_norm
    noised: List[np.ndarray] = []
    for gw, cw in zip(global_weights, client_weights):
        delta = (cw.astype(np.float32) - gw.astype(np.float32)) * scale
        noise = rng.normal(0.0, sigma, size=delta.shape).astype(np.float32)
        noised.append(gw.astype(np.float32) + delta + noise)
    return noised


def weighted_fedavg(
    global_weights: List[np.ndarray],
    client_updates: List[Tuple[List[np.ndarray], int, str]],
) -> Tuple[List[np.ndarray], Dict[str, object]]:
    """Compute exact weighted Federated Averaging:

        W_global = sum_k (n_k * W_k) / sum_k n_k

    Skips and logs any invalid/corrupted client update rather than poisoning the global model.
    """
    valid_updates: List[Tuple[List[np.ndarray], int, str]] = []
    rejected: List[Dict[str, str]] = []

    for cw, count, cid in client_updates:
        if count <= 0:
            rejected.append({"client_id": cid, "reason": "zero_samples"})
            continue
        ok, reason = validate_client_weights(global_weights, cw)
        if not ok:
            rejected.append({"client_id": cid, "reason": reason})
            continue
        valid_updates.append((cw, count, cid))

    if not valid_updates:
        raise ValueError("No valid client updates received for FedAvg aggregation.")

    total_samples = float(sum(n for _, n, _ in valid_updates))
    agg_weights: List[np.ndarray] = []
    for layer_idx in range(len(global_weights)):
        acc = np.zeros_like(global_weights[layer_idx], dtype=np.float64)
        for cw, n_k, _ in valid_updates:
            acc += (n_k / total_samples) * cw[layer_idx].astype(np.float64)
        agg_weights.append(acc.astype(global_weights[layer_idx].dtype))

    stats = {
        "participating_clients": [cid for _, _, cid in valid_updates],
        "rejected_clients": rejected,
        "total_samples": int(total_samples),
        "sample_weights": {cid: round(n / total_samples, 4) for _, n, cid in valid_updates},
    }
    return agg_weights, stats
