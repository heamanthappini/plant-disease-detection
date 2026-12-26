"""Tests for FloraGuard AI ML preprocessing, splitting, FedAvg, severity, and Grad-CAM."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ml.config import parse_class_label
from ml.explainability.severity import estimate_experimental_severity
from ml.federated.fedavg import (
    apply_optional_dp_noise,
    estimate_weights_bytes,
    validate_client_weights,
    weighted_fedavg,
)
from ml.federated.partitioner import partition_dirichlet_non_iid, partition_iid
from ml.preprocessing.image_utils import (
    assess_image_quality,
    compute_phash,
    compute_softmax_entropy,
    hamming_distance_hex,
    load_rgb_image,
    preprocess_for_mobilenetv2,
)
from scripts.split_dataset import split_grouped_stratified


def _make_leaf_like_image(size=(256, 256)) -> Image.Image:
    """Create a synthetic green leaf-like RGB texture image for unit testing only."""
    rng = np.random.default_rng(7)
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :, 0] = 45
    arr[:, :, 1] = 140
    arr[:, :, 2] = 52
    # Add fine vein-like texture so image is sharp
    arr[::8, :, 1] = 185
    arr[:, ::12, 1] = 165
    noise = rng.integers(-12, 12, size=arr.shape)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_parse_class_label():
    parsed = parse_class_label("Tomato___Early_blight")
    assert parsed["crop"] == "Tomato"
    assert parsed["disease"] == "Early blight"
    assert parsed["is_healthy"] is False

    healthy = parse_class_label("Apple___healthy")
    assert healthy["crop"] == "Apple"
    assert healthy["is_healthy"] is True


def test_mobilenetv2_single_pass_normalization():
    white = Image.new("RGB", (64, 64), color=(255, 255, 255))
    black = Image.new("RGB", (64, 64), color=(0, 0, 0))
    gray = Image.new("RGB", (64, 64), color=(127, 127, 127))

    w_arr = preprocess_for_mobilenetv2(white, image_size=224)
    b_arr = preprocess_for_mobilenetv2(black, image_size=224)
    g_arr = preprocess_for_mobilenetv2(gray, image_size=224)

    assert w_arr.shape == (224, 224, 3)
    assert np.allclose(w_arr, 1.0, atol=1e-4)
    assert np.allclose(b_arr, -1.0, atol=1e-4)
    assert np.allclose(g_arr, 0.0, atol=1e-2)


def test_corrupt_image_rejected():
    with pytest.raises(ValueError):
        load_rgb_image(b"not-a-real-image-file-bytes")


def test_valid_rgb_image_bytes_roundtrip():
    img = _make_leaf_like_image()
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    loaded, meta = load_rgb_image(buf.getvalue())
    assert loaded.mode == "RGB"
    assert meta["width"] == 256
    assert meta["height"] == 256


def test_quality_assessment_flags_dark_nonleaf():
    dark = Image.new("RGB", (200, 200), color=(5, 5, 5))
    q = assess_image_quality(dark)
    assert q["is_too_dark"] is True
    assert q["likely_non_leaf"] is True
    assert len(q["warnings"]) >= 1

    leaf = _make_leaf_like_image()
    ql = assess_image_quality(leaf)
    assert ql["likely_non_leaf"] is False
    assert ql["green_ratio"] > 0.5


def test_phash_similarity():
    img1 = _make_leaf_like_image((200, 200))
    img2 = img1.copy()
    h1 = compute_phash(img1)
    h2 = compute_phash(img2)
    assert hamming_distance_hex(h1, h2) == 0


def test_softmax_entropy():
    certain = np.array([1.0, 0.0, 0.0, 0.0])
    uniform = np.array([0.25, 0.25, 0.25, 0.25])
    assert compute_softmax_entropy(certain) < 0.01
    assert np.isclose(compute_softmax_entropy(uniform), 1.0, atol=1e-4)


def test_experimental_severity_never_uses_confidence():
    healthy_res = estimate_experimental_severity(_make_leaf_like_image(), is_healthy=True)
    assert healthy_res["status"] == "experimental"
    assert healthy_res["validated_ground_truth"] is False
    assert healthy_res["estimated_affected_area_pct"] == 0.0


def test_group_stratified_split_zero_leakage():
    rows = []
    for cls_idx in range(4):
        for g in range(20):
            # Intentionally create duplicate group pairs
            for dup in range(2):
                rows.append(
                    {
                        "filepath": f"img_{cls_idx}_{g}_{dup}.jpg",
                        "label": f"Class_{cls_idx}",
                        "class_index": cls_idx,
                        "group_id": f"grp_{cls_idx}_{g}",
                    }
                )
    df = pd.DataFrame(rows)
    split_df = split_grouped_stratified(df, 0.70, 0.15, 0.15, seed=42)
    assert set(split_df["split"].unique()) == {"train", "val", "test"}
    # Zero groups span multiple splits
    assert (split_df.groupby("group_id")["split"].nunique() > 1).sum() == 0


def test_weighted_fedavg_exact_math_and_validation():
    w_global = [np.zeros((2, 2), dtype=np.float32)]
    w_c1 = [np.full((2, 2), 1.0, dtype=np.float32)]
    w_c2 = [np.full((2, 2), 5.0, dtype=np.float32)]
    # Expected weighted average: (1*10 + 5*30) / 40 = 160/40 = 4.0
    agg, stats = weighted_fedavg(w_global, [(w_c1, 10, "c1"), (w_c2, 30, "c2")])
    assert np.allclose(agg[0], 4.0)
    assert stats["total_samples"] == 40
    assert stats["sample_weights"]["c1"] == 0.25

    # Reject NaN update safely
    w_nan = [np.full((2, 2), np.nan, dtype=np.float32)]
    ok, reason = validate_client_weights(w_global, w_nan)
    assert ok is False and "non_finite" in reason

    agg2, stats2 = weighted_fedavg(w_global, [(w_c1, 10, "c1"), (w_nan, 50, "c_bad")])
    assert np.allclose(agg2[0], 1.0)
    assert len(stats2["rejected_clients"]) == 1

    # Payload byte estimation and optional DP noise
    assert estimate_weights_bytes(w_global) == 16
    noised = apply_optional_dp_noise(w_global, w_c1, clip_norm=5.0, noise_multiplier=0.1, seed=42)
    assert noised[0].shape == w_c1[0].shape
    assert np.all(np.isfinite(noised[0]))


def test_federated_partitions_iid_and_non_iid():
    df = pd.DataFrame(
        {
            "filepath": [f"f_{i}.jpg" for i in range(160)],
            "label": [f"cls_{i % 4}" for i in range(160)],
            "class_index": [i % 4 for i in range(160)],
        }
    )
    iid = partition_iid(df, num_clients=4, seed=42)
    assert sum(len(p) for p in iid.values()) == 160
    assert all(len(p) == 40 for p in iid.values())

    non_iid = partition_dirichlet_non_iid(df, num_clients=4, alpha=0.5, seed=42)
    assert sum(len(p) for p in non_iid.values()) == 160


def test_mobilenetv2_and_gradcam_integration():
    tf = pytest.importorskip("tensorflow")
    from ml.architectures.mobilenetv2 import build_mobilenetv2, configure_finetuning
    from ml.explainability.gradcam import generate_gradcam_explanation

    model, backbone = build_mobilenetv2(num_classes=4, image_size=128, weights=None, freeze_backbone=True)
    x = np.random.uniform(-1.0, 1.0, size=(2, 128, 128, 3)).astype(np.float32)
    out = model(x, training=False).numpy()
    assert out.shape == (2, 4)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-4)

    trainable, frozen = configure_finetuning(model, unfreeze_last_n_layers=20, keep_bn_frozen=True)
    assert trainable > 0 and frozen > 0
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            assert layer.trainable is False

    leaf = _make_leaf_like_image((128, 128))
    gc = generate_gradcam_explanation(model, leaf, image_size=128, alpha=0.5)
    assert gc["heatmap_png_base64"].startswith("data:image/png;base64,")
    assert gc["overlay_png_base64"].startswith("data:image/png;base64,")
    assert "disclaimer" in gc


def test_temperature_scaling_and_confidence_tiers():
    from ml.evaluation.calibration import (
        apply_temperature_scaling,
        evaluate_confidence_tiers,
        fit_temperature,
        get_confidence_tier,
    )

    # Artificially under-confident logits (mimics label smoothing)
    rng = np.random.default_rng(12)
    y = rng.integers(0, 4, size=200)
    raw = np.full((200, 4), 0.10, dtype=np.float64)
    for i, yi in enumerate(y):
        raw[i, yi] = 0.70

    cal = fit_temperature(raw, y)
    assert cal["temperature"] < 1.0  # should sharpen under-confident probabilities
    assert cal["nll_after"] <= cal["nll_before"]
    scaled = apply_temperature_scaling(raw, cal["temperature"])
    assert np.allclose(scaled.sum(axis=1), 1.0, atol=1e-6)
    # Argmax preserved
    assert np.array_equal(np.argmax(raw, axis=1), np.argmax(scaled, axis=1))

    assert get_confidence_tier(0.97)["tier_key"] == "very_high"
    assert get_confidence_tier(0.90)["tier_key"] == "high"
    assert get_confidence_tier(0.75)["tier_key"] == "moderate"
    assert get_confidence_tier(0.55)["tier_key"] == "low"
    assert get_confidence_tier(0.30)["tier_key"] == "unreliable"
    tiers = evaluate_confidence_tiers(scaled, y)
    assert len(tiers) == 5


def test_tta_views_and_ensemble_weights():
    from ml.architectures.mobilenetv2_v2 import optimize_ensemble_weights
    from ml.inference.tta import generate_tta_views, predict_with_tta

    leaf = _make_leaf_like_image((128, 128))
    views5 = generate_tta_views(leaf, include_rotations=False)
    views7 = generate_tta_views(leaf, include_rotations=True)
    assert len(views5) == 5
    assert len(views7) == 7

    def _dummy_fwd(batch):
        probs = np.tile(np.array([[0.8, 0.1, 0.1]], dtype=np.float32), (batch.shape[0], 1))
        return probs

    res = predict_with_tta(leaf, _dummy_fwd, image_size=128, include_rotations=False)
    assert res["num_views"] == 5
    assert np.isclose(res["probs"].sum(), 1.0, atol=1e-5)
    assert res["view_agreement"] == 1.0

    # Ensemble weight optimizer should favor the strictly better model
    y = np.array([0, 1, 2, 0, 1, 2])
    good = np.eye(3)[y] * 0.9 + 0.033
    weak = np.full((6, 3), 1 / 3)
    weights, _ = optimize_ensemble_weights([weak, good], y)
    assert weights[1] > weights[0]

