"""Optimized dual-layer MobileNetV2 head builder and ensemble weight optimization."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

from ml.evaluation.calibration import compute_nll


def build_advanced_mobilenetv2(
    num_classes: int,
    image_size: int = 224,
    dense_units_1: int = 256,
    dense_units_2: int = 128,
    activation: str = "swish",
    dropout_1: float = 0.35,
    dropout_2: float = 0.25,
    l2_reg: float = 1e-4,
    weights: str | None = "imagenet",
    freeze_backbone: bool = True,
):
    """Build upgraded FloraGuard AI MobileNetV2 architecture:

    Input -> MobileNetV2 -> GlobalAveragePooling2D -> BatchNorm ->
    Dense(256, L2) -> BN -> Swish/ReLU -> Dropout(dropout_1) ->
    Dense(128, L2) -> BN -> Swish/ReLU -> Dropout(dropout_2) ->
    Dense(num_classes, softmax, float32).
    """
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers

    act_fn = "swish" if activation.lower() == "swish" else "relu"
    inputs = layers.Input(shape=(image_size, image_size, 3), name="image_input")
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights=weights,
        name="mobilenetv2_backbone",
    )
    backbone.trainable = not freeze_backbone

    x = backbone(inputs, training=False if freeze_backbone else None)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization(name="pool_bn")(x)

    x = layers.Dense(
        dense_units_1,
        use_bias=False,
        kernel_regularizer=regularizers.l2(l2_reg),
        name="classifier_dense_1",
    )(x)
    x = layers.BatchNormalization(name="classifier_bn_1")(x)
    x = layers.Activation(act_fn, name="classifier_act_1")(x)
    x = layers.Dropout(dropout_1, name="classifier_dropout_1")(x)

    if dense_units_2 and dense_units_2 > 0:
        x = layers.Dense(
            dense_units_2,
            use_bias=False,
            kernel_regularizer=regularizers.l2(l2_reg),
            name="classifier_dense_2",
        )(x)
        x = layers.BatchNormalization(name="classifier_bn_2")(x)
        x = layers.Activation(act_fn, name="classifier_act_2")(x)
        x = layers.Dropout(dropout_2, name="classifier_dropout_2")(x)

    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="FloraGuard_MobileNetV2_v2")
    return model, backbone


def build_advanced_head_only(
    feat_dim: int,
    num_classes: int,
    dense_units_1: int = 256,
    dense_units_2: int = 128,
    activation: str = "swish",
    dropout_1: float = 0.35,
    dropout_2: float = 0.25,
    l2_reg: float = 1e-4,
    use_pool_bn: bool = True,
):
    """Build exact standalone classification head matching `build_advanced_mobilenetv2`."""
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers

    act_fn = "swish" if activation.lower() == "swish" else "relu"
    inp = layers.Input(shape=(feat_dim,), name="feature_input")
    x = layers.BatchNormalization(name="pool_bn")(inp) if use_pool_bn else inp

    x = layers.Dense(
        dense_units_1,
        use_bias=False,
        kernel_regularizer=regularizers.l2(l2_reg),
        name="classifier_dense_1",
    )(x)
    x = layers.BatchNormalization(name="classifier_bn_1")(x)
    x = layers.Activation(act_fn, name="classifier_act_1")(x)
    x = layers.Dropout(dropout_1, name="classifier_dropout_1")(x)

    if dense_units_2 and dense_units_2 > 0:
        x = layers.Dense(
            dense_units_2,
            use_bias=False,
            kernel_regularizer=regularizers.l2(l2_reg),
            name="classifier_dense_2",
        )(x)
        x = layers.BatchNormalization(name="classifier_bn_2")(x)
        x = layers.Activation(act_fn, name="classifier_act_2")(x)
        x = layers.Dropout(dropout_2, name="classifier_dropout_2")(x)

    out = layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)
    return tf.keras.Model(inp, out, name="FloraGuard_Head_v2")


def transfer_head_weights(head_model, full_model) -> None:
    """Copy trained weights from standalone head model into unified MobileNetV2 model."""
    head_layer_names = {layer.name for layer in head_model.layers}
    for layer in full_model.layers:
        if layer.name in head_layer_names and len(layer.get_weights()) > 0:
            layer.set_weights(head_model.get_layer(layer.name).get_weights())


def optimize_ensemble_weights(
    probs_list: List[np.ndarray],
    y_true: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Find non-negative simplex weights minimizing validation NLL across ensemble members."""
    m = len(probs_list)
    if m == 1:
        return np.array([1.0], dtype=np.float64), {"nll": round(compute_nll(probs_list[0], y_true), 5)}

    init = np.ones(m, dtype=np.float64) / m

    def _loss(raw_w: np.ndarray) -> float:
        w = np.exp(raw_w - np.max(raw_w))
        w = w / np.sum(w)
        blend = np.zeros_like(probs_list[0], dtype=np.float64)
        for wi, pi in zip(w, probs_list):
            blend += wi * pi
        return compute_nll(blend, y_true)

    res = minimize(_loss, np.zeros(m, dtype=np.float64), method="Nelder-Mead", options={"maxiter": 300})
    w_opt = np.exp(res.x - np.max(res.x))
    w_opt = w_opt / np.sum(w_opt)

    blend_opt = sum(wi * pi for wi, pi in zip(w_opt, probs_list))
    acc_opt = float(np.mean(np.argmax(blend_opt, axis=1) == y_true))
    nll_opt = float(compute_nll(blend_opt, y_true))
    return w_opt, {
        "nll": round(nll_opt, 5),
        "accuracy": round(acc_opt, 5),
        "init_equal_nll": round(_loss(np.log(init)), 5),
    }
