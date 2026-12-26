"""MobileNetV2 (primary) and comparison CNN architectures for FloraGuard AI.

Input Convention:
    All builders expect float32 RGB tensors ALREADY preprocessed to the architecture's
    canonical range via preprocessing helpers (for MobileNetV2: [-1.0, 1.0] via
    `(x / 127.5) - 1.0`). Do NOT insert a duplicate Rescaling/preprocess_input layer.
"""

from __future__ import annotations

from typing import Tuple


def build_mobilenetv2(
    num_classes: int,
    image_size: int = 224,
    dropout_rate: float = 0.3,
    dense_units: int = 256,
    l2_reg: float = 1e-4,
    weights: str | None = "imagenet",
    freeze_backbone: bool = True,
):
    """Build official FloraGuard AI MobileNetV2 transfer-learning classifier.

    Architecture:
        1. Preprocessed RGB input (H, W, 3) in [-1, 1]
        2. MobileNetV2 feature extractor (ImageNet weights, include_top=False)
        3. GlobalAveragePooling2D
        4. Dense(256, kernel_regularizer=l2)
        5. BatchNormalization
        6. ReLU
        7. Dropout(0.2 - 0.4)
        8. Dense(num_classes, activation="softmax", dtype="float32")
    """
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers

    if not (0.0 <= dropout_rate <= 0.7):
        raise ValueError(f"dropout_rate must be in [0.0, 0.7], got {dropout_rate}")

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
    x = layers.Dense(
        dense_units,
        use_bias=False,
        kernel_regularizer=regularizers.l2(l2_reg),
        name="classifier_dense",
    )(x)
    x = layers.BatchNormalization(name="classifier_bn")(x)
    x = layers.ReLU(name="classifier_relu")(x)
    x = layers.Dropout(dropout_rate, name="classifier_dropout")(x)
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32",
        name="predictions",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="FloraGuard_MobileNetV2")
    return model, backbone


def configure_finetuning(
    model,
    unfreeze_last_n_layers: int = 40,
    keep_bn_frozen: bool = True,
) -> Tuple[int, int]:
    """Unfreeze the upper N layers of MobileNetV2 backbone for Stage 2 fine-tuning.

    Keeps BatchNormalization layers frozen by default to stabilize pretrained running
    statistics during low-LR adaptation.

    Returns (trainable_layer_count, frozen_layer_count).
    """
    import tensorflow as tf

    backbone = None
    for layer in model.layers:
        if "mobilenetv2" in layer.name.lower() or "backbone" in layer.name.lower():
            backbone = layer
            break

    if backbone is None or not hasattr(backbone, "layers"):
        raise ValueError("Could not locate backbone submodel inside Keras model.")

    backbone.trainable = True
    total = len(backbone.layers)
    cutoff = max(0, total - unfreeze_last_n_layers)

    trainable_count = 0
    frozen_count = 0
    for idx, layer in enumerate(backbone.layers):
        if idx < cutoff:
            layer.trainable = False
            frozen_count += 1
        elif keep_bn_frozen and isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
            frozen_count += 1
        else:
            layer.trainable = True
            trainable_count += 1

    return trainable_count, frozen_count


def find_last_conv_layer(backbone) -> str:
    """Discover the last 4D convolutional/activation layer name in a CNN backbone for Grad-CAM."""
    # Preferred layer names in MobileNetV2
    for preferred in ("out_relu", "Conv_1"):
        for layer in backbone.layers:
            if layer.name == preferred:
                return layer.name
    # Generic fallback: last layer producing a 4D feature map
    for layer in reversed(backbone.layers):
        try:
            shape = layer.output.shape
            if len(shape) == 4:
                return layer.name
        except Exception:
            continue
    raise ValueError(f"Could not find a 4D convolutional feature layer in {backbone.name}")


def build_comparison_model(
    arch: str,
    num_classes: int,
    image_size: int = 224,
    dropout_rate: float = 0.3,
    weights: str | None = "imagenet",
):
    """Build optional comparison benchmark models (EfficientNetB0 or MobileNetV3Small).

    Note: Inputs must still be normalized consistently with the selected architecture
    (EfficientNetB0 expects [0, 255] internally; we convert [-1, 1] -> [0, 255] cleanly
    only inside the comparison wrapper so benchmarks can share the same tf.data loader).
    """
    import tensorflow as tf
    from tensorflow.keras import layers

    arch_l = arch.lower()
    if arch_l == "mobilenetv2":
        return build_mobilenetv2(
            num_classes=num_classes,
            image_size=image_size,
            dropout_rate=dropout_rate,
            weights=weights,
        )

    inputs = layers.Input(shape=(image_size, image_size, 3), name="image_input")
    if arch_l == "efficientnetb0":
        # Convert [-1, 1] -> [0, 255] for EfficientNetB0's internal rescaling layer
        x_in = layers.Rescaling(scale=127.5, offset=127.5, name="to_uint8_range")(inputs)
        backbone = tf.keras.applications.EfficientNetB0(
            input_shape=(image_size, image_size, 3),
            include_top=False,
            weights=weights,
            name="efficientnetb0_backbone",
        )
    elif arch_l in ("mobilenetv3small", "mobilenetv3"):
        x_in = layers.Rescaling(scale=127.5, offset=127.5, name="to_uint8_range")(inputs)
        backbone = tf.keras.applications.MobileNetV3Small(
            input_shape=(image_size, image_size, 3),
            include_top=False,
            weights=weights,
            name="mobilenetv3_backbone",
        )
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    backbone.trainable = False
    x = backbone(x_in, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(256, use_bias=False, name="classifier_dense")(x)
    x = layers.BatchNormalization(name="classifier_bn")(x)
    x = layers.ReLU(name="classifier_relu")(x)
    x = layers.Dropout(dropout_rate, name="classifier_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32", name="predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=f"FloraGuard_{arch}")
    return model, backbone
