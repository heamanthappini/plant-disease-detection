"""Authentic Grad-CAM implementation using TensorFlow GradientTape on MobileNetV2."""

from __future__ import annotations

import base64
import io
from typing import Dict, Optional, Tuple

import matplotlib
import numpy as np
from PIL import Image

from ml.architectures.mobilenetv2 import find_last_conv_layer
from ml.preprocessing.image_utils import preprocess_for_mobilenetv2


def _extract_backbone_and_head(model):
    """Locate MobileNetV2 backbone submodel and downstream classifier layers cleanly.

    Executing backbone -> feature tensor -> head inside GradientTape works reliably in
    Keras 3 even when MobileNetV2 is nested as a Functional submodel.
    """
    backbone_idx = None
    for idx, layer in enumerate(model.layers):
        if "mobilenet" in layer.name.lower() or "backbone" in layer.name.lower():
            backbone_idx = idx
            break

    if backbone_idx is not None:
        backbone = model.layers[backbone_idx]
        target_name = find_last_conv_layer(backbone)
        conv_layer = backbone.get_layer(target_name)
        head_layers = model.layers[backbone_idx + 1 :]
        return backbone, conv_layer, head_layers, target_name

    # Flat (non-nested) Functional model fallback
    target_name = find_last_conv_layer(model)
    return None, model.get_layer(target_name), [], target_name


def compute_gradcam_heatmap(
    model,
    pil_image: Image.Image,
    class_index: Optional[int] = None,
    image_size: int = 224,
) -> Tuple[np.ndarray, int, float, str]:
    """Compute genuine class-specific Grad-CAM heatmap in [0, 1] float32.

    Returns (heatmap_2d [H, W], target_class_idx, class_confidence, conv_layer_name).
    """
    import tensorflow as tf

    x_np = preprocess_for_mobilenetv2(pil_image, image_size=image_size)
    x_tensor = tf.convert_to_tensor(np.expand_dims(x_np, axis=0), dtype=tf.float32)

    backbone, conv_layer, head_layers, target_name = _extract_backbone_and_head(model)

    if backbone is not None:
        # Build feature extractor from backbone input -> [target_conv_output, backbone_output]
        feat_extractor = tf.keras.Model(
            inputs=backbone.inputs,
            outputs=[conv_layer.output, backbone.output],
            name="gradcam_feature_extractor",
        )
        with tf.GradientTape() as tape:
            conv_outputs, backbone_out = feat_extractor(x_tensor, training=False)
            tape.watch(conv_outputs)
            h = backbone_out
            for layer in head_layers:
                h = layer(h, training=False)
            preds = h
            if class_index is None:
                class_index = int(tf.argmax(preds[0]).numpy())
            class_score = preds[:, class_index]

        grads = tape.gradient(class_score, conv_outputs)
        confidence = float(preds[0, class_index].numpy())
    else:
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[conv_layer.output, model.output],
            name="gradcam_flat_extractor",
        )
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(x_tensor, training=False)
            tape.watch(conv_outputs)
            if class_index is None:
                class_index = int(tf.argmax(preds[0]).numpy())
            class_score = preds[:, class_index]

        grads = tape.gradient(class_score, conv_outputs)
        confidence = float(preds[0, class_index].numpy())

    if grads is None:
        raise RuntimeError(
            f"Grad-CAM gradients were None for layer '{target_name}'. "
            "Check that the model graph connects the target convolutional layer to predictions."
        )

    # Global-average-pool gradients over spatial axes (height, width)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]  # (h, w, c)
    weighted = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.nn.relu(weighted).numpy()

    max_val = float(np.max(heatmap))
    if max_val > 1e-8:
        heatmap = heatmap / max_val
    else:
        heatmap = np.zeros_like(heatmap, dtype=np.float32)

    # Upsample to original image size for crisp visual comparison
    orig_w, orig_h = pil_image.size
    hm_img = Image.fromarray((heatmap * 255.0).astype(np.uint8), mode="L").resize(
        (orig_w, orig_h), Image.Resampling.BICUBIC
    )
    heatmap_resized = np.asarray(hm_img, dtype=np.float32) / 255.0
    return heatmap_resized, int(class_index), confidence, target_name


def render_gradcam_artifacts(
    pil_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> Dict[str, str]:
    """Render pure heatmap and overlay images as PNG base64 data URIs."""
    alpha = float(np.clip(alpha, 0.05, 0.95))
    orig_rgb = np.asarray(pil_image.convert("RGB"), dtype=np.float32) / 255.0

    # Apply perceptually clear turbo colormap (compatible with Matplotlib 3.7–3.11+)
    colormap = matplotlib.colormaps["turbo"]
    colored_rgba = colormap(np.clip(heatmap, 0.0, 1.0))
    colored_rgb = colored_rgba[:, :, :3].astype(np.float32)

    overlay_rgb = np.clip((1.0 - alpha) * orig_rgb + alpha * colored_rgb, 0.0, 1.0)

    def _to_b64_png(arr_0_1: np.ndarray) -> str:
        img = Image.fromarray((arr_0_1 * 255.0).astype(np.uint8), mode="RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "heatmap_png_base64": _to_b64_png(colored_rgb),
        "overlay_png_base64": _to_b64_png(overlay_rgb),
        "original_png_base64": _to_b64_png(orig_rgb),
    }


def generate_gradcam_explanation(
    model,
    pil_image: Image.Image,
    class_index: Optional[int] = None,
    alpha: float = 0.45,
    image_size: int = 224,
) -> Dict[str, object]:
    """End-to-end Grad-CAM explanation payload with scientific disclaimer."""
    heatmap, target_idx, confidence, layer_name = compute_gradcam_heatmap(
        model=model,
        pil_image=pil_image,
        class_index=class_index,
        image_size=image_size,
    )
    rendered = render_gradcam_artifacts(pil_image, heatmap, alpha=alpha)
    return {
        "target_class_index": target_idx,
        "confidence": round(confidence, 5),
        "target_layer": layer_name,
        "alpha": round(float(alpha), 2),
        "heatmap_stats": {
            "mean_activation": round(float(np.mean(heatmap)), 4),
            "high_activation_fraction": round(float(np.mean(heatmap >= 0.6)), 4),
        },
        **rendered,
        "disclaimer": (
            "Grad-CAM highlights image regions that most strongly influenced the neural "
            "network's classification score. It is an interpretability aid and does NOT "
            "provide a clinically or agriculturally validated segmentation of infected tissue."
        ),
    }
