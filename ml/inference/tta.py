"""Test-Time Augmentation (TTA) for MobileNetV2 inference reliability.

Applies deterministic, symptom-preserving transforms:
  1. Original image
  2. Horizontal flip
  3. Small rotation (+8 deg)
  4. Small rotation (-8 deg)
  5. Mild brightness adjustment (+8%)
  6. Mild contrast adjustment (+10%)
  7. Center crop (90% frame)

Combines predicted probability distributions across all views via arithmetic mean.
"""

from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np
from PIL import Image, ImageEnhance

from ml.preprocessing.image_utils import preprocess_for_mobilenetv2


def generate_tta_views(
    pil_image: Image.Image,
    include_rotations: bool = True,
) -> List[Image.Image]:
    """Generate deterministic symptom-preserving TTA views of an RGB PIL image."""
    rgb = pil_image.convert("RGB")
    w, h = rgb.size
    views: List[Image.Image] = [
        rgb,
        rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        ImageEnhance.Brightness(rgb).enhance(1.08),
        ImageEnhance.Contrast(rgb).enhance(1.10),
    ]
    # Center crop (90%)
    margin_x = int(w * 0.05)
    margin_y = int(h * 0.05)
    if w - 2 * margin_x >= 32 and h - 2 * margin_y >= 32:
        views.append(rgb.crop((margin_x, margin_y, w - margin_x, h - margin_y)))
    if include_rotations:
        views.append(rgb.rotate(8, resample=Image.Resampling.BILINEAR))
        views.append(rgb.rotate(-8, resample=Image.Resampling.BILINEAR))
    return views


def predict_with_tta(
    pil_image: Image.Image,
    batch_forward_fn: Callable[[np.ndarray], np.ndarray],
    image_size: int = 224,
    include_rotations: bool = True,
) -> Dict[str, object]:
    """Run batched TTA forward pass and return mean softmax probabilities + view agreement."""
    views = generate_tta_views(pil_image, include_rotations=include_rotations)
    batch = np.stack(
        [preprocess_for_mobilenetv2(v, image_size=image_size) for v in views],
        axis=0,
    ).astype(np.float32)

    all_probs = batch_forward_fn(batch).astype(np.float64)
    mean_probs = np.mean(all_probs, axis=0)
    mean_probs = mean_probs / max(float(np.sum(mean_probs)), 1e-12)

    top1_views = np.argmax(all_probs, axis=1)
    majority_cls = int(np.argmax(mean_probs))
    agreement = float(np.mean(top1_views == majority_cls))
    return {
        "probs": mean_probs,
        "num_views": len(views),
        "view_agreement": round(agreement, 4),
    }
