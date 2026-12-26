"""Experimental disease severity estimation via HSV color-space leaf/lesion segmentation.

IMPORTANT:
    Severity is NEVER computed from classification confidence.
    Because no independently annotated lesion-segmentation ground truth is bundled,
    all outputs are explicitly tagged `status: "experimental"` with clear limitations.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from PIL import Image


def estimate_experimental_severity(
    pil_image: Image.Image,
    is_healthy: bool = False,
) -> Dict[str, object]:
    """Estimate approximate symptomatic area ratio inside a segmented leaf region.

    Uses classical HSV vegetation vs. chlorotic/necrotic hue thresholding on the
    input image. Clearly flagged as experimental and unsuitable for quantitative
    agronomic dosing decisions.
    """
    if is_healthy:
        return {
            "status": "experimental",
            "category": "None (Healthy predicted)",
            "estimated_affected_area_pct": 0.0,
            "method": "hsv_foliage_necrosis_thresholding",
            "validated_ground_truth": False,
            "limitation": (
                "Predicted healthy; classical HSV color thresholding is experimental "
                "and cannot detect early asymptomatic or microscopic infections."
            ),
        }

    # Resize down for fast, deterministic masking
    small = pil_image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    hsv = np.asarray(small.convert("HSV"), dtype=np.uint8)
    hue_deg = hsv[:, :, 0].astype(np.float32) * (360.0 / 255.0)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0

    # Broad leaf foreground mask (excludes white/gray studio backgrounds & very dark shadows)
    healthy_green = (hue_deg >= 62) & (hue_deg <= 165) & (sat >= 0.16) & (val >= 0.14)
    # Chlorotic (yellowing) or necrotic (brown/rust) pixels
    symptomatic = (hue_deg >= 10) & (hue_deg < 62) & (sat >= 0.20) & (val >= 0.10) & (val <= 0.92)
    leaf_mask = healthy_green | symptomatic

    leaf_pixels = int(np.sum(leaf_mask))
    if leaf_pixels < 1500:
        return {
            "status": "unavailable",
            "category": None,
            "estimated_affected_area_pct": None,
            "method": "hsv_foliage_necrosis_thresholding",
            "validated_ground_truth": False,
            "limitation": (
                "Could not reliably separate leaf tissue from the background for "
                "experimental area estimation."
            ),
        }

    affected_pct = (float(np.sum(symptomatic)) / float(leaf_pixels)) * 100.0
    affected_pct = round(max(0.0, min(100.0, affected_pct)), 1)

    if affected_pct < 15.0:
        category = "Mild"
    elif affected_pct < 40.0:
        category = "Moderate"
    else:
        category = "Severe"

    return {
        "status": "experimental",
        "category": category,
        "estimated_affected_area_pct": affected_pct,
        "leaf_coverage_pct": round((leaf_pixels / float(256 * 256)) * 100.0, 1),
        "method": "hsv_foliage_necrosis_thresholding",
        "validated_ground_truth": False,
        "limitation": (
            "Experimental HSV color-ratio heuristic only (never derived from model confidence). "
            "Shadows, soil, background leaves, or natural cultivar coloration can skew estimates. "
            "Use an independently validated segmentation model for precise agronomic scoring."
        ),
    }
