"""Image validation, quality checks, preprocessing, and perceptual hashing."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    import cv2

    CV2_AVAILABLE = True
except ImportError:
    cv2 = None  # type: ignore[assignment]
    CV2_AVAILABLE = False

try:
    import imagehash

    IMAGEHASH_AVAILABLE = True
except ImportError:
    imagehash = None  # type: ignore[assignment]
    IMAGEHASH_AVAILABLE = False


ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def load_rgb_image(
    source: Union[str, Path, bytes, io.BytesIO],
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Safely load an image, apply EXIF orientation correction, and convert to RGB.

    Returns (PIL.Image in RGB mode, metadata dict).
    Raises ValueError on corrupt/invalid images.
    """
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise ValueError(f"Image file does not exist: {path}")
            with Image.open(path) as img:
                img.load()
                orig_format = (img.format or "").upper()
                orig_size = img.size
                orig_mode = img.mode
                transposed = ImageOps.exif_transpose(img)
                rgb = transposed.convert("RGB")
        elif isinstance(source, (bytes, bytearray)):
            with Image.open(io.BytesIO(source)) as img:
                img.load()
                orig_format = (img.format or "").upper()
                orig_size = img.size
                orig_mode = img.mode
                transposed = ImageOps.exif_transpose(img)
                rgb = transposed.convert("RGB")
        else:
            with Image.open(source) as img:
                img.load()
                orig_format = (img.format or "").upper()
                orig_size = img.size
                orig_mode = img.mode
                transposed = ImageOps.exif_transpose(img)
                rgb = transposed.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    meta = {
        "format": orig_format,
        "original_width": orig_size[0],
        "original_height": orig_size[1],
        "original_mode": orig_mode,
        "width": rgb.size[0],
        "height": rgb.size[1],
    }
    return rgb, meta


def verify_image_file(path: Path) -> Tuple[bool, str]:
    """Quickly verify that a file on disk is a valid, non-empty readable image."""
    try:
        if not path.exists() or path.stat().st_size == 0:
            return False, "empty_or_missing"
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            return False, f"unsupported_ext:{path.suffix.lower()}"
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            w, h = rgb.size
            if w < 16 or h < 16:
                return False, f"too_small:{w}x{h}"
        return True, "ok"
    except Exception as exc:
        return False, f"corrupt:{type(exc).__name__}"


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for exact duplicate detection."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_phash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute perceptual hash string (uses imagehash if available, else dHash fallback)."""
    if IMAGEHASH_AVAILABLE:
        return str(imagehash.phash(img, hash_size=hash_size))
    # Pure NumPy difference hash (dHash) fallback
    small = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten().astype(np.uint8)
    packed = np.packbits(bits)
    return packed.tobytes().hex()


def hamming_distance_hex(h1: str, h2: str) -> int:
    """Hamming distance between two equal-length hex hash strings."""
    if len(h1) != len(h2):
        return 999
    return bin(int(h1, 16) ^ int(h2, 16)).count("1")


def preprocess_for_mobilenetv2(
    img: Image.Image,
    image_size: int = 224,
) -> np.ndarray:
    """Resize RGB PIL image and apply MobileNetV2 preprocess_input ONCE -> float32 [-1, 1].

    IMPORTANT: Do NOT apply rescale(1/255) or preprocess_input again inside the model.
    Returns shape (image_size, image_size, 3) float32.
    """
    resized = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    # Exact mathematical equivalent of tf.keras.applications.mobilenet_v2.preprocess_input:
    # x / 127.5 - 1.0  (maps [0, 255] -> [-1.0, 1.0])
    arr = (arr / 127.5) - 1.0
    return arr


def assess_image_quality(img: Image.Image) -> Dict[str, Any]:
    """Assess image quality: blur (Laplacian variance), brightness, contrast, resolution.

    Also computes a lightweight leaf-likeness heuristic indicator (HSV vegetation coverage
    + texture balance). Explicitly labeled as a heuristic screening check — NOT a trained
    out-of-distribution classifier — and paired with model confidence/entropy checks.
    """
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]

    # Luminance & contrast
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(
        np.float32
    )
    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    # Laplacian variance (sharpness / blur detection)
    if CV2_AVAILABLE:
        lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)
        blur_score = float(lap.var())
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    else:
        # Simple 3x3 Laplacian via NumPy slicing
        padded = np.pad(gray, 1, mode="edge")
        lap = (
            padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
            - 4.0 * gray
        )
        blur_score = float(np.var(lap))
        # Approximate HSV via PIL
        hsv = np.asarray(img.convert("HSV"), dtype=np.uint8)

    # Plant-foliage color coverage heuristic:
    # OpenCV HSV uses H in [0, 179]; PIL HSV uses H in [0, 255].
    hue_max = 180.0 if CV2_AVAILABLE else 255.0
    hue_deg = hsv[:, :, 0].astype(np.float32) * (360.0 / hue_max)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0

    # Broad foliage range covers healthy green (60-170 deg), chlorotic yellow (35-65 deg),
    # and necrotic/blight browns (15-40 deg with moderate saturation)
    green_mask = (hue_deg >= 55) & (hue_deg <= 170) & (sat >= 0.14) & (val >= 0.12)
    yellow_brown_mask = (hue_deg >= 15) & (hue_deg < 55) & (sat >= 0.18) & (val >= 0.12)
    foliage_ratio = float(np.mean(green_mask | yellow_brown_mask))
    green_ratio = float(np.mean(green_mask))

    # Color channel variance (reject pure grayscale/solid color images)
    is_monochrome = float(np.mean(sat)) < 0.06
    is_too_small = w < 64 or h < 64
    is_blurry = blur_score < 28.0
    is_too_dark = mean_brightness < 35.0
    is_overexposed = mean_brightness > 228.0
    is_low_contrast = contrast_std < 18.0
    likely_non_leaf = (foliage_ratio < 0.12 and green_ratio < 0.06) or is_monochrome

    warnings = []
    if is_too_small:
        warnings.append("Image resolution is very low (recommended at least 224x224).")
    if is_blurry:
        warnings.append("Image appears blurry; please hold the camera steady and refocus.")
    if is_too_dark:
        warnings.append("Image lighting is too dark; capture the leaf in indirect daylight.")
    if is_overexposed:
        warnings.append("Image is overexposed; avoid harsh direct flash or glare.")
    if is_low_contrast:
        warnings.append("Image has very low contrast.")
    if likely_non_leaf:
        warnings.append(
            "Low vegetation color/texture signal detected — image may not contain a plant leaf."
        )

    return {
        "width": int(w),
        "height": int(h),
        "blur_score": round(blur_score, 2),
        "mean_brightness": round(mean_brightness, 2),
        "contrast_std": round(contrast_std, 2),
        "foliage_ratio": round(foliage_ratio, 4),
        "green_ratio": round(green_ratio, 4),
        "is_blurry": bool(is_blurry),
        "is_too_dark": bool(is_too_dark),
        "is_overexposed": bool(is_overexposed),
        "is_low_contrast": bool(is_low_contrast),
        "is_too_small": bool(is_too_small),
        "likely_non_leaf": bool(likely_non_leaf),
        "warnings": warnings,
        "quality_passed": not (is_too_small or is_low_contrast),
        "screening_note": (
            "Heuristic image-quality and vegetation-coverage screening only; "
            "not a clinically or agriculturally validated OOD classifier."
        ),
    }


def compute_softmax_entropy(probs: np.ndarray) -> float:
    """Normalized Shannon entropy in [0, 1]. Higher means higher uncertainty."""
    p = np.clip(probs.astype(np.float64), 1e-12, 1.0)
    p = p / np.sum(p)
    ent = -np.sum(p * np.log(p))
    max_ent = np.log(len(p)) if len(p) > 1 else 1.0
    return float(ent / max_ent)
