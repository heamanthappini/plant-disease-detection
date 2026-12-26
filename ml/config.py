"""Central configuration and paths for FloraGuard AI ML pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASETS_DIR = Path(os.getenv("DATASETS_DIR", PROJECT_ROOT / "datasets"))
RAW_DATASETS_DIR = DATASETS_DIR / "raw"
DOWNLOADS_DIR = DATASETS_DIR / "downloads"
PROCESSED_DIR = DATASETS_DIR / "processed"
FEDERATED_DIR = DATASETS_DIR / "federated"

MODELS_DIR = Path(os.getenv("MODEL_DIR", PROJECT_ROOT / "models"))
CHECKPOINTS_DIR = Path(os.getenv("CHECKPOINTS_DIR", PROJECT_ROOT / "checkpoints"))
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", PROJECT_ROOT / "reports"))

DEFAULT_IMAGE_SIZE = int(os.getenv("DEFAULT_IMAGE_SIZE", "224"))
DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 32
DEFAULT_SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

# Normalization convention: EXACTLY ONCE via MobileNetV2 preprocess_input -> [-1.0, 1.0]
PREPROCESSING_MODE = "mobilenet_v2_minus1_to_1"

# Explicit mapping from PlantDoc folder names (lowercased, normalized) to PlantVillage labels
# Only exact scientifically compatible categories are mapped; ambiguous classes are excluded
# and explicitly documented rather than silently merged.
PLANTDOC_TO_PLANTVILLAGE_MAP: Dict[str, str] = {
    "apple leaf": "Apple___healthy",
    "apple rust leaf": "Apple___Cedar_apple_rust",
    "apple scab leaf": "Apple___Apple_scab",
    "apple scabs leaf": "Apple___Apple_scab",
    "bell_pepper leaf": "Pepper,_bell___healthy",
    "bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "blueberry leaf": "Blueberry___healthy",
    "cherry leaf": "Cherry_(including_sour)___healthy",
    "corn gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "corn rust leaf": "Corn_(maize)___Common_rust_",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
    "peach leaf": "Peach___healthy",
    "potato leaf early blight": "Potato___Early_blight",
    "potato leaf late blight": "Potato___Late_blight",
    "raspberry leaf": "Raspberry___healthy",
    "soyabean leaf": "Soybean___healthy",
    "soybean leaf": "Soybean___healthy",
    "squash powdery mildew leaf": "Squash___Powdery_mildew",
    "strawberry leaf": "Strawberry___healthy",
    "tomato leaf": "Tomato___healthy",
    "tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "tomato early blight leaf": "Tomato___Early_blight",
    "tomato leaf late blight": "Tomato___Late_blight",
    "tomato mold leaf": "Tomato___Leaf_Mold",
    "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
}

# Five PlantVillage classes occasionally omitted in 33-class academic report subsets
# (documented explicitly when reproducing a 33-class experiment; full 38-class model is primary).
SUBSET_33_EXCLUDED_CANDIDATES: List[str] = [
    "Blueberry___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
]


def ensure_directories() -> None:
    """Ensure all ML working directories exist."""
    for d in (
        RAW_DATASETS_DIR,
        DOWNLOADS_DIR,
        PROCESSED_DIR,
        FEDERATED_DIR,
        MODELS_DIR,
        CHECKPOINTS_DIR,
        ARTIFACTS_DIR,
        REPORTS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def parse_class_label(raw_label: str) -> Dict[str, object]:
    """Parse a PlantVillage-style folder label into crop, disease, and health status."""
    if "___" in raw_label:
        crop_raw, condition_raw = raw_label.split("___", 1)
    else:
        parts = raw_label.split("_", 1)
        crop_raw = parts[0]
        condition_raw = parts[1] if len(parts) > 1 else "Unknown"

    crop = (
        crop_raw.replace(",_bell", " (Bell)")
        .replace("_(including_sour)", " (incl. Sour)")
        .replace("_(maize)", " (Maize)")
        .replace("_", " ")
        .strip()
    )
    condition_clean = condition_raw.replace("_", " ").replace("  ", " ").strip()
    # Fix classic PlantVillage spelling in display text while preserving raw class ID
    condition_clean = condition_clean.replace("Haunglongbing", "Huanglongbing")
    is_healthy = condition_clean.lower() == "healthy"
    disease_name = "Healthy Leaf" if is_healthy else condition_clean
    return {
        "raw_label": raw_label,
        "crop": crop,
        "disease": disease_name,
        "is_healthy": is_healthy,
    }
