"""Idempotent database seeder for roles, crops, 38 diseases, datasets, and optional admin."""

from __future__ import annotations

import os
import re
from pathlib import Path

from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.data.disease_knowledge import CROP_SCIENTIFIC_NAMES, DISEASE_CATALOG
from backend.app.models.db_models import (
    CropCategory,
    DatasetRecord,
    DiseaseInfo,
    FederatedClient,
    Role,
    User,
    UserPreference,
)
from backend.app.security.auth import hash_password


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def seed_database(db: Session) -> None:
    """Seed foundational catalog data safely without duplicating existing rows."""
    # 1. Roles
    role_defs = [
        ("farmer", "Upload leaf images, view history, encyclopedia, and assistant."),
        ("researcher", "Run experiments, inspect analytics, and trigger FL simulations."),
        ("admin", "Full system administration, user management, and model deployment."),
    ]
    roles_by_name = {}
    for name, desc in role_defs:
        r = db.query(Role).filter(Role.name == name).first()
        if not r:
            r = Role(name=name, description=desc)
            db.add(r)
            db.flush()
        roles_by_name[name] = r

    # 2. Optional Admin user from environment variables (never hardcoded!)
    admin_email = (settings.DEFAULT_ADMIN_EMAIL or os.getenv("DEFAULT_ADMIN_EMAIL", "")).strip().lower()
    admin_pwd = settings.DEFAULT_ADMIN_PASSWORD or os.getenv("DEFAULT_ADMIN_PASSWORD", "")
    if admin_email and admin_pwd and len(admin_pwd) >= 8:
        existing_admin = db.query(User).filter(User.email == admin_email).first()
        if not existing_admin:
            admin_user = User(
                email=admin_email,
                full_name="System Administrator",
                hashed_password=hash_password(admin_pwd),
                role_id=roles_by_name["admin"].id,
                organization="FloraGuard AI",
            )
            db.add(admin_user)
            db.flush()
            db.add(UserPreference(user_id=admin_user.id, theme="dark", language="en"))

    # 3. Crops & 38 PlantVillage Disease Info records
    crops_by_name = {}
    for entry in DISEASE_CATALOG:
        crop_name = entry["crop"]
        if crop_name not in crops_by_name:
            crop = db.query(CropCategory).filter(CropCategory.name == crop_name).first()
            if not crop:
                crop = CropCategory(
                    name=crop_name,
                    slug=_slugify(crop_name),
                    scientific_name=CROP_SCIENTIFIC_NAMES.get(crop_name),
                    description=f"Curated disease profiles for {crop_name}.",
                )
                db.add(crop)
                db.flush()
            crops_by_name[crop_name] = crop

        existing = db.query(DiseaseInfo).filter(DiseaseInfo.class_label == entry["class_label"]).first()
        if not existing:
            db.add(
                DiseaseInfo(
                    class_label=entry["class_label"],
                    crop_id=crops_by_name[crop_name].id,
                    crop_name=crop_name,
                    disease_name=entry["disease"],
                    is_healthy=bool(entry["is_healthy"]),
                    pathogen_type=entry["pathogen_type"],
                    pathogen_name=entry["pathogen_name"],
                    description=entry["description"],
                    symptoms=entry["symptoms"],
                    causes=entry["causes"],
                    prevention=entry["prevention"],
                    management=entry["management"],
                    references=entry["references"],
                    translations=entry["translations"],
                )
            )

    # 4. Dataset registry entries (status dynamically refreshed by dataset API)
    datasets_dir = Path(settings.DATASETS_DIR) / "raw"
    dataset_defs = [
        {
            "name": "PlantVillage (RGB Color)",
            "source_url": "https://github.com/spMohanty/PlantVillage-Dataset",
            "local_path": str(datasets_dir / "plantvillage"),
            "description": "Primary laboratory leaf-disease benchmark (~54,000 images, 38 classes, 14 crops).",
        },
        {
            "name": "PlantDoc (Field Validation)",
            "source_url": "https://github.com/pratikkayal/PlantDoc-Dataset",
            "local_path": str(datasets_dir / "plantdoc"),
            "description": "Secondary real-world field dataset for untouched external generalization evaluation.",
        },
        {
            "name": "Plant Pathology 2021 (Optional)",
            "source_url": "https://www.kaggle.com/competitions/plant-pathology-2021-fgvc8",
            "local_path": str(datasets_dir / "plant_pathology"),
            "description": "Optional Kaggle competition dataset (requires Kaggle credentials & rule acceptance).",
        },
    ]
    for ds in dataset_defs:
        rec = db.query(DatasetRecord).filter(DatasetRecord.name == ds["name"]).first()
        if not rec:
            db.add(DatasetRecord(**ds))

    # 5. Four default simulated federated client nodes (idle until training runs)
    for i in range(1, 5):
        cid = f"client_{i}"
        fc = db.query(FederatedClient).filter(FederatedClient.client_id == cid).first()
        if not fc:
            db.add(
                FederatedClient(
                    client_id=cid,
                    display_name=f"Farm Node {i}",
                    sample_count=0,
                    unique_classes=0,
                    status="idle",
                )
            )

    db.commit()
