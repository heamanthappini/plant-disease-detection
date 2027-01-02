"""Environment-driven application configuration."""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
IS_VERCEL = bool(os.getenv("VERCEL"))
DEFAULT_STORAGE_DIR = (
    "/tmp/floraguard_storage" if IS_VERCEL else str(PROJECT_ROOT / "backend" / "storage")
)
DEFAULT_DATABASE_URL = (
    "sqlite:////tmp/floraguard.db"
    if IS_VERCEL
    else f"sqlite:///{(PROJECT_ROOT / 'backend' / 'storage' / 'floraguard.db').as_posix()}"
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "FloraGuard AI"
    APP_ENV: str = "development"
    DEBUG: bool = True

    # Generate an ephemeral CSPRNG secret in dev if unset; ALWAYS set SECRET_KEY in prod!
    SECRET_KEY: str = os.getenv("SECRET_KEY") or secrets.token_urlsafe(48)
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440

    CORS_ORIGINS: str = (
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:3000,http://127.0.0.1:3000"
    )

    DATABASE_URL: str = DEFAULT_DATABASE_URL

    STORAGE_DIR: str = DEFAULT_STORAGE_DIR
    MODEL_DIR: str = str(PROJECT_ROOT / "models")
    ARTIFACTS_DIR: str = str(PROJECT_ROOT / "artifacts")
    CHECKPOINTS_DIR: str = str(PROJECT_ROOT / "checkpoints")
    DATASETS_DIR: str = str(PROJECT_ROOT / "datasets")

    MAX_UPLOAD_SIZE_MB: int = 10
    ALLOWED_IMAGE_EXTENSIONS: str = "jpg,jpeg,png,webp"
    SAVE_UPLOADED_IMAGES_DEFAULT: bool = False
    RATE_LIMIT_PER_MINUTE: int = 120

    DEFAULT_ADMIN_EMAIL: str = ""
    DEFAULT_ADMIN_PASSWORD: str = ""

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def allowed_ext_set(self) -> set[str]:
        return {"." + e.strip().lower().lstrip(".") for e in self.ALLOWED_IMAGE_EXTENSIONS.split(",") if e.strip()}

    @property
    def uploads_dir(self) -> Path:
        p = Path(self.STORAGE_DIR) / "uploads"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def reports_dir(self) -> Path:
        p = Path(self.STORAGE_DIR) / "reports"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def gradcam_dir(self) -> Path:
        p = Path(self.STORAGE_DIR) / "gradcam"
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()
