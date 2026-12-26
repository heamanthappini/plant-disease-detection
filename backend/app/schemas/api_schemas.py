"""Pydantic v2 request and response schemas for FloraGuard AI API."""

from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, EmailStr, Field


class RegisterRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(..., min_length=2, max_length=120)
    password: str = Field(..., min_length=8, max_length=128)
    organization: Optional[str] = Field(None, max_length=160)
    role: Optional[str] = Field("farmer", pattern="^(farmer|researcher)$")


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class ProfileUpdateRequest(BaseModel):
    full_name: Optional[str] = Field(None, min_length=2, max_length=120)
    organization: Optional[str] = Field(None, max_length=160)


class PreferencesUpdateRequest(BaseModel):
    theme: Optional[str] = Field(None, pattern="^(dark|light)$")
    language: Optional[str] = Field(None, pattern="^(en|te|hi)$")
    save_images_by_default: Optional[bool] = None
    reduced_motion: Optional[bool] = None


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(..., min_length=1)
    new_password: str = Field(..., min_length=8, max_length=128)


class AssistantQueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    language: str = Field("en", pattern="^(en|te|hi)$")


class TrainingStartRequest(BaseModel):
    architecture: str = Field("mobilenetv2", pattern="^(mobilenetv2|efficientnetb0|mobilenetv3small)$")
    image_size: int = Field(224, ge=96, le=320)
    batch_size: int = Field(32, ge=4, le=128)
    stage1_epochs: int = Field(12, ge=0, le=50)
    stage2_epochs: int = Field(25, ge=0, le=80)
    stage1_lr: float = Field(0.001, gt=0.0, le=0.05)
    stage2_lr: float = Field(0.00003, gt=0.0, le=0.01)
    unfreeze_layers: int = Field(40, ge=0, le=154)
    dropout_rate: float = Field(0.3, ge=0.1, le=0.6)
    label_smoothing: float = Field(0.05, ge=0.0, le=0.2)
    use_class_weights: bool = True
    use_mixup: bool = False
    is_smoke_test: bool = False
    max_samples_per_class: Optional[int] = Field(None, ge=2, le=500)


class FederatedStartRequest(BaseModel):
    num_clients: int = Field(4, ge=2, le=10)
    num_rounds: int = Field(10, ge=1, le=50)
    local_epochs: int = Field(2, ge=1, le=15)
    batch_size: int = Field(32, ge=4, le=128)
    image_size: int = Field(224, ge=96, le=320)
    learning_rate: float = Field(0.001, gt=0.0, le=0.05)
    finetune_lr: float = Field(0.00005, gt=0.0, le=0.01)
    finetune_after_round: int = Field(5, ge=0, le=50)
    partition_strategy: str = Field("iid", pattern="^(iid|non_iid)$")
    dirichlet_alpha: float = Field(0.5, gt=0.05, le=20.0)
    dropout_probability: float = Field(0.0, ge=0.0, le=0.5)
    dp_noise_multiplier: float = Field(0.0, ge=0.0, le=2.0)
    is_smoke_test: bool = False
    max_samples_per_class: Optional[int] = Field(None, ge=2, le=500)


class DatasetDownloadRequest(BaseModel):
    dataset: str = Field("plantvillage", pattern="^(plantvillage|plantdoc|all)$")
    source: str = Field("github", pattern="^(github|kaggle|auto)$")


class RoleUpdateRequest(BaseModel):
    role: str = Field(..., pattern="^(farmer|researcher|admin)$")


class StatusUpdateRequest(BaseModel):
    is_active: bool


class ActivateModelRequest(BaseModel):
    model_path: str = Field(..., min_length=1, max_length=400)


class UserSummary(BaseModel):
    id: int
    email: str
    full_name: str
    role: str
    organization: Optional[str]
    is_active: bool
    preferences: Dict[str, Any]
    created_at: str
