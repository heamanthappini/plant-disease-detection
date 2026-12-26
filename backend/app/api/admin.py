"""Administrator endpoints: users, roles, audit logs, system health, model registry."""

from __future__ import annotations

import platform
from pathlib import Path

import psutil
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.database.session import get_db
from backend.app.models.db_models import AuditLog, PlantScan, Role, TrainingJob, User
from backend.app.schemas.api_schemas import ActivateModelRequest, RoleUpdateRequest, StatusUpdateRequest
from backend.app.security.auth import require_roles
from ml.inference.engine import InferenceEngine

router = APIRouter(prefix="/api/admin", tags=["Administration"])


@router.get("/users")
def list_users(
    _admin: User = Depends(require_roles(["admin"])),
    db: Session = Depends(get_db),
):
    users = db.query(User).order_by(User.created_at.desc()).all()
    return [
        {
            "id": u.id,
            "email": u.email,
            "full_name": u.full_name,
            "role": u.role.name if u.role else "farmer",
            "organization": u.organization,
            "is_active": u.is_active,
            "scan_count": len(u.scans),
            "created_at": u.created_at.isoformat(),
        }
        for u in users
    ]


@router.patch("/users/{user_id}/role")
def update_user_role(
    user_id: int,
    payload: RoleUpdateRequest,
    admin: User = Depends(require_roles(["admin"])),
    db: Session = Depends(get_db),
):
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")
    role = db.query(Role).filter(Role.name == payload.role).first()
    if not role:
        raise HTTPException(status_code=400, detail="Invalid role.")
    user.role_id = role.id
    db.add(
        AuditLog(
            user_id=admin.id,
            action="admin.update_role",
            entity_type="user",
            entity_id=str(user_id),
            details_json={"new_role": payload.role},
        )
    )
    db.commit()
    return {"status": "ok", "user_id": user_id, "role": payload.role}


@router.patch("/users/{user_id}/status")
def update_user_status(
    user_id: int,
    payload: StatusUpdateRequest,
    admin: User = Depends(require_roles(["admin"])),
    db: Session = Depends(get_db),
):
    if user_id == admin.id and not payload.is_active:
        raise HTTPException(status_code=400, detail="Cannot deactivate your own admin account.")
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")
    user.is_active = payload.is_active
    db.commit()
    return {"status": "ok", "user_id": user_id, "is_active": user.is_active}


@router.get("/audit-logs")
def get_audit_logs(
    limit: int = 100,
    _admin: User = Depends(require_roles(["admin"])),
    db: Session = Depends(get_db),
):
    logs = db.query(AuditLog).order_by(desc(AuditLog.created_at)).limit(min(limit, 300)).all()
    return [
        {
            "id": entry.id,
            "user_id": entry.user_id,
            "action": entry.action,
            "entity_type": entry.entity_type,
            "entity_id": entry.entity_id,
            "details": entry.details_json,
            "ip_address": entry.ip_address,
            "created_at": entry.created_at.isoformat(),
        }
        for entry in logs
    ]


@router.get("/models")
def list_available_models(_admin: User = Depends(require_roles(["admin", "researcher"]))):
    model_dir = Path(settings.MODEL_DIR)
    models = []
    if model_dir.exists():
        for ext in ("*.keras", "*.h5", "*.tflite", "*.onnx"):
            for p in sorted(model_dir.glob(ext)):
                meta_path = p.with_suffix(".metadata.json")
                meta = {}
                if meta_path.exists():
                    import json

                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    except Exception:
                        pass
                models.append(
                    {
                        "name": p.name,
                        "path": str(p),
                        "format": p.suffix.lstrip("."),
                        "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                        "is_smoke_test": bool(meta.get("is_smoke_test", False)) or "smoke" in p.stem.lower(),
                        "metadata": meta,
                    }
                )
    active = InferenceEngine.get_instance().get_model_info()
    return {"active": active, "models": models}


@router.post("/models/activate")
def activate_model(
    payload: ActivateModelRequest,
    admin: User = Depends(require_roles(["admin"])),
    db: Session = Depends(get_db),
):
    model_dir = Path(settings.MODEL_DIR).resolve()
    target = Path(payload.model_path).resolve()
    if not str(target).startswith(str(model_dir)) or not target.exists():
        raise HTTPException(status_code=400, detail="Model path must reside inside models/ and exist.")
    ok = InferenceEngine.get_instance().load_if_available(model_path=target, force_reload=True)
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to load selected model file.")
    db.add(
        AuditLog(
            user_id=admin.id,
            action="admin.activate_model",
            entity_type="model",
            entity_id=target.name,
        )
    )
    db.commit()
    return {"status": "ok", "active_model": InferenceEngine.get_instance().get_model_info()}


@router.get("/system-health")
def get_system_health(
    _admin: User = Depends(require_roles(["admin"])),
    db: Session = Depends(get_db),
):
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(str(Path(settings.STORAGE_DIR).resolve()))
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": psutil.cpu_count(logical=True),
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "memory_total_gb": round(vm.total / (1024**3), 2),
        "memory_used_percent": vm.percent,
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "disk_used_percent": disk.percent,
        "database_counts": {
            "users": db.query(User).count(),
            "scans": db.query(PlantScan).count(),
            "training_jobs": db.query(TrainingJob).count(),
        },
        "inference_engine": InferenceEngine.get_instance().get_model_info(),
    }
