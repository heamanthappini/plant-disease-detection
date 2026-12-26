"""Authentication, profile, preference, and privacy routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from backend.app.database.session import get_db
from backend.app.models.db_models import AuditLog, PlantScan, Role, User, UserPreference
from backend.app.schemas.api_schemas import (
    LoginRequest,
    PasswordChangeRequest,
    PreferencesUpdateRequest,
    ProfileUpdateRequest,
    RegisterRequest,
)
from backend.app.security.auth import (
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


def _serialize_user(user: User) -> dict:
    prefs = user.preferences
    return {
        "id": user.id,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role.name if user.role else "farmer",
        "organization": user.organization,
        "is_active": user.is_active,
        "created_at": user.created_at.isoformat(),
        "preferences": {
            "theme": prefs.theme if prefs else "dark",
            "language": prefs.language if prefs else "en",
            "save_images_by_default": prefs.save_images_by_default if prefs else False,
            "reduced_motion": prefs.reduced_motion if prefs else False,
        },
    }


def _audit(db: Session, user_id: int | None, action: str, request: Request, details: dict | None = None) -> None:
    db.add(
        AuditLog(
            user_id=user_id,
            action=action,
            entity_type="user",
            entity_id=str(user_id) if user_id else None,
            details_json=details or {},
            ip_address=request.client.host if request.client else None,
        )
    )


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, request: Request, db: Session = Depends(get_db)):
    email = payload.email.strip().lower()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="An account with this email already exists.")

    # Never allow self-registration as admin
    role_name = payload.role if payload.role in ("farmer", "researcher") else "farmer"
    role = db.query(Role).filter(Role.name == role_name).first()
    if not role:
        role = Role(name=role_name, description="")
        db.add(role)
        db.flush()

    user = User(
        email=email,
        full_name=payload.full_name.strip(),
        hashed_password=hash_password(payload.password),
        role_id=role.id,
        organization=payload.organization.strip() if payload.organization else None,
    )
    db.add(user)
    db.flush()
    db.add(UserPreference(user_id=user.id, theme="dark", language="en", save_images_by_default=False))
    _audit(db, user.id, "auth.register", request, {"role": role_name})
    db.commit()
    db.refresh(user)

    token = create_access_token(user.id, user.email, role_name)
    return {"access_token": token, "token_type": "bearer", "user": _serialize_user(user)}


@router.post("/login")
def login(payload: LoginRequest, request: Request, db: Session = Depends(get_db)):
    email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="This account has been deactivated.")

    role_name = user.role.name if user.role else "farmer"
    token = create_access_token(user.id, user.email, role_name)
    _audit(db, user.id, "auth.login", request)
    db.commit()
    return {"access_token": token, "token_type": "bearer", "user": _serialize_user(user)}


@router.post("/logout")
def logout(request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _audit(db, user.id, "auth.logout", request)
    db.commit()
    return {"status": "ok", "message": "Signed out cleanly."}


@router.get("/profile")
def get_profile(user: User = Depends(get_current_user)):
    return _serialize_user(user)


@router.patch("/profile")
def update_profile(
    payload: ProfileUpdateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if payload.full_name is not None:
        user.full_name = payload.full_name.strip()
    if payload.organization is not None:
        user.organization = payload.organization.strip() or None
    db.commit()
    db.refresh(user)
    return _serialize_user(user)


@router.patch("/preferences")
def update_preferences(
    payload: PreferencesUpdateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    prefs = user.preferences
    if not prefs:
        prefs = UserPreference(user_id=user.id)
        db.add(prefs)
        db.flush()
    if payload.theme is not None:
        prefs.theme = payload.theme
    if payload.language is not None:
        prefs.language = payload.language
    if payload.save_images_by_default is not None:
        prefs.save_images_by_default = payload.save_images_by_default
    if payload.reduced_motion is not None:
        prefs.reduced_motion = payload.reduced_motion
    db.commit()
    db.refresh(user)
    return _serialize_user(user)


@router.post("/change-password")
def change_password(
    payload: PasswordChangeRequest,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not verify_password(payload.current_password, user.hashed_password):
        raise HTTPException(status_code=400, detail="Current password is incorrect.")
    user.hashed_password = hash_password(payload.new_password)
    _audit(db, user.id, "auth.change_password", request)
    db.commit()
    return {"status": "ok", "message": "Password updated successfully."}


@router.delete("/my-data")
def delete_my_local_data(
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete all plant scans, saved images, grad-cam overlays, and reports owned by user."""
    scans = db.query(PlantScan).filter(PlantScan.user_id == user.id).all()
    removed_files = 0
    for scan in scans:
        for p_str in (
            scan.stored_image_path,
            scan.prediction.gradcam_path if scan.prediction else None,
            *[r.file_path for r in scan.reports],
        ):
            if p_str:
                try:
                    fp = Path(p_str)
                    if fp.exists():
                        fp.unlink()
                        removed_files += 1
                except Exception:
                    pass
        db.delete(scan)
    _audit(db, user.id, "privacy.delete_user_data", request, {"scans_deleted": len(scans)})
    db.commit()
    return {"status": "ok", "scans_deleted": len(scans), "files_removed": removed_files}
