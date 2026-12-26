"""Disease encyclopedia, history, dashboard analytics, PDF/CSV reports, and private media routes."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, Response
from sqlalchemy import desc, or_
from sqlalchemy.orm import Session, joinedload

from backend.app.config import settings
from backend.app.database.session import get_db
from backend.app.models.db_models import (
    CropCategory,
    DiseaseInfo,
    GeneratedReport,
    PlantScan,
    PredictionResult,
    User,
)
from backend.app.security.auth import get_current_user, get_optional_user
from backend.app.services.report_service import build_history_csv, generate_scan_pdf
from ml.inference.engine import InferenceEngine

router = APIRouter(prefix="/api", tags=["Catalog, History & Reports"])


def _serialize_disease(d: DiseaseInfo, language: str = "en") -> dict:
    tr = (d.translations or {}).get(language, {}) if language in ("te", "hi") else {}
    return {
        "id": d.id,
        "class_label": d.class_label,
        "crop": d.crop_name,
        "crop_localized": tr.get("crop", d.crop_name),
        "disease": d.disease_name,
        "disease_localized": tr.get("disease", d.disease_name),
        "is_healthy": d.is_healthy,
        "pathogen_type": d.pathogen_type,
        "pathogen_name": d.pathogen_name,
        "description": tr.get("description", d.description),
        "description_en": d.description,
        "symptoms": d.symptoms or [],
        "causes": d.causes or [],
        "prevention": d.prevention or [],
        "management": d.management or [],
        "references": d.references or [],
        "translations": d.translations or {},
    }


def _serialize_scan(s: PlantScan) -> dict:
    p = s.prediction
    img_url = f"/api/files/uploads/{Path(s.stored_image_path).name}" if s.stored_image_path else None
    gc_url = f"/api/files/gradcam/{Path(p.gradcam_path).name}" if (p and p.gradcam_path) else None
    return {
        "id": s.id,
        "original_filename": s.original_filename,
        "image_saved": s.image_saved,
        "image_url": img_url,
        "gradcam_url": gc_url,
        "width": s.width,
        "height": s.height,
        "notes": s.notes,
        "created_at": s.created_at.isoformat(),
        "prediction": (
            {
                "id": p.id,
                "class_label": p.class_label,
                "crop": p.crop,
                "disease": p.disease,
                "is_healthy": p.is_healthy,
                "confidence": p.confidence,
                "entropy": p.entropy,
                "is_uncertain": p.is_uncertain,
                "top_predictions": p.top_k_json or [],
                "quality_check": p.quality_json or {},
                "severity_estimate": p.severity_json,
                "model_version": p.model_version,
                "inference_engine": p.inference_engine,
                "inference_time_ms": p.inference_time_ms,
            }
            if p
            else None
        ),
    }


@router.get("/crops")
def list_crops(db: Session = Depends(get_db)):
    crops = db.query(CropCategory).order_by(CropCategory.name.asc()).all()
    return [
        {
            "id": c.id,
            "name": c.name,
            "slug": c.slug,
            "scientific_name": c.scientific_name,
            "disease_count": len([d for d in c.diseases if not d.is_healthy]),
        }
        for c in crops
    ]


@router.get("/diseases")
def list_diseases(
    search: Optional[str] = Query(None),
    crop: Optional[str] = Query(None),
    healthy_only: Optional[bool] = Query(None),
    language: str = Query("en"),
    db: Session = Depends(get_db),
):
    q = db.query(DiseaseInfo)
    if crop and crop.lower() != "all":
        q = q.filter(DiseaseInfo.crop_name == crop)
    if healthy_only is not None:
        q = q.filter(DiseaseInfo.is_healthy == healthy_only)
    if search:
        like = f"%{search.strip()}%"
        q = q.filter(
            or_(
                DiseaseInfo.crop_name.ilike(like),
                DiseaseInfo.disease_name.ilike(like),
                DiseaseInfo.pathogen_name.ilike(like),
                DiseaseInfo.description.ilike(like),
            )
        )
    items = q.order_by(DiseaseInfo.crop_name.asc(), DiseaseInfo.disease_name.asc()).all()
    return {"total": len(items), "items": [_serialize_disease(d, language) for d in items]}


@router.get("/diseases/{disease_id}")
def get_disease(disease_id: int, language: str = Query("en"), db: Session = Depends(get_db)):
    d = db.query(DiseaseInfo).filter(DiseaseInfo.id == disease_id).first()
    if not d:
        raise HTTPException(status_code=404, detail="Disease record not found.")
    return _serialize_disease(d, language)


@router.get("/history")
def list_history(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    search: Optional[str] = Query(None),
    crop: Optional[str] = Query(None),
    status_filter: Optional[str] = Query(None, pattern="^(healthy|diseased|uncertain)$"),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    q = (
        db.query(PlantScan)
        .options(joinedload(PlantScan.prediction))
        .join(PredictionResult, PlantScan.id == PredictionResult.scan_id, isouter=True)
    )
    if user.role.name.lower() != "admin":
        q = q.filter(PlantScan.user_id == user.id)

    if crop and crop.lower() != "all":
        q = q.filter(PredictionResult.crop == crop)
    if status_filter == "healthy":
        q = q.filter(PredictionResult.is_healthy.is_(True))
    elif status_filter == "diseased":
        q = q.filter(PredictionResult.is_healthy.is_(False))
    elif status_filter == "uncertain":
        q = q.filter(PredictionResult.is_uncertain.is_(True))
    if search:
        like = f"%{search.strip()}%"
        q = q.filter(
            or_(
                PlantScan.original_filename.ilike(like),
                PredictionResult.crop.ilike(like),
                PredictionResult.disease.ilike(like),
            )
        )
    if date_from:
        try:
            q = q.filter(PlantScan.created_at >= datetime.fromisoformat(date_from))
        except ValueError:
            pass
    if date_to:
        try:
            q = q.filter(PlantScan.created_at <= datetime.fromisoformat(date_to))
        except ValueError:
            pass

    total = q.count()
    items = (
        q.order_by(desc(PlantScan.created_at))
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": [_serialize_scan(s) for s in items],
    }


@router.get("/history/export")
def export_history_csv(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = db.query(PlantScan).options(joinedload(PlantScan.prediction))
    if user.role.name.lower() != "admin":
        q = q.filter(PlantScan.user_id == user.id)
    scans = q.order_by(desc(PlantScan.created_at)).limit(1000).all()
    csv_text = build_history_csv(scans)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="floraguard_history.csv"'},
    )


@router.get("/history/{scan_id}")
def get_history_item(scan_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    s = (
        db.query(PlantScan)
        .options(joinedload(PlantScan.prediction))
        .filter(PlantScan.id == scan_id)
        .first()
    )
    if not s:
        raise HTTPException(status_code=404, detail="Scan record not found.")
    if s.user_id != user.id and user.role.name.lower() != "admin":
        raise HTTPException(status_code=403, detail="Access denied to this scan record.")
    return _serialize_scan(s)


@router.delete("/history/{scan_id}")
def delete_history_item(scan_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    s = (
        db.query(PlantScan)
        .options(joinedload(PlantScan.prediction), joinedload(PlantScan.reports))
        .filter(PlantScan.id == scan_id)
        .first()
    )
    if not s:
        raise HTTPException(status_code=404, detail="Scan record not found.")
    if s.user_id != user.id and user.role.name.lower() != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")

    for p_str in (
        s.stored_image_path,
        s.prediction.gradcam_path if s.prediction else None,
        *[r.file_path for r in s.reports],
    ):
        if p_str:
            try:
                fp = Path(p_str)
                if fp.exists():
                    fp.unlink()
            except Exception:
                pass
    db.delete(s)
    db.commit()
    return {"status": "ok", "deleted_scan_id": scan_id}


@router.get("/reports/{scan_id}")
def download_scan_pdf(scan_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    s = (
        db.query(PlantScan)
        .options(joinedload(PlantScan.prediction))
        .filter(PlantScan.id == scan_id)
        .first()
    )
    if not s or not s.prediction:
        raise HTTPException(status_code=404, detail="Scan or prediction not found.")
    if s.user_id != user.id and user.role.name.lower() != "admin":
        raise HTTPException(status_code=403, detail="Access denied.")

    d_info = db.query(DiseaseInfo).filter(DiseaseInfo.class_label == s.prediction.class_label).first()
    pdf_path = generate_scan_pdf(s, s.prediction, d_info)
    db.add(GeneratedReport(user_id=user.id, scan_id=s.id, format="pdf", file_path=str(pdf_path)))
    db.commit()
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"floraguard_report_{s.id}.pdf",
    )


@router.get("/files/{kind}/{filename}")
def serve_private_media(
    kind: str,
    filename: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if kind not in ("uploads", "gradcam"):
        raise HTTPException(status_code=404, detail="Invalid media category.")
    base_dir = settings.uploads_dir if kind == "uploads" else settings.gradcam_dir
    safe_name = Path(filename).name
    target = (base_dir / safe_name).resolve()
    if not str(target).startswith(str(base_dir.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="File not found.")

    # Verify user ownership unless admin
    if user.role.name.lower() != "admin":
        if kind == "uploads":
            owned = db.query(PlantScan).filter(
                PlantScan.user_id == user.id,
                PlantScan.stored_image_path.like(f"%{safe_name}"),
            ).first()
        else:
            owned = (
                db.query(PlantScan)
                .join(PredictionResult)
                .filter(
                    PlantScan.user_id == user.id,
                    PredictionResult.gradcam_path.like(f"%{safe_name}"),
                )
                .first()
            )
        if not owned:
            raise HTTPException(status_code=403, detail="Access denied to this file.")

    return FileResponse(str(target))


@router.get("/dashboard")
def get_dashboard_stats(
    user: Optional[User] = Depends(get_optional_user),
    db: Session = Depends(get_db),
):
    """Real database-backed dashboard analytics (never fabricated)."""
    q = db.query(PlantScan).options(joinedload(PlantScan.prediction))
    if user and user.role.name.lower() != "admin":
        q = q.filter(PlantScan.user_id == user.id)
    elif not user:
        # Anonymous visitors see catalog/model state with zero fake scan records
        return {
            "total_scans": 0,
            "healthy_count": 0,
            "diseased_count": 0,
            "uncertain_count": 0,
            "recent_predictions": [],
            "top_diseases": [],
            "crop_distribution": [],
            "daily_trends": [],
            "model_info": InferenceEngine.get_instance().get_model_info(),
            "encyclopedia_count": db.query(DiseaseInfo).count(),
            "authenticated": False,
        }

    scans = q.order_by(desc(PlantScan.created_at)).all()
    total = len(scans)
    healthy = sum(1 for s in scans if s.prediction and s.prediction.is_healthy)
    diseased = sum(1 for s in scans if s.prediction and not s.prediction.is_healthy)
    uncertain = sum(1 for s in scans if s.prediction and s.prediction.is_uncertain)

    disease_counter = Counter(
        f"{s.prediction.crop} — {s.prediction.disease}"
        for s in scans
        if s.prediction and not s.prediction.is_healthy
    )
    crop_counter = Counter(s.prediction.crop for s in scans if s.prediction)

    daily_map: dict[str, dict[str, int]] = {}
    for s in scans:
        if not s.prediction:
            continue
        day = s.created_at.strftime("%Y-%m-%d")
        bucket = daily_map.setdefault(day, {"date": day, "healthy": 0, "diseased": 0})
        if s.prediction.is_healthy:
            bucket["healthy"] += 1
        else:
            bucket["diseased"] += 1

    return {
        "total_scans": total,
        "healthy_count": healthy,
        "diseased_count": diseased,
        "uncertain_count": uncertain,
        "recent_predictions": [_serialize_scan(s) for s in scans[:6]],
        "top_diseases": [{"name": k, "count": v} for k, v in disease_counter.most_common(6)],
        "crop_distribution": [{"crop": k, "count": v} for k, v in crop_counter.most_common(8)],
        "daily_trends": sorted(daily_map.values(), key=lambda x: x["date"])[-14:],
        "model_info": InferenceEngine.get_instance().get_model_info(),
        "encyclopedia_count": db.query(DiseaseInfo).count(),
        "authenticated": True,
    }
