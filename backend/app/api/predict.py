"""Disease prediction, batch prediction, authentic Grad-CAM explanation, and assistant endpoints."""

from __future__ import annotations

import base64
import hashlib
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.database.session import get_db
from backend.app.models.db_models import AuditLog, DiseaseInfo, PlantScan, PredictionResult, User
from backend.app.schemas.api_schemas import AssistantQueryRequest
from backend.app.security.auth import (
    get_optional_user,
    read_and_validate_image_upload,
    save_private_upload,
)
from backend.app.services.assistant_service import answer_question
from ml.inference.engine import InferenceEngine

router = APIRouter(prefix="/api", tags=["Inference & Explainability"])


def _enrich_disease_info(db: Session, class_label: str, language: str = "en") -> dict | None:
    d = db.query(DiseaseInfo).filter(DiseaseInfo.class_label == class_label).first()
    if not d:
        return None
    tr = (d.translations or {}).get(language, {}) if language in ("te", "hi") else {}
    return {
        "id": d.id,
        "class_label": d.class_label,
        "crop": tr.get("crop", d.crop_name),
        "disease": tr.get("disease", d.disease_name),
        "is_healthy": d.is_healthy,
        "pathogen_type": d.pathogen_type,
        "pathogen_name": d.pathogen_name,
        "description": tr.get("description", d.description),
        "symptoms": d.symptoms or [],
        "causes": d.causes or [],
        "prevention": d.prevention or [],
        "management": d.management or [],
        "references": d.references or [],
        "translations": d.translations or {},
    }


def _persist_scan(
    db: Session,
    user: User,
    orig_name: str,
    ext: str,
    raw_bytes: bytes,
    meta: dict,
    pred_result: dict,
    save_image: bool,
    gradcam_overlay_b64: Optional[str] = None,
    notes: Optional[str] = None,
) -> PlantScan:
    stored_path = None
    if save_image:
        saved = save_private_upload(raw_bytes, ext, settings.uploads_dir)
        stored_path = str(saved)

    gradcam_file_path = None
    if save_image and gradcam_overlay_b64 and gradcam_overlay_b64.startswith("data:image/png;base64,"):
        b64_data = gradcam_overlay_b64.split(",", 1)[1]
        gp = settings.gradcam_dir / f"{uuid.uuid4().hex}.png"
        gp.write_bytes(base64.b64decode(b64_data))
        gradcam_file_path = str(gp)

    d_info = db.query(DiseaseInfo).filter(DiseaseInfo.class_label == pred_result["predicted_class_label"]).first()
    scan = PlantScan(
        user_id=user.id,
        original_filename=orig_name,
        stored_image_path=stored_path,
        image_saved=bool(stored_path),
        content_type=f"image/{ext.lstrip('.').replace('jpg', 'jpeg')}",
        width=int(meta.get("width", 0)),
        height=int(meta.get("height", 0)),
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        notes=notes[:500] if notes else None,
    )
    db.add(scan)
    db.flush()

    db.add(
        PredictionResult(
            scan_id=scan.id,
            disease_info_id=d_info.id if d_info else None,
            class_label=pred_result["predicted_class_label"],
            crop=pred_result["crop"],
            disease=pred_result["disease"],
            is_healthy=bool(pred_result["is_healthy"]),
            confidence=float(pred_result["confidence"]),
            entropy=float(pred_result["entropy"]),
            is_uncertain=bool(pred_result["is_uncertain"]),
            top_k_json=pred_result["top_predictions"],
            quality_json=pred_result["quality_check"],
            severity_json=pred_result.get("severity_estimate"),
            gradcam_path=gradcam_file_path,
            model_version=str(pred_result["model_version"]),
            inference_engine=str(pred_result["inference_engine"]),
            inference_time_ms=float(pred_result["inference_time_ms"]),
        )
    )
    db.add(
        AuditLog(
            user_id=user.id,
            action="predict.single",
            entity_type="plant_scan",
            entity_id=str(scan.id),
            details_json={"class_label": pred_result["predicted_class_label"], "image_saved": bool(stored_path)},
        )
    )
    db.commit()
    db.refresh(scan)
    return scan


@router.post("/predict")
async def predict_single(
    file: UploadFile = File(...),
    save_to_history: bool = Form(True),
    save_image: Optional[bool] = Form(None),
    include_gradcam: bool = Form(False),
    gradcam_alpha: float = Form(0.45),
    use_tta: bool = Form(False),
    language: str = Form("en"),
    notes: Optional[str] = Form(None),
    user: Optional[User] = Depends(get_optional_user),
    db: Session = Depends(get_db),
):
    orig_name, ext, raw_bytes, pil_img, meta = await read_and_validate_image_upload(file)
    engine = InferenceEngine.get_instance()
    result = engine.predict(pil_img, include_severity=True, use_tta=bool(use_tta))

    if result.get("status") == "model_not_trained":
        return {
            **result,
            "filename": orig_name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "scan_id": None,
            "disease_info": None,
            "gradcam": None,
        }

    gradcam_payload = None
    if include_gradcam:
        try:
            gradcam_payload = engine.explain(
                pil_img,
                class_index=int(result["predicted_class_index"]),
                alpha=float(gradcam_alpha),
            )
        except Exception as exc:
            gradcam_payload = {"status": "error", "message": f"Grad-CAM failed: {exc}"}

    disease_info = _enrich_disease_info(db, result["predicted_class_label"], language=language)
    scan_id = None
    if user is not None and save_to_history:
        should_save_img = (
            bool(save_image)
            if save_image is not None
            else bool(user.preferences.save_images_by_default if user.preferences else settings.SAVE_UPLOADED_IMAGES_DEFAULT)
        )
        scan = _persist_scan(
            db=db,
            user=user,
            orig_name=orig_name,
            ext=ext,
            raw_bytes=raw_bytes,
            meta=meta,
            pred_result=result,
            save_image=should_save_img,
            gradcam_overlay_b64=gradcam_payload.get("overlay_png_base64") if isinstance(gradcam_payload, dict) else None,
            notes=notes,
        )
        scan_id = scan.id

    return {
        **result,
        "filename": orig_name,
        "image_metadata": meta,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "scan_id": scan_id,
        "disease_info": disease_info,
        "gradcam": gradcam_payload,
        "saved_to_history": scan_id is not None,
    }


@router.post("/predict/batch")
async def predict_batch(
    files: List[UploadFile] = File(...),
    save_to_history: bool = Form(True),
    language: str = Form("en"),
    user: Optional[User] = Depends(get_optional_user),
    db: Session = Depends(get_db),
):
    if len(files) > 12:
        raise HTTPException(status_code=400, detail="Maximum 12 images allowed per batch request.")
    engine = InferenceEngine.get_instance()
    results = []
    for f in files:
        try:
            orig_name, ext, raw_bytes, pil_img, meta = await read_and_validate_image_upload(f)
            res = engine.predict(pil_img, include_severity=True)
            if res.get("status") == "model_not_trained":
                results.append({"filename": orig_name, **res})
                continue
            d_info = _enrich_disease_info(db, res["predicted_class_label"], language=language)
            scan_id = None
            if user is not None and save_to_history:
                should_save_img = bool(
                    user.preferences.save_images_by_default
                    if user.preferences
                    else settings.SAVE_UPLOADED_IMAGES_DEFAULT
                )
                scan = _persist_scan(db, user, orig_name, ext, raw_bytes, meta, res, should_save_img)
                scan_id = scan.id
            results.append(
                {
                    "filename": orig_name,
                    "scan_id": scan_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    **res,
                    "disease_info": d_info,
                }
            )
        except HTTPException as exc:
            results.append({"filename": f.filename or "unknown", "status": "error", "message": exc.detail})
    return {"count": len(results), "results": results}


@router.post("/explain")
async def explain_prediction(
    file: UploadFile = File(...),
    class_index: Optional[int] = Form(None),
    alpha: float = Form(0.45),
):
    orig_name, _, _, pil_img, meta = await read_and_validate_image_upload(file)
    engine = InferenceEngine.get_instance()
    result = engine.explain(pil_img, class_index=class_index, alpha=float(alpha))
    return {"filename": orig_name, "image_metadata": meta, **result}


@router.post("/assistant")
def query_assistant(payload: AssistantQueryRequest, db: Session = Depends(get_db)):
    return answer_question(db, payload.query, language=payload.language)
