"""Model analytics, dataset management, centralized training, and federated learning endpoints."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import threading
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy import desc
from sqlalchemy.orm import Session, joinedload

from backend.app.config import PROJECT_ROOT, settings
from backend.app.database.session import get_db
from backend.app.models.db_models import (
    DatasetRecord,
    FederatedClient,
    FederatedRound,
    TrainingJob,
    User,
)
from backend.app.schemas.api_schemas import (
    DatasetDownloadRequest,
    FederatedStartRequest,
    TrainingStartRequest,
)
from backend.app.security.auth import require_roles
from backend.app.services.job_manager import job_manager
from ml.federated.orchestrator import PRIVACY_DISCLAIMER
from ml.inference.engine import InferenceEngine

router = APIRouter(prefix="/api", tags=["Model Analytics, Training & Federated Learning"])

ALLOWED_ARTIFACTS = {
    "confusion_matrix.png",
    "confusion_matrix_smoke.png",
    "accuracy_curve.png",
    "loss_curve.png",
    "calibration_curve.png",
    "eda_class_distribution.png",
    "eda_sample_grid.png",
    "eda_pixel_distribution.png",
    "model_summary.txt",
    "model_summary_smoke.txt",
}


def _artifacts_dir() -> Path:
    return Path(settings.ARTIFACTS_DIR)


@router.get("/model/info")
def get_model_info():
    return InferenceEngine.get_instance().get_model_info()


@router.get("/model/metrics")
def get_model_metrics():
    art = _artifacts_dir()
    metrics_file = art / "metrics.json"
    smoke_metrics_file = art / "metrics_smoke.json"
    is_smoke_fallback = False

    if metrics_file.exists():
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    elif smoke_metrics_file.exists():
        metrics = json.loads(smoke_metrics_file.read_text(encoding="utf-8"))
        is_smoke_fallback = True
    else:
        return {
            "status": "no_metrics",
            "message": "No evaluation metrics found yet. Train and evaluate MobileNetV2 to populate real analytics.",
            "metrics": None,
            "training_history": [],
            "classification_report": [],
            "available_artifacts": [],
            "export_report": None,
            "benchmark_results": None,
            "centralized_vs_federated": None,
        }

    # Load real training history CSV
    hist_path = art / ("training_history_smoke.csv" if is_smoke_fallback else "training_history.csv")
    history = []
    if hist_path.exists():
        with open(hist_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                parsed = {}
                for k, v in row.items():
                    if k == "stage":
                        parsed[k] = v
                    else:
                        try:
                            parsed[k] = float(v)
                        except (TypeError, ValueError):
                            parsed[k] = None
                history.append(parsed)

    # Load per-class report CSV
    rep_path = art / ("classification_report_smoke.csv" if is_smoke_fallback else "classification_report.csv")
    class_report = []
    if rep_path.exists():
        with open(rep_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                class_report.append(row)

    available = [name for name in sorted(ALLOWED_ARTIFACTS) if (art / name).exists()]
    export_rep = json.loads((art / "export_report.json").read_text(encoding="utf-8")) if (art / "export_report.json").exists() else None
    bench_rep = json.loads((art / "benchmark_results.json").read_text(encoding="utf-8")) if (art / "benchmark_results.json").exists() else None
    cvf_rep = json.loads((art / "centralized_vs_federated.json").read_text(encoding="utf-8")) if (art / "centralized_vs_federated.json").exists() else None
    eda_rep = json.loads((art / "eda_summary.json").read_text(encoding="utf-8")) if (art / "eda_summary.json").exists() else None
    cal_rep = json.loads((art / "calibration.json").read_text(encoding="utf-8")) if (art / "calibration.json").exists() else None
    opt_rep = json.loads((art / "optimization_comparison.json").read_text(encoding="utf-8")) if (art / "optimization_comparison.json").exists() else None
    tta_rep = json.loads((art / "tta_benchmark.json").read_text(encoding="utf-8")) if (art / "tta_benchmark.json").exists() else None
    audit_rep = json.loads((art / "label_noise_audit.json").read_text(encoding="utf-8")) if (art / "label_noise_audit.json").exists() else None

    return {
        "status": "ok",
        "is_smoke_test": is_smoke_fallback or bool(metrics.get("is_smoke_test", False)),
        "metrics": metrics,
        "training_history": history,
        "classification_report": class_report,
        "available_artifacts": available,
        "export_report": export_rep,
        "benchmark_results": bench_rep,
        "centralized_vs_federated": cvf_rep,
        "eda_summary": eda_rep,
        "calibration": cal_rep,
        "optimization_comparison": opt_rep,
        "tta_benchmark": tta_rep,
        "label_noise_audit": audit_rep,
    }


@router.get("/model/artifacts/{filename}")
def get_model_artifact(filename: str):
    if filename not in ALLOWED_ARTIFACTS:
        raise HTTPException(status_code=404, detail="Artifact not allowed or not found.")
    path = (_artifacts_dir() / filename).resolve()
    if not path.exists():
        raise HTTPException(status_code=404, detail="Artifact has not been generated yet.")
    return FileResponse(str(path))


@router.get("/datasets")
def list_datasets(db: Session = Depends(get_db)):
    records = db.query(DatasetRecord).order_by(DatasetRecord.id.asc()).all()
    items = []
    for r in records:
        p = Path(r.local_path) if r.local_path else None
        if p and p.exists():
            class_dirs = [d for d in p.iterdir() if d.is_dir() and not d.name.startswith(".")]
            # Handle train/test split folder structure (e.g., PlantDoc)
            if (p / "train").exists() or (p / "test").exists():
                cnt = sum(1 for f in p.rglob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
                train_dirs = [d for d in (p / "train").iterdir() if d.is_dir()] if (p / "train").exists() else []
                r.class_count = len(train_dirs) or len(class_dirs)
            else:
                cnt = sum(1 for f in p.rglob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
                r.class_count = len(class_dirs)
            r.image_count = cnt
            r.status = "ready" if cnt > 0 else "empty"
        else:
            r.status = "not_downloaded"
        items.append(
            {
                "id": r.id,
                "name": r.name,
                "source_url": r.source_url,
                "local_path": r.local_path,
                "status": r.status,
                "image_count": r.image_count,
                "class_count": r.class_count,
                "description": r.description,
                "updated_at": r.updated_at.isoformat(),
            }
        )
    db.commit()
    manifest_ready = (Path(settings.DATASETS_DIR) / "processed" / "dataset_manifest.csv").exists()
    split_sum = (
        json.loads((_artifacts_dir() / "split_summary.json").read_text(encoding="utf-8"))
        if (_artifacts_dir() / "split_summary.json").exists()
        else None
    )
    return {"datasets": items, "manifest_ready": manifest_ready, "split_summary": split_sum}


@router.post("/datasets/download")
def trigger_dataset_download(
    payload: DatasetDownloadRequest,
    user: User = Depends(require_roles(["admin", "researcher"])),
):
    script = PROJECT_ROOT / "scripts" / "download_datasets.py"
    if not script.exists():
        raise HTTPException(status_code=500, detail="Download script missing.")

    def _run():
        subprocess.run(
            [sys.executable, str(script), "--dataset", payload.dataset, "--source", payload.source],
            cwd=str(PROJECT_ROOT),
            check=False,
        )

    threading.Thread(target=_run, daemon=True, name="fg-dataset-download").start()
    return {
        "status": "started",
        "message": f"Background download triggered for '{payload.dataset}' via '{payload.source}'.",
    }


@router.post("/training/start")
def start_training(
    payload: TrainingStartRequest,
    user: User = Depends(require_roles(["admin", "researcher"])),
):
    try:
        job = job_manager.start_centralized(user.id, payload.model_dump())
        return {"status": "started", "job_id": job.id, "mode": job.mode}
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/training/status")
def get_training_status(db: Session = Depends(get_db)):
    job = (
        db.query(TrainingJob)
        .options(joinedload(TrainingJob.metrics))
        .filter(TrainingJob.mode == "centralized")
        .order_by(desc(TrainingJob.created_at))
        .first()
    )
    if not job:
        return {
            "status": "idle",
            "job": None,
            "is_busy": job_manager.is_busy(),
            "message": "No centralized training job has been started yet.",
        }
    return {
        "status": job.status,
        "is_busy": job_manager.is_busy(),
        "job": {
            "id": job.id,
            "status": job.status,
            "stage": job.stage,
            "current_epoch": job.current_epoch,
            "total_epochs": job.total_epochs,
            "config": job.config_json,
            "logs": job.logs_json or [],
            "error_message": job.error_message,
            "started_at": job.started_at.isoformat() if job.started_at else None,
            "finished_at": job.finished_at.isoformat() if job.finished_at else None,
            "metrics": [
                {
                    "epoch": m.epoch,
                    "stage": m.stage,
                    "loss": m.loss,
                    "accuracy": m.accuracy,
                    "val_loss": m.val_loss,
                    "val_accuracy": m.val_accuracy,
                    "val_macro_f1": m.val_macro_f1,
                }
                for m in sorted(job.metrics, key=lambda x: x.id)
            ],
        },
    }


@router.post("/training/cancel")
def cancel_training(user: User = Depends(require_roles(["admin", "researcher"]))):
    stopped = job_manager.cancel_active()
    return {"status": "cancelling" if stopped else "idle", "cancelled": stopped}


@router.post("/training/resume")
def resume_training(user: User = Depends(require_roles(["admin", "researcher"])), db: Session = Depends(get_db)):
    last_job = (
        db.query(TrainingJob)
        .filter(TrainingJob.mode == "centralized")
        .order_by(desc(TrainingJob.created_at))
        .first()
    )
    ckpt = Path(settings.CHECKPOINTS_DIR) / "mobilenetv2_primary" / "stage1_best.keras"
    if not last_job or not ckpt.exists():
        raise HTTPException(
            status_code=404,
            detail="No resumable checkpoint found. Start a new training run instead.",
        )
    cfg = dict(last_job.config_json or {})
    cfg["resume_checkpoint"] = str(ckpt)
    try:
        job = job_manager.start_centralized(user.id, cfg)
        return {"status": "resumed", "job_id": job.id, "checkpoint": str(ckpt)}
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/federated/start")
def start_federated(
    payload: FederatedStartRequest,
    user: User = Depends(require_roles(["admin", "researcher"])),
):
    try:
        job = job_manager.start_federated(user.id, payload.model_dump())
        return {"status": "started", "job_id": job.id, "mode": "federated"}
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/federated/cancel")
def cancel_federated(user: User = Depends(require_roles(["admin", "researcher"]))):
    stopped = job_manager.cancel_active()
    return {"status": "cancelling" if stopped else "idle", "cancelled": stopped}


@router.get("/federated/status")
def get_federated_status(db: Session = Depends(get_db)):
    job = (
        db.query(TrainingJob)
        .filter(TrainingJob.mode == "federated")
        .order_by(desc(TrainingJob.created_at))
        .first()
    )
    if not job:
        return {
            "status": "idle",
            "mode": "local_simulation",
            "privacy_disclaimer": PRIVACY_DISCLAIMER,
            "job": None,
            "is_busy": job_manager.is_busy(),
        }
    return {
        "status": job.status,
        "mode": "local_simulation",
        "privacy_disclaimer": PRIVACY_DISCLAIMER,
        "is_busy": job_manager.is_busy(),
        "job": {
            "id": job.id,
            "status": job.status,
            "stage": job.stage,
            "current_round": job.current_epoch,
            "total_rounds": job.total_epochs,
            "config": job.config_json,
            "logs": job.logs_json or [],
            "error_message": job.error_message,
            "started_at": job.started_at.isoformat() if job.started_at else None,
            "finished_at": job.finished_at.isoformat() if job.finished_at else None,
        },
    }


@router.get("/federated/clients")
def get_federated_clients(db: Session = Depends(get_db)):
    clients = db.query(FederatedClient).order_by(FederatedClient.client_id.asc()).all()
    return {
        "mode": "local_simulation",
        "clients": [
            {
                "client_id": c.client_id,
                "display_name": c.display_name,
                "sample_count": c.sample_count,
                "unique_classes": c.unique_classes,
                "status": c.status,
                "last_seen_at": c.last_seen_at.isoformat() if c.last_seen_at else None,
            }
            for c in clients
        ],
    }


@router.get("/federated/metrics")
def get_federated_metrics(db: Session = Depends(get_db)):
    art = _artifacts_dir()
    fed_json = art / "federated_metrics.json"
    fed_smoke = art / "federated_metrics_smoke.json"
    if fed_json.exists():
        data = json.loads(fed_json.read_text(encoding="utf-8"))
        return {"status": "ok", "source": "artifact", **data}
    if fed_smoke.exists():
        data = json.loads(fed_smoke.read_text(encoding="utf-8"))
        return {"status": "ok", "source": "artifact_smoke", **data}

    # Check DB rounds if run via API
    latest_job = (
        db.query(TrainingJob)
        .filter(TrainingJob.mode == "federated")
        .order_by(desc(TrainingJob.created_at))
        .first()
    )
    if latest_job:
        rounds = (
            db.query(FederatedRound)
            .options(joinedload(FederatedRound.client_metrics))
            .filter(FederatedRound.job_id == latest_job.id)
            .order_by(FederatedRound.round_number.asc())
            .all()
        )
        return {
            "status": "ok" if rounds else "idle",
            "mode": "local_simulation",
            "privacy_disclaimer": PRIVACY_DISCLAIMER,
            "rounds_completed": len(rounds),
            "num_rounds_planned": latest_job.total_epochs,
            "rounds": [
                {
                    "round": r.round_number,
                    "phase": r.phase,
                    "learning_rate": r.learning_rate,
                    "global_val_accuracy": r.global_val_accuracy,
                    "global_val_loss": r.global_val_loss,
                    "communication_mb": r.communication_mb,
                    "duration_seconds": r.duration_seconds,
                    "aggregation": r.aggregation_json,
                    "clients": [
                        {
                            "client_id": cm.client_id,
                            "sample_count": cm.sample_count,
                            "local_train_accuracy": cm.local_train_accuracy,
                            "local_train_loss": cm.local_train_loss,
                            "val_accuracy": cm.val_accuracy,
                            "val_loss": cm.val_loss,
                            "update_l2_norm": cm.update_l2_norm,
                            "duration_seconds": cm.duration_seconds,
                            "status": cm.status,
                        }
                        for cm in r.client_metrics
                    ],
                }
                for r in rounds
            ],
        }

    return {
        "status": "idle",
        "mode": "local_simulation",
        "privacy_disclaimer": PRIVACY_DISCLAIMER,
        "rounds_completed": 0,
        "rounds": [],
    }
