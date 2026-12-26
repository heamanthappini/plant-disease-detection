"""Background training & federated learning job orchestrator with WebSocket event broadcast."""

from __future__ import annotations

import asyncio
import threading
import traceback
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Set

from backend.app.database.session import SessionLocal
from backend.app.models.db_models import (
    ClientTrainingMetric,
    FederatedClient,
    FederatedRound,
    TrainingJob,
    TrainingMetric,
)
from ml.federated.orchestrator import FederatedConfig, run_federated_training
from ml.inference.engine import InferenceEngine
from ml.training.trainer import TrainingConfig, train_mobilenetv2


class WebSocketBroadcaster:
    """Thread-safe pub/sub hub pushing live backend training events to WS/SSE listeners."""

    def __init__(self) -> None:
        self._clients: Set[asyncio.Queue] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._lock = threading.Lock()

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        with self._lock:
            self._clients.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._clients.discard(q)

    def publish_from_thread(self, event: Dict[str, Any]) -> None:
        with self._lock:
            targets = list(self._clients)
        if not targets or self._loop is None or self._loop.is_closed():
            return
        for q in targets:
            try:
                self._loop.call_soon_threadsafe(_safe_put, q, event)
            except Exception:
                pass


def _safe_put(q: asyncio.Queue, item: Any) -> None:
    if q.full():
        try:
            q.get_nowait()
        except Exception:
            pass
    try:
        q.put_nowait(item)
    except Exception:
        pass


class JobManager:
    """Manages at most one active centralized or federated training worker at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._active_thread: Optional[threading.Thread] = None
        self._active_job_id: Optional[int] = None
        self._active_mode: Optional[str] = None
        self.training_bus = WebSocketBroadcaster()
        self.federated_bus = WebSocketBroadcaster()

    def is_busy(self) -> bool:
        with self._lock:
            return self._active_thread is not None and self._active_thread.is_alive()

    def cancel_active(self) -> bool:
        with self._lock:
            if self._active_thread is None or not self._active_thread.is_alive():
                return False
            self._cancel_event.set()
            return True

    def start_centralized(self, user_id: Optional[int], cfg_dict: Dict[str, Any]) -> TrainingJob:
        with self._lock:
            if self._active_thread is not None and self._active_thread.is_alive():
                raise RuntimeError("Another training job is already running.")
            self._cancel_event.clear()

            db = SessionLocal()
            try:
                total_epochs = int(cfg_dict.get("stage1_epochs", 12)) + int(cfg_dict.get("stage2_epochs", 25))
                job = TrainingJob(
                    user_id=user_id,
                    mode="centralized",
                    status="running",
                    stage="initializing",
                    current_epoch=0,
                    total_epochs=total_epochs,
                    config_json=cfg_dict,
                    logs_json=[f"[{datetime.now(timezone.utc).isoformat()}] Centralized MobileNetV2 job queued."],
                    started_at=datetime.now(timezone.utc),
                )
                db.add(job)
                db.commit()
                db.refresh(job)
                job_id = job.id
            finally:
                db.close()

            self._active_job_id = job_id
            self._active_mode = "centralized"
            t = threading.Thread(
                target=self._run_centralized_worker,
                args=(job_id, cfg_dict),
                daemon=True,
                name=f"fg-train-{job_id}",
            )
            self._active_thread = t
            t.start()
            return job

    def _run_centralized_worker(self, job_id: int, cfg_dict: Dict[str, Any]) -> None:
        def _on_progress(payload: Dict[str, Any]) -> None:
            db = SessionLocal()
            try:
                job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
                if not job:
                    return
                stage = str(payload.get("stage", job.stage or ""))
                job.stage = stage
                msg = payload.get("message")
                logs = list(job.logs_json or [])
                if msg:
                    logs.append(f"[{stage}] {msg}")
                if "epoch" in payload:
                    ep = int(payload["epoch"])
                    job.current_epoch = ep
                    metrics = payload.get("metrics", {})
                    db.add(
                        TrainingMetric(
                            job_id=job_id,
                            epoch=ep,
                            stage=stage,
                            loss=metrics.get("loss"),
                            accuracy=metrics.get("accuracy"),
                            val_loss=metrics.get("val_loss"),
                            val_accuracy=metrics.get("val_accuracy"),
                            val_macro_f1=metrics.get("val_macro_f1"),
                        )
                    )
                    logs.append(
                        f"[{stage}] Epoch {ep} | val_acc={metrics.get('val_accuracy', 0):.4f} "
                        f"| val_macro_f1={metrics.get('val_macro_f1', 0):.4f}"
                    )
                job.logs_json = logs[-200:]
                db.commit()
            finally:
                db.close()
            self.training_bus.publish_from_thread({"job_id": job_id, **payload})

        try:
            cfg = TrainingConfig(**{k: v for k, v in cfg_dict.items() if k in TrainingConfig.__dataclass_fields__})
            train_mobilenetv2(
                cfg,
                progress_callback=_on_progress,
                cancel_check=self._cancel_event.is_set,
            )
            cancelled = self._cancel_event.is_set()
            db = SessionLocal()
            try:
                job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
                if job:
                    job.status = "cancelled" if cancelled else "completed"
                    job.stage = "done"
                    job.finished_at = datetime.now(timezone.utc)
                    logs = list(job.logs_json or [])
                    logs.append(f"Job {job.status}.")
                    job.logs_json = logs[-200:]
                    db.commit()
            finally:
                db.close()
            if not cancelled:
                InferenceEngine.get_instance().load_if_available(force_reload=True)
            self.training_bus.publish_from_thread(
                {"job_id": job_id, "event": "finished", "status": "cancelled" if cancelled else "completed"}
            )
        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
            db = SessionLocal()
            try:
                job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
                if job:
                    job.status = "failed"
                    job.error_message = err_text
                    job.finished_at = datetime.now(timezone.utc)
                    logs = list(job.logs_json or [])
                    logs.append(f"ERROR: {err_text}")
                    job.logs_json = logs[-200:]
                    db.commit()
            finally:
                db.close()
            self.training_bus.publish_from_thread(
                {"job_id": job_id, "event": "failed", "error": err_text, "trace": traceback.format_exc()[-500:]}
            )

    def start_federated(self, user_id: Optional[int], cfg_dict: Dict[str, Any]) -> TrainingJob:
        with self._lock:
            if self._active_thread is not None and self._active_thread.is_alive():
                raise RuntimeError("Another training job is already running.")
            self._cancel_event.clear()

            db = SessionLocal()
            try:
                rounds = int(cfg_dict.get("num_rounds", 10))
                job = TrainingJob(
                    user_id=user_id,
                    mode="federated",
                    status="running",
                    stage="initializing",
                    current_epoch=0,
                    total_epochs=rounds,
                    config_json=cfg_dict,
                    logs_json=[f"[{datetime.now(timezone.utc).isoformat()}] Federated FedAvg job queued."],
                    started_at=datetime.now(timezone.utc),
                )
                db.add(job)
                db.commit()
                db.refresh(job)
                job_id = job.id
            finally:
                db.close()

            self._active_job_id = job_id
            self._active_mode = "federated"
            t = threading.Thread(
                target=self._run_federated_worker,
                args=(job_id, cfg_dict),
                daemon=True,
                name=f"fg-fed-{job_id}",
            )
            self._active_thread = t
            t.start()
            return job

    def _run_federated_worker(self, job_id: int, cfg_dict: Dict[str, Any]) -> None:
        def _on_event(ev: Dict[str, Any]) -> None:
            event_type = ev.get("event")
            db = SessionLocal()
            try:
                job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
                if not job:
                    return
                logs = list(job.logs_json or [])
                if event_type == "client_training":
                    cid = str(ev.get("client_id"))
                    fc = db.query(FederatedClient).filter(FederatedClient.client_id == cid).first()
                    if fc:
                        fc.status = "training"
                        fc.sample_count = int(ev.get("samples", fc.sample_count))
                        fc.last_seen_at = datetime.now(timezone.utc)
                    logs.append(f"[R{ev.get('round')}] Training {cid} ({ev.get('samples')} samples)")
                elif event_type == "client_done":
                    cid = str(ev.get("client_id"))
                    fc = db.query(FederatedClient).filter(FederatedClient.client_id == cid).first()
                    if fc:
                        fc.status = "synced"
                        fc.last_seen_at = datetime.now(timezone.utc)
                elif event_type == "aggregating":
                    job.stage = "aggregating"
                    logs.append(f"[R{ev.get('round')}] Weighted FedAvg aggregation running...")
                elif event_type == "round_complete":
                    rnum = int(ev["round"])
                    job.current_epoch = rnum
                    job.stage = str(ev.get("phase", "head_training"))
                    fr = FederatedRound(
                        job_id=job_id,
                        round_number=rnum,
                        phase=str(ev.get("phase", "head_training")),
                        learning_rate=float(ev.get("learning_rate", 0.001)),
                        global_val_accuracy=ev.get("global_val_accuracy"),
                        global_val_loss=ev.get("global_val_loss"),
                        communication_mb=float(ev.get("communication_mb", 0.0)),
                        duration_seconds=float(ev.get("duration_seconds", 0.0)),
                        aggregation_json=ev.get("aggregation", {}),
                    )
                    db.add(fr)
                    db.flush()
                    for cm in ev.get("clients", []):
                        db.add(
                            ClientTrainingMetric(
                                round_id=fr.id,
                                client_id=str(cm.get("client_id")),
                                sample_count=int(cm.get("sample_count", 0)),
                                local_train_accuracy=cm.get("local_train_accuracy"),
                                local_train_loss=cm.get("local_train_loss"),
                                val_accuracy=cm.get("val_accuracy"),
                                val_loss=cm.get("val_loss"),
                                update_l2_norm=cm.get("update_l2_norm"),
                                duration_seconds=float(cm.get("duration_seconds", 0.0)),
                                status=str(cm.get("status", "completed")),
                            )
                        )
                    logs.append(
                        f"[R{rnum}] Complete | global_val_acc={ev.get('global_val_accuracy', 0):.4f} "
                        f"| comm={ev.get('communication_mb', 0):.2f} MB"
                    )
                job.logs_json = logs[-200:]
                db.commit()
            finally:
                db.close()
            self.federated_bus.publish_from_thread({"job_id": job_id, **ev})

        try:
            cfg = FederatedConfig(**{k: v for k, v in cfg_dict.items() if k in FederatedConfig.__dataclass_fields__})
            run_federated_training(
                cfg,
                progress_callback=_on_event,
                cancel_check=self._cancel_event.is_set,
            )
            cancelled = self._cancel_event.is_set()
            db = SessionLocal()
            try:
                job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
                if job:
                    job.status = "cancelled" if cancelled else "completed"
                    job.stage = "done"
                    job.finished_at = datetime.now(timezone.utc)
                    db.commit()
                for fc in db.query(FederatedClient).all():
                    fc.status = "idle"
                db.commit()
            finally:
                db.close()
            self.federated_bus.publish_from_thread(
                {"job_id": job_id, "event": "finished", "status": "cancelled" if cancelled else "completed"}
            )
        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
            db = SessionLocal()
            try:
                job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
                if job:
                    job.status = "failed"
                    job.error_message = err_text
                    job.finished_at = datetime.now(timezone.utc)
                    db.commit()
                for fc in db.query(FederatedClient).all():
                    fc.status = "idle"
                db.commit()
            finally:
                db.close()
            self.federated_bus.publish_from_thread({"job_id": job_id, "event": "failed", "error": err_text})


job_manager = JobManager()
