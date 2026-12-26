"""FloraGuard AI — FastAPI Main Application Entrypoint."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.requests import Request
from starlette.responses import StreamingResponse

from backend.app.api import admin, auth, catalog, ml_ops, predict
from backend.app.config import settings
from backend.app.database.session import Base, SessionLocal, engine
from backend.app.services.job_manager import job_manager
from backend.app.services.seed_service import seed_database
from ml.inference.engine import InferenceEngine

limiter = Limiter(key_func=get_remote_address, default_limits=[f"{settings.RATE_LIMIT_PER_MINUTE}/minute"])


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Ensure database schema exists and seed idempotent reference catalog
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_database(db)
    finally:
        db.close()

    # Bind event loop for thread-safe WebSocket broadcasts
    loop = asyncio.get_running_loop()
    job_manager.training_bus.attach_loop(loop)
    job_manager.federated_bus.attach_loop(loop)

    # Attempt non-blocking model warm load if a trained checkpoint exists
    try:
        InferenceEngine.get_instance().load_if_available()
    except Exception:
        pass
    yield


app = FastAPI(
    title="FloraGuard AI API",
    description=(
        "Intelligent Plant Disease Detection Using MobileNetV2 and Optional Federated Learning. "
        "Official academic title: Plant Disease Detection Using MobileNetV2."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.exception_handler(Exception)
async def sanitized_exception_handler(_request: Request, exc: Exception):
    if settings.DEBUG:
        detail = f"{type(exc).__name__}: {exc}"
    else:
        detail = "An unexpected internal server error occurred."
    return JSONResponse(status_code=500, content={"detail": detail})


# Mount routers
app.include_router(auth.router)
app.include_router(predict.router)
app.include_router(catalog.router)
app.include_router(ml_ops.router)
app.include_router(admin.router)


@app.get("/", tags=["Health"])
def root():
    return {
        "name": settings.APP_NAME,
        "status": "running",
        "docs": "/docs",
        "health": "/api/health",
    }


@app.get("/api/health", tags=["Health"])
def health():
    return {"status": "ok", "app": settings.APP_NAME, "env": settings.APP_ENV}


@app.get("/api/ready", tags=["Health"])
def ready():
    info = InferenceEngine.get_instance().get_model_info()
    return {
        "status": "ready",
        "database": "connected",
        "model_status": info["status"],
        "inference_engine": info["engine"],
    }


@app.websocket("/ws/training")
async def ws_training(websocket: WebSocket):
    await websocket.accept()
    q = job_manager.training_bus.subscribe()
    try:
        while True:
            event = await q.get()
            await websocket.send_json(event)
    except WebSocketDisconnect:
        pass
    finally:
        job_manager.training_bus.unsubscribe(q)


@app.websocket("/ws/federated")
async def ws_federated(websocket: WebSocket):
    await websocket.accept()
    q = job_manager.federated_bus.subscribe()
    try:
        while True:
            event = await q.get()
            await websocket.send_json(event)
    except WebSocketDisconnect:
        pass
    finally:
        job_manager.federated_bus.unsubscribe(q)


@app.get("/api/events/federated", tags=["Model Analytics, Training & Federated Learning"])
async def sse_federated():
    """Server-Sent Events fallback for real-time Federated Learning status."""
    q = job_manager.federated_bus.subscribe()

    async def _gen():
        try:
            while True:
                ev = await asyncio.wait_for(q.get(), timeout=20.0)
                yield f"data: {json.dumps(ev)}\n\n"
        except asyncio.TimeoutError:
            yield ": keep-alive\n\n"
        finally:
            job_manager.federated_bus.unsubscribe(q)

    return StreamingResponse(_gen(), media_type="text/event-stream")
