# Deployment Guide — FloraGuard AI

> **Important:** Always perform full MobileNetV2 training locally or on a dedicated GPU machine (e.g., WSL2/Linux GPU, Colab, Kaggle). Do **not** run full training inside lightweight free web-hosting containers.

## 1. Local Docker Compose (Recommended Production Simulation)

```bash
export SECRET_KEY="$(openssl rand -hex 32)"
export POSTGRES_PASSWORD="your-strong-db-password"
docker compose up --build -d
```

- Frontend (Nginx): `http://localhost`
- Backend API & Swagger: `http://localhost:8000/docs`
- PostgreSQL 16: internal service `db:5432`

## 2. Frontend Deployment (Vercel)

1. Import repository in Vercel with **Root Directory** = `frontend`.
2. Framework preset: **Vite** (`frontend/vercel.json` handles SPA rewrites and asset caching).
3. Configure environment variables:
   - `VITE_API_BASE_URL` = `https://your-backend.onrender.com`
   - `VITE_WS_BASE_URL` = `wss://your-backend.onrender.com`

## 3. Backend Deployment (Render / Railway)

- Use `render.yaml` (Docker runtime, `/api/health` check, managed PostgreSQL).
- Minimum recommended memory: **2 GB RAM** (TensorFlow + MobileNetV2 inference singleton; `--workers 1`). For tight RAM plans (<1 GB), export TFLite/ONNX and set `INFERENCE_ENGINE=onnx` or `tflite`.
- Required env vars: `SECRET_KEY`, `DATABASE_URL`, `CORS_ORIGINS`, `APP_ENV=production`, `DEBUG=false`.
- Upload trained `models/floraguard_mobilenetv2.keras` (or `.tflite`/`.onnx`) and `artifacts/class_names.json` via persistent disk volume or release artifact download.

## 4. Database Migrations (Alembic)

```bash
cd backend
alembic revision --autogenerate -m "initial schema"
alembic upgrade head
```

Note: The FastAPI lifespan also runs `Base.metadata.create_all()` and idempotent catalog seeding automatically for zero-friction local SQLite startup.
