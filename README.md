# FloraGuard AI — Intelligent Plant Disease Detection Using MobileNetV2 and Federated Learning

[![CI](https://github.com/heamanthappini/plant-disease-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/heamanthappini/plant-disease-detection/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

> **Official Academic Project Title:** *Plant Disease Detection Using MobileNetV2*
>
> **Live Repository:** https://github.com/heamanthappini/plant-disease-detection

---

## 1. Overview

FloraGuard AI is an end-to-end, scientifically reproducible agricultural AI platform built with:

- **Primary Model (Default):** Single-client **MobileNetV2** transfer learning (ImageNet pretrained weights, `224×224` default, `128×128` configurable variant) with **NLL temperature scaling calibration (`T = 0.59203`)**
- **Optional Field-Adapted Model:** Separate candidate trained on PlantVillage train + PlantDoc train (`2,336` field images only, keeping PlantDoc `test` strictly untouched)
- **Optional Advanced Extension:** Local multi-client **Federated Learning** simulation using **Weighted Federated Averaging (FedAvg)** across 4 simulated agricultural nodes and 10 communication rounds (client-specific class balancing, cosine LR schedule, IID & Dirichlet non-IID partitioning)
- **Explainable AI & Reliability:** Authentic **Grad-CAM** via `tf.GradientTape` on MobileNetV2 `out_relu`, **5-view Test-Time Augmentation (TTA)**, and a validated **5-tier reliability system** (`95–100%`, `85–94%`, `70–84%`, `50–69%`, `<50%`)
- **Experimental Severity Estimation:** Classical HSV color-space heuristic strictly flagged as *experimental* (never computed from classification confidence)
- **Backend:** FastAPI, SQLAlchemy (SQLite locally, PostgreSQL in production), Alembic, JWT + bcrypt RBAC, WebSockets/SSE, ReportLab PDF & CSV exports
- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, Framer Motion, Recharts, Lucide Icons, i18next (**English, Telugu, Hindi**)
- **Zero Fabrication Guarantee:** Every reported metric comes from real measured runs saved in `artifacts/*.json`; when no model is present, the app explicitly reports `"model_not_trained"` / `"idle"`.

---

## 2. Measured Benchmark Results (Untouched Test Splits, 224×224, 38 Classes)

**Dataset Audit (`54,305` PlantVillage RGB images → `0` corrupt, `21` exact SHA-256 duplicates removed, `412` pHash near-duplicates grouped, `0` group leakage):** `train: 37,994` | `val: 8,153` (`cal_val: 4,076` + `sel_val: 4,077`) | `test: 8,137` untouched.

| Model | Test Acc | Macro F1 | Cal ECE | PlantDoc Field Acc (Top-3) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`v1_baseline_mobilenetv2` (Champion)** | **97.99%** | **97.40%** | **`0.00413`** (was `0.07502`) | `22.46%` (`36.44%`) | Temp-scaled $T=0.592$, Brier `0.03293`, Top-3 `99.67%` |
| `v2_weighted_ensemble` (4-model) | `97.55%` | `96.92%` | `0.00813` (sel_val) | `26.70%` (`43.22%`) | Lowest raw NLL (`0.09042`), Top-3 `99.74%` |
| **`v2_field_adapted` (+PlantDoc `train`)** | `97.44%` | `96.83%` | `0.00910` (sel_val) | **`43.64%` (`73.31%`)** | Nearly 2× field accuracy; PlantDoc `test` untouched |
| **Federated v2 (4 Clients × 10 Rounds)** | **`97.25%`** | **`96.66%`** | `0.02030` (raw) | — | Class-balanced, cosine LR, IID Weighted FedAvg |
| **TFLite FP32 / FP16 Exports** | **100% Top-1 parity** | — | — | — | `9.78 MB` (`8.57 ms`) / `4.97 MB` (`7.71 ms`) CPU |

- **5-Tier Reliability (Test Set):** `95–100%` (**99.65%** actual acc, 90.9% coverage) • `85–95%` (**93.29%**) • `70–85%` (**79.46%**) • `50–70%` (**64.29%**) • `0–50%` (**60.00%**).
- **5-View TTA (190 stratified val imgs):** `96.32%` (1-view) → **`96.84%`** (5-view, `+0.53%`, `333 ms/img`).
- Full details: [ACADEMIC_REPORT.md](docs/ACADEMIC_REPORT.md), [metrics.json](artifacts/metrics.json), [calibration.json](artifacts/calibration.json), and [optimization_comparison.json](artifacts/optimization_comparison.json).

> **Git LFS Assets:** Core trained model files (`models/floraguard_mobilenetv2.keras`, `.tflite`, `_fp16.tflite`, `_federated.keras`, and `_field_adapted.keras` — ~46 MB total) are tracked via **Git LFS**. Run `git lfs pull` after cloning if you want the pre-trained weights immediately without retraining.

---

## 🎥 Live Interface Demo Video (`1080p • 30 FPS • 84s`)

Recorded directly from the running React + FastAPI + MobileNetV2 application using real untouched PlantVillage test images (zero mocked predictions or fabricated metrics):

[![Watch FloraGuard AI Live Demo](docs/demo_preview.jpg)](https://github.com/heamanthappini/plant-disease-detection/blob/main/FloraGuard_AI_Demo.mp4)

**[▶ Watch Video on GitHub](https://github.com/heamanthappini/plant-disease-detection/blob/main/FloraGuard_AI_Demo.mp4)** · **[⬇ Download `FloraGuard_AI_Demo.mp4` (6.2 MB)](https://github.com/heamanthappini/plant-disease-detection/raw/main/FloraGuard_AI_Demo.mp4)**

| Section | What It Shows |
| :--- | :--- |
| **01 • Landing Showcase** | Hero field backdrop, project overview, 14 crops, 38 classes, multilingual EN/TE/HI toggle |
| **02 • Plant Health Dashboard** | Real database-backed KPIs, `Model Ready (KERAS)` badge, health trends & recent scans |
| **03 • Disease Scanner** | Uploading a real untouched `Strawberry___Leaf_scorch` test leaf, Grad-CAM & 5-view TTA |
| **04 • Calibrated Diagnosis & Grad-CAM** | `99.4%` temp-scaled confidence (`T=0.592`, raw `85.7%`), Top-3 bars, `out_relu` heatmap & disease profile |
| **05 • Encyclopedia & History** | Searchable 38-class catalog (`early blight` profile modal) + persisted history with CSV/PDF export |
| **06 • Analytics & Federated Lab** | **97.99%** test acc, **0.00413** ECE, PlantDoc adaptation table (`22.5% → 43.6%`), 4-client FedAvg topology & convergence |

---

## 2. Project Structure

```text
plant disease detection/
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI routers (auth, predict, catalog, ml_ops, admin)
│   │   ├── data/           # Curated 38-class PlantVillage knowledge base (EN/TE/HI)
│   │   ├── database/       # SQLAlchemy session & WAL/Postgres engine
│   │   ├── models/         # 16 relational ORM models
│   │   ├── schemas/        # Pydantic v2 request/response schemas
│   │   ├── security/       # JWT, bcrypt, RBAC, upload validation
│   │   ├── services/       # Assistant, PDF/CSV reports, job manager, seeder
│   │   ├── config.py
│   │   └── main.py
│   └── alembic/            # Database migrations
├── ml/
│   ├── architectures/      # MobileNetV2 (+ optional EfficientNetB0 / MobileNetV3Small)
│   ├── preprocessing/      # Single-pass normalization, quality checks, tf.data pipeline
│   ├── training/           # Two-stage trainer with callbacks & resume
│   ├── evaluation/         # Test metrics, ECE, ROC-AUC, confusion matrix, PlantDoc eval
│   ├── explainability/     # Authentic Grad-CAM & experimental severity
│   ├── inference/          # Thread-safe singleton engine (Keras, TFLite, ONNX)
│   └── federated/          # IID/Dirichlet partitioner, Weighted FedAvg, orchestrator
├── scripts/                # 13 automated CLI scripts
├── frontend/               # React + TypeScript + Vite + Tailwind app
├── tests/                  # Pytest unit & integration tests
├── docs/                   # Academic report, Mermaid diagrams, Viva Q&A, deployment
├── Dockerfile
├── docker-compose.yml
├── render.yaml
├── requirements.txt
└── .env.example
```

---

## 3. Quick Start (Windows PowerShell / Linux)

### Step 1: Environment Setup

```powershell
# Copy environment template and set a strong SECRET_KEY
Copy-Item .env.example .env

# Create virtual environment and install backend/ML dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt

# Install frontend dependencies
Set-Location frontend
npm install
Set-Location ..
```

> **Note:** On Python 3.14 on Windows, TensorFlow **2.22.1** is officially supported on CPU. For NVIDIA GPU acceleration on Windows, use **WSL2** (native Windows pip GPU support ended after TensorFlow 2.10).

### Step 2: Download, Validate & Prepare Datasets

```powershell
# Primary: PlantVillage (RGB color, ~54,000 images, 38 classes) via credential-free GitHub mirror
# Secondary: PlantDoc (real-world field validation; Windows-illegal chars auto-sanitized)
.\.venv\Scripts\python.exe scripts/download_datasets.py --dataset all --source github

.\.venv\Scripts\python.exe scripts/validate_dataset.py
.\.venv\Scripts\python.exe scripts/prepare_dataset.py --image-size 224
.\.venv\Scripts\python.exe scripts/analyze_dataset.py
```

#### Optional Kaggle Credentials (Never commit keys!)

```powershell
# Option A: Place kaggle.json in %USERPROFILE%\.kaggle\kaggle.json
# Option B: Set environment variables for the session
$env:KAGGLE_USERNAME="your_username"
$env:KAGGLE_KEY="your_api_key"
.\.venv\Scripts\python.exe scripts/download_datasets.py --dataset plantvillage --source kaggle
```

#### Optional 33-Class Report Experiment

```powershell
.\.venv\Scripts\python.exe scripts/prepare_dataset.py --subset-33 --image-size 128
```

### Step 3: Train, Evaluate & Export MobileNetV2

```powershell
# Full official two-stage training (Stage 1 frozen + Stage 2 fine-tuned)
.\.venv\Scripts\python.exe scripts/train_model.py --image-size 224 --stage1-epochs 12 --stage2-epochs 25
.\.venv\Scripts\python.exe scripts/evaluate_model.py
.\.venv\Scripts\python.exe scripts/export_model.py
.\.venv\Scripts\python.exe scripts/benchmark_models.py

# Unified pipeline shortcut:
.\.venv\Scripts\python.exe scripts/setup_project.py --download --prepare --train --evaluate --export

# Lightweight pipeline smoke test (DO NOT report smoke-test metrics as final benchmark!):
.\.venv\Scripts\python.exe scripts/train_model.py --smoke-test
.\.venv\Scripts\python.exe scripts/evaluate_model.py --smoke-test --model models/floraguard_mobilenetv2_smoke.keras
```

### Step 4: Optional Multi-Client Federated Learning Simulation

```powershell
.\.venv\Scripts\python.exe scripts/train_federated.py --clients 4 --rounds 10 --local-epochs 10 --partition iid
# Or Dirichlet non-IID:
.\.venv\Scripts\python.exe scripts/train_federated.py --clients 4 --rounds 10 --partition non_iid --dirichlet-alpha 0.5
.\.venv\Scripts\python.exe scripts/evaluate_federated.py
```

### Step 5: Run Backend & Frontend

```powershell
# Terminal 1 — FastAPI Backend (http://localhost:8000/docs)
.\.venv\Scripts\uvicorn.exe backend.app.main:app --reload --port 8000

# Terminal 2 — React Frontend (http://localhost:5173)
Set-Location frontend
npm run dev
```

### Step 6: Run Automated Tests

```powershell
.\.venv\Scripts\pytest.exe -v tests/
Set-Location frontend; npm run build
```

---

## 4. Scientific Integrity & Privacy Notes

- **Preprocessing:** MobileNetV2 `preprocess_input` (`x / 127.5 - 1.0`) is applied **exactly once** in both training (`tf.data`) and inference (`ml/preprocessing/image_utils.py`).
- **Leakage Prevention:** Exact SHA-256 duplicates are removed and perceptual-hash near-duplicates share a `group_id` that is never split across train/val/test (`70% / 15% / 15%`).
- **Federated Simulation Disclaimer:** Local simulation runs all 4 client partitions on one machine. Keeping raw images local does *not* provide complete privacy against gradient-inversion or membership-inference attacks without cryptographic secure aggregation and formally accounted differential privacy.
- **No Medical/Agronomic Guarantees:** Recommendations omit fabricated pesticide dosages and link directly to Cornell, UMN, Penn State, UC IPM, and USDA APHIS extension resources.

---

## 5. Documentation & Deployment

- [Academic Report & UML/ER Diagrams](docs/ACADEMIC_REPORT.md)
- [Viva Questions & Answers](docs/VIVA_QA.md)
- [Deployment Guide (Docker, Vercel, Render, PostgreSQL)](docs/DEPLOYMENT.md)

## License

MIT — see [LICENSE](LICENSE).
