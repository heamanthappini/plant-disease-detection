# Academic Project Report — FloraGuard AI

**Official Academic Project Title:** *Plant Disease Detection Using MobileNetV2*  
**Platform Name:** *FloraGuard AI — Intelligent Plant Disease Detection Using MobileNetV2 and Federated Learning*

> **Notice on Uploaded Reference Documents:** `Final project Abstract(1).pdf` and `10.pdf` were not present inside the workspace when this report was compiled. Experimental result placeholders below are intentionally marked **"Pending full training run"** — never fabricated or copied from external reports.

---

## 1. Abstract

Crop diseases threaten global food security and rural livelihoods when diagnosed late or misidentified in the field. FloraGuard AI implements a lightweight, explainable, end-to-end plant disease detection platform centered on **MobileNetV2** transfer learning trained on the RGB **PlantVillage** benchmark (38 classes across 14 crop species). Single-client centralized two-stage training serves as the primary academic baseline, while an optional multi-client **Federated Learning (Weighted FedAvg)** extension supports privacy-oriented decentralized training simulations across 4 agricultural nodes and 10 communication rounds. Authentic **Grad-CAM** visualizations provide interpretability over the final MobileNetV2 convolutional layer, paired with a multilingual (**English, Telugu, Hindi**) agricultural encyclopedia grounded in verifiable university extension references.

---

## 2. Problem Statement

Traditional visual inspection of plant leaves requires scarce agronomic expertise and scales poorly for smallholder farmers. Heavy deep-learning architectures achieve strong accuracy in controlled datasets but require high memory and compute. Existing student prototypes frequently suffer from:

1. **Data leakage** caused by splitting duplicate/augmented images across train and test sets.
2. **Double normalization** bugs or inconsistent preprocessing between training and inference.
3. **Black-box predictions** forcing non-leaf or blurry images into confident disease labels without uncertainty checks.
4. **Hardcoded / fabricated metrics** instead of reproducible evaluation pipelines.

---

## 3. Objectives

1. Detect healthy vs. diseased foliage and classify 38 crop-condition categories across 14 crops using MobileNetV2.
2. Target >95% untouched test-set accuracy, macro precision, macro recall, and macro F1-score on PlantVillage without data leakage.
3. Evaluate real-world domain shift separately on compatible **PlantDoc** field images.
4. Provide authentic Grad-CAM visual attribution and honest uncertainty/quality screening.
5. Support optional multi-client Weighted FedAvg federated learning (4 clients, 10 rounds, IID and Dirichlet non-IID).
6. Deliver a production-structured FastAPI + React + SQLAlchemy full-stack web platform with EN/TE/HI localization.

---

## 4. Existing System vs. Proposed System

| Aspect | Existing Baseline Approaches | FloraGuard AI (Proposed) |
| :--- | :--- | :--- |
| Model Backbone | Heavy CNNs (VGG16/ResNet50) | Lightweight MobileNetV2 (inverted residuals, depthwise separable convolutions) |
| Training Mode | Single-run unregularized training | Two-stage transfer learning (frozen head → selective fine-tuning with frozen BN) |
| Privacy Extension | Centralized image pooling only | Optional local 4-client Weighted FedAvg simulation + opt-in image storage |
| Explainability | Black-box softmax labels | Authentic `tf.GradientTape` Grad-CAM + opacity overlay + explicit disclaimers |
| Uncertainty | Always outputs a class | Confidence threshold + normalized entropy + HSV/blur screening |
| Reproducibility | Manual notebooks | Automated CLI scripts, SHA-256 + pHash dedup, group-aware 70/15/15 splits |

---

## 5. Literature Survey (Verifiable Foundational References)

1. **Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016).** *Using Deep Learning for Image-Based Plant Disease Detection.* Frontiers in Plant Science, 7, 1419. (Introduced PlantVillage benchmark deep learning evaluation.)
2. **Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018).** *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR 2018. (Introduced MobileNetV2 architecture used in this project.)
3. **Selvaraju, R. R., et al. (2017).** *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.* ICCV 2017. (Basis for our authentic GradientTape explanation module.)
4. **McMahan, B., Moore, E., Ramage, D., Hampson, S., & y Arcas, B. A. (2017).** *Communication-Efficient Learning of Deep Networks from Decentralized Data.* AISTATS 2017. (Introduced Weighted Federated Averaging — FedAvg.)
5. **Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020).** *PlantDoc: A Dataset for Visual Plant Disease Detection.* ACM IKDD CODS-COMAD 2020. (Real-world field-condition external validation dataset.)

---

## 6. System Architecture Diagram

```mermaid
flowchart LR
  User["Farmer / Researcher / Admin"] --> UI["React + TypeScript + Vite Frontend"]
  UI -->|"REST / JWT / Multipart"| API["FastAPI Backend"]
  UI -->|"WebSocket / SSE"| API
  API --> Auth["JWT + bcrypt RBAC"]
  API --> Engine["Singleton Inference Engine"]
  Engine --> Keras["MobileNetV2 (.keras)"]
  Engine --> TFLite["TFLite Runtime"]
  Engine --> ONNX["ONNX Runtime"]
  Engine --> XAI["Grad-CAM (GradientTape)"]
  API --> DB[("SQLite / PostgreSQL")]
  API --> Jobs["Managed Background Worker"]
  Jobs --> Train["Two-Stage Trainer"]
  Jobs --> FL["Weighted FedAvg Simulator"]
```

---

## 7. UML Use Case Diagram

```mermaid
flowchart TD
  Farmer["Farmer"]
  Researcher["Researcher"]
  Admin["Administrator"]

  UC1["Upload / Capture Leaf Image"]
  UC2["View Prediction & Grad-CAM"]
  UC3["Search 38-Class Encyclopedia"]
  UC4["Ask Multilingual Assistant"]
  UC5["Manage History & Export PDF/CSV"]
  UC6["Run MobileNetV2 Training"]
  UC7["Run 4-Client FedAvg Simulation"]
  UC8["Inspect Model Analytics & Confusion Matrix"]
  UC9["Manage Users, Models & Audit Logs"]

  Farmer --> UC1
  Farmer --> UC2
  Farmer --> UC3
  Farmer --> UC4
  Farmer --> UC5
  Researcher --> UC1
  Researcher --> UC6
  Researcher --> UC7
  Researcher --> UC8
  Admin --> UC9
  Admin --> UC6
  Admin --> UC7
```

---

## 8. Prediction & Grad-CAM Sequence Diagram

```mermaid
sequenceDiagram
  participant U as User Browser
  participant A as FastAPI (/api/predict)
  participant Q as Quality Screening
  participant M as MobileNetV2 Engine
  participant G as Grad-CAM Module
  participant D as SQLAlchemy DB

  U->>A: POST image + include_gradcam=true
  A->>A: Validate extension, size, PIL decode
  A->>Q: Blur, brightness, contrast, HSV foliage check
  A->>M: Preprocess ONCE (x/127.5 - 1.0) & forward pass
  M-->>A: Top-3 probs, normalized entropy, uncertainty flag
  A->>G: GradientTape w.r.t. last conv layer (out_relu)
  G-->>A: Heatmap + overlay PNG base64
  opt Authenticated & save_to_history=true
    A->>D: Save PlantScan + PredictionResult (image opt-in)
  end
  A-->>U: JSON diagnosis + disease profile + Grad-CAM + disclaimer
```

---

## 9. Activity Diagram (Dataset Preparation to Deployment)

```mermaid
flowchart TD
  S(["Start"]) --> DL["Download PlantVillage & PlantDoc"]
  DL --> V["Validate files & remove corrupt images"]
  V --> D["SHA-256 exact dedup + pHash near-dup grouping"]
  D --> SP["Group-aware stratified split (70 / 15 / 15)"]
  SP --> T1["Stage 1: Frozen MobileNetV2 head training"]
  T1 --> T2["Stage 2: Unfreeze upper layers (BN frozen)"]
  T2 --> EV["Evaluate ONCE on untouched test set + PlantDoc"]
  EV --> EX["Export Keras, TFLite FP32/FP16 & optional ONNX"]
  EX --> E(["Serve via FastAPI + React UI"])
```

---

## 10. Data Flow Diagram (Level 1)

```mermaid
flowchart LR
  P1["1.0 Dataset Ingestion"] --> DS1[("Raw Datasets")]
  DS1 --> P2["2.0 Dedup & Group Split"]
  P2 --> DS2[("Manifest CSV (70/15/15)")]
  DS2 --> P3["3.0 Training & FedAvg"]
  P3 --> DS3[("Checkpoints & Models")]
  DS3 --> P4["4.0 Evaluation & Export"]
  P4 --> DS4[("artifacts/metrics.json")]
  DS3 --> P5["5.0 Inference & Grad-CAM API"]
  P5 --> DS5[("User Scan DB")]
```

---

## 11. Entity Relationship (ER) Diagram

```mermaid
erDiagram
  ROLES ||--o{ USERS : assigns
  USERS ||--|| USER_PREFERENCES : configures
  USERS ||--o{ PLANT_SCANS : owns
  PLANT_SCANS ||--|| PREDICTION_RESULTS : produces
  PLANT_SCANS ||--o{ GENERATED_REPORTS : exports
  CROP_CATEGORIES ||--o{ DISEASE_INFO : groups
  DISEASE_INFO ||--o{ PREDICTION_RESULTS : enriches
  TRAINING_JOBS ||--o{ TRAINING_METRICS : logs
  TRAINING_JOBS ||--o{ FEDERATED_ROUNDS : coordinates
  FEDERATED_ROUNDS ||--o{ CLIENT_TRAINING_METRICS : aggregates
  USERS ||--o{ AUDIT_LOGS : triggers
```

---

## 12. MobileNetV2 Architecture & Training Methodology

1. **Input:** RGB image resized to `224×224×3` (configurable `128×128×3`), normalized exactly once to `[-1, 1]` via `(x / 127.5) - 1.0`.
2. **Feature Extractor:** `MobileNetV2(include_top=False, weights="imagenet")` using inverted residual blocks and linear bottlenecks.
3. **Classification Head:** `GlobalAveragePooling2D` → `Dense(256, L2=1e-4)` → `BatchNormalization` → `ReLU` → `Dropout(0.3)` → `Dense(N_classes, softmax, float32)`.
4. **Stage 1 (Transfer Learning):** Frozen backbone, AdamW (`lr=1e-3`, `weight_decay=1e-4`), 10–20 epochs, label smoothing `0.05`, balanced class weights, monitoring `val_loss` and `val_macro_f1`.
5. **Stage 2 (Fine-Tuning):** Unfreeze upper 40 backbone layers while keeping `BatchNormalization` layers frozen; AdamW (`lr=3e-5`), 20–40 additional epochs, `EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`.

---

## 13. Federated Learning Extension Architecture

```mermaid
flowchart TB
  Server["Central FedAvg Aggregator"]
  C1["Farm Node 1 (Isolated Partition)"]
  C2["Farm Node 2 (Isolated Partition)"]
  C3["Farm Node 3 (Isolated Partition)"]
  C4["Farm Node 4 (Isolated Partition)"]

  Server -->|"Broadcast global weights W_t"| C1 & C2 & C3 & C4
  C1 & C2 & C3 & C4 -->|"Upload delta W_k & n_k"| Server
```

**Weighted FedAvg Formula:**

$$W_{\text{global}}^{(t+1)} = \frac{\sum_{k \in S_t} n_k W_k^{(t)}}{\sum_{k \in S_t} n_k}$$

- **Abstract vs. FL Extension Difference:** The primary academic requirement defines single-client local MobileNetV2 training. Multi-client FedAvg (`scripts/train_federated.py --clients 4 --rounds 10`) is implemented as an isolated optional module with progressive fine-tuning after Round 5.
- **Privacy Disclosure:** All simulated clients run on a single host machine for academic demonstration. Keeping raw images inside separate CSV partitions does **not** guarantee formal privacy without secure aggregation and accounted differential privacy.

---

## 14. Experimental Results (Reproducible — Measured on Real Downloaded Datasets)

### Dataset Preparation & Leakage Audit
- **PlantVillage RGB (`spMohanty/PlantVillage-Dataset`):** `54,305` candidate files scanned (`0` corrupt), `21` exact SHA-256 duplicates removed (`0` cross-class duplicates), `412` perceptual-hash near-duplicates grouped → **`54,284` unique images** across **38 classes / 14 crops**.
- **Group-Aware Stratified Split (seed=42, `0` group leakage):**
  - Training: **`37,994`** images (`37,718` unique groups, 70.0%)
  - Validation: **`8,153`** images (`8,077` unique groups, 15.0%)
  - Untouched Test: **`8,137`** images (`8,077` unique groups, 15.0%)
- **Imbalance Ratio:** `36.23×` (`Orange___Haunglongbing_(Citrus_greening)`: `5,507` vs. `Potato___healthy`: `152`), mitigated with clipped inverse-frequency class weights (`max_weight=3.0`) and label smoothing (`0.05`).
- **External Field Set (`pratikkayal/PlantDoc-Dataset`):** `2,572` mapped compatible images across 28 classes (`236` untouched `test` images evaluated separately).

### Untouched Test Set Comparison (8,137 PlantVillage Images, 38 Classes, 224×224)

| Metric | Centralized MobileNetV2 (35 Head Epochs, Frozen Backbone) | Federated MobileNetV2 (4 Clients × 10 Rounds, IID FedAvg) | External PlantDoc Field Test (236 Imgs) |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | **97.99%** (`0.97985`) | **97.58%** (`0.97579`) | **22.46%** (`0.22458`) |
| **Macro Precision** | **97.31%** (`0.97309`) | **97.49%** (`0.97486`) | — |
| **Macro Recall** | **97.54%** (`0.97544`) | **97.08%** (`0.97078`) | — |
| **Macro F1-Score** | **97.40%** (`0.97403`) | **97.25%** (`0.97253`) | **16.79%** (`0.16788`) |
| **Weighted F1-Score** | **97.97%** (`0.97973`) | **97.56%** (`0.97557`) | **21.99%** (`0.21992`) |
| **Top-3 Accuracy** | **99.67%** (`0.99668`) | **99.68%** (`0.99680`) | — |
| **Macro OvR ROC-AUC** | **0.99968** | **0.99958** | — |
| **Calibration ECE / Brier** | `0.07502` / `0.04723` | `0.07819` / `0.05163` | — |
| **Keras Model Size** | `10.47 MB` | `10.48 MB` | — |
| **Accuracy Gap (FL − Central)** | — | **`-0.41%` (`-0.00406`)** | — |

### Export Parity & CPU Inference Latency Benchmarks (25 Runs, 224×224)

| Runtime Format | Size (MB) | Mean Latency (ms) | P95 Latency (ms) | Top-1 Parity vs Keras | Max Abs Prob Diff |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Keras `.keras` (eager) | `10.47 MB` | `1879.04 ms` | `2029.21 ms` | Reference | `0.0` |
| **TFLite FP32** (`.tflite`, XNNPACK) | **`9.78 MB`** | **`8.57 ms`** | **`9.42 ms`** | **100%** | `2e-6` |
| **TFLite FP16** (`_fp16.tflite`, XNNPACK) | **`4.97 MB`** | **`7.71 ms`** | **`8.77 ms`** | **100%** | `0.00955` |

### Key Scientific Analysis
1. **Primary Targets Exceeded:** Centralized MobileNetV2 achieved **97.99% accuracy** and **97.40% Macro F1** without data leakage, clearing the >95% target and reaching the 97–99% stretch band.
2. **Hardest Confusions:** Top misclassifications occurred between visually overlapping maize blights (`Corn Northern Leaf Blight` ↔ `Corn Cercospora Gray Leaf Spot`: 11 and 10 errors) and tomato leaf conditions (`Tomato Spider Mites` ↔ `Tomato Target Spot`: 11 and 7 errors; `Tomato Early Blight` vs other tomato spots).
3. **Real-World Domain Shift (Honest Finding):** Dropping from **97.99%** on laboratory PlantVillage images to **22.46%** on untouched real-world **PlantDoc** images quantitatively proves severe background/lighting domain shift — highlighting the necessity of field-image fine-tuning before real farm deployment.
4. **Federated Convergence:** Across 4 simulated clients and 10 Weighted FedAvg communication rounds (5 local epochs/round), global validation accuracy climbed from `95.65%` (Round 1) to `97.33%` (Round 10), finishing just **`0.41%`** behind centralized training on the untouched test split.

### Advanced Optimization Suite Comparison (Leak-Free `cal_val=4,076` / `sel_val=4,077` / `test=8,137` / `PlantDoc test=236`)

| Candidate Model | Sel-Val Acc | Test Acc | Test Macro F1 | Cal ECE | PlantDoc Field Acc (Top-3) | Temp $T$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1_baseline_mobilenetv2` (Champion)** | **97.50%** | **97.99%** | **97.40%** | **`0.0084` / `0.0041` test** | `22.46%` (`36.44%`) | `0.592` |
| `v2_dual_swish_ls0` (`256→128`, Swish, `ls=0.0`) | `96.44%` | `96.92%` | `96.22%` | `0.0080` | `24.15%` (`42.37%`) | `1.051` |
| `v2_dual_swish_ls02` (`256→128`, Swish, `ls=0.02`) | `97.16%` | `97.62%` | `97.07%` | `0.0105` | `19.07%` (`34.32%`) | `0.786` |
| `v2_dual_relu_mixup` (MixUp $\alpha=0.2$) | `97.01%` | `97.37%` | `96.81%` | `0.0073` | `18.22%` (`38.98%`) | `0.765` |
| `v2_dual_swish_hardmine` (Hard-example weights) | `97.06%` | `97.42%` | `96.80%` | `0.0096` | `23.31%` (`41.53%`) | `0.806` |
| `v2_single_swish_ls0` (`256`, Swish, `ls=0.0`) | `96.30%` | `96.77%` | `96.03%` | `0.0067` | `24.58%` (`42.80%`) | `1.004` |
| `v2_weighted_ensemble` (4-model NLL-weighted) | `97.23%` | `97.55%` | `96.92%` | `0.0081` | `26.70%` (`43.22%`) | `0.804` |
| **`v2_field_adapted` (+PlantDoc `train` only)** | `97.16%` | `97.44%` | `96.83%` | `0.0091` | **`43.64%` (`73.31%`)** | `0.809` |

### Temperature Scaling & 5-Tier Reliability Validation (Champion, Untouched 8,137 Test Images)
- **ECE Improvement:** `0.07502` (raw) → **`0.00413`** (temperature-scaled, **18.2× reduction**)
- **Brier Score:** `0.04723` → **`0.03293`** | **Calibrated NLL:** `0.15170` → **`0.08710`**

| Confidence Tier | Range | Test Samples (Coverage) | Empirical Accuracy |
| :--- | :---: | :---: | :---: |
| Very high confidence | `95–100%` | `7,400` (`90.94%`) | **`99.65%`** |
| High confidence | `85–95%` | `343` (`4.22%`) | **`93.29%`** |
| Moderate confidence | `70–85%` | `185` (`2.27%`) | **`79.46%`** |
| Low confidence | `50–70%` | `154` (`1.89%`) | **`64.29%`** |
| Unable to identify reliably | `0–50%` | `55` (`0.68%`) | **`60.00%`** |

### Test-Time Augmentation (TTA) Benchmark (190 Stratified Val Images)
- **Standard (1 view):** `96.32%` accuracy / `96.29%` Macro F1
- **5-View TTA** (orig, hflip, brightness, contrast, center crop): **`96.84%`** accuracy / **`96.85%`** Macro F1 (**+0.53%**, `332.99 ms/img`)
- **7-View TTA** (+ ±8° rotations): `96.84%` accuracy / `96.85%` Macro F1 (`415.59 ms/img`) — 5-view chosen as the efficient TTA option.

---

## 15. Testing Documentation

Automated verification lives under `tests/`:
- `tests/test_ml_utils.py`: Single-pass normalization math, corrupt-image rejection, image quality/darkness checks, pHash dedup, softmax entropy, experimental severity contract, zero-leakage grouped 70/15/15 split, exact Weighted FedAvg math + NaN-update rejection, IID/Dirichlet partitions, MobileNetV2 + Grad-CAM integration.
- `tests/test_api.py`: Health/ready checks, JWT registration/login/RBAC enforcement, 38-class/14-crop catalog + Telugu/Hindi translations, grounded assistant Q&A, upload validation (415/400), honest `model_not_trained` state, federated idle state.

---

## 16. Advantages, Limitations & Future Enhancements

**Advantages:** Fast MobileNetV2 inference, zero data leakage splitting, genuine Grad-CAM, multilingual EN/TE/HI UI, privacy opt-in storage, optional FL simulation, Docker/cloud-ready deployment.  
**Limitations:** Laboratory PlantVillage images exhibit uniform backgrounds causing domain shift on field photos; Grad-CAM is attribution, not validated segmentation; HSV severity estimation is experimental; native Windows pip TensorFlow GPU ended after TF 2.10 (use WSL2 for GPU training).  
**Future Work:** Temperature-scaled calibration optimization, trained U-Net/DeepLab lesion segmentation model with annotated masks, true cross-device Flower/TLS federated deployment with cryptographic secure aggregation, and offline browser execution via WebGPU/ONNX Runtime Web.
