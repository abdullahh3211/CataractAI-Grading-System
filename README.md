# CataractAI: Clinical Cataract Grading System

A full-stack clinical decision support application for grading cataracts from retinal fundus photographs. The system processes high-resolution retinal images through a deep sequence modeling architecture (Swin Transformer + BiLSTM + Attention) to classify disease severity, estimate prediction uncertainty, and generate explainability (XAI) heatmaps to support clinical validation.

---

## Screenshots

| Login | Clinical Dashboard |
|---|---|
| ![Login Page](assets/screenshots/00_login.png) | ![Clinical Dashboard](assets/screenshots/01_dashboard.png) |

| Analysis Results — Primary Diagnosis | Analysis Results — Visual Evidence & XAI Heatmap |
|---|---|
| ![Analysis Results](assets/screenshots/02_analysis_results.png) | ![Visual Evidence & EigenCAM](assets/screenshots/03_results_visual_evidence.png) |

| Clinical Model Dashboard (Analytics) | Patient History with Inline XAI |
|---|---|
| ![Model Dashboard](assets/screenshots/04_model_dashboard.png) | ![History with XAI](assets/screenshots/05_history_with_xai.png) |

| Patient History — Full Record Table | Account Settings |
|---|---|
| ![Patient History](assets/screenshots/06_patient_history.png) | ![Settings](assets/screenshots/07_settings.png) |

---

## 1. Project Overview & Problem Statement

Cataracts are a leading cause of visual impairment globally, yet grading disease severity from fundus photography is often subjective and dependent on specialist availability. 

CataractAI automates this process by classifying retinal scans into four grades:
*   **Normal**
*   **Mild Cataract**
*   **Moderate Cataract**
*   **Severe Cataract**

To be viable for clinical settings, an ML system must be:
1.  **Calibrated**: Raw confidence scores are often overconfident. This project uses temperature scaling to calibrate class probabilities.
2.  **Uncertainty-Aware**: Clinicians need to know when the model is uncertain. The system classifies prediction entropy into low, medium, and high bands.
3.  **Explainable**: Standard Grad-CAM often struggles with global spatial networks. This system uses a stitched EigenCAM approach across high-resolution patch inputs to highlight pathology features.

---

## 2. Implemented Features

The application is fully functional and includes the following features:
*   **Clinician Authentication**: Secure registration, login, and password reset flows using Supabase Auth (PKCE flow).
*   **Interactive Dashboard**: Provides aggregation metrics including total scans graded, severity distribution charts, and daily prediction volumes.
*   **Retinal Image Upload**: Drag-and-drop interface for uploading scans, saving them to Supabase Storage buckets.
*   **Grading & Calibration**: Real-time severity classification showing temperature-scaled confidence metrics.
*   **Uncertainty Tracking**: Computes prediction entropy to classify scans into confidence categories (Low, Medium, High).
*   **Clinical Explainability (XAI)**: Generates a stitched EigenCAM heatmap overlay showing exactly which regions of the fundus grid contributed to the grading decision, paired with structured text analysis.
*   **Patient Grading History**: Browse historical scans and grading records using search filters and date ranges, with secure media access via signed URLs.

---

## 3. Machine Learning Architecture

The system models local fundus features as a spatial sequence. Instead of feeding a single downsampled image into a 2D CNN, the preprocessing pipeline slices the retinal scan into a grid to preserve high-resolution texture details.

```
Retinal Scan ──> 3x4 Grid Slicing ──> [12 Patches (224x224)] ──> Swin-T Backbone
                                                                    │
                                                                    ▼
Classifier Head <── Attention Pool <── 2-Layer BiLSTM <── [12x768 Embeddings]
```

### Preprocessing & Grid Slicing
1.  The input image is converted to grayscale if necessary, then divided into a **3x4 grid** representing 12 distinct spatial patches.
2.  Each patch is resized to $224 \times 224$ pixels (total input representation: $1 \times 12 \times 3 \times 224 \times 224$).
3.  Patches are normalized using ImageNet channel-wise statistics (mean and standard deviation).

### Neural Network Layout
*   **Backbone (Feature Extractor)**: A Swin Transformer Tiny (`swin_tiny_patch4_window7_224` via `timm` or `swin_t` via `torchvision`). The backbone runs in parallel across all 12 patches (flattening the batch and sequence dimension) to output a sequence of 12 patch embeddings, each of size 768: $(B, 12, 768)$.
*   **Sequence Module**: A Bidirectional Long Short-Term Memory (BiLSTM) network (2 layers, hidden dimension 256, dropout 0.4). This models the spatial relationships and transitions across the grid patches, outputting a sequence of dimension 512: $(B, 12, 512)$.
*   **Spatial/Temporal Attention**: A sequence-pooling layer defined as:
    $$\text{Score}(h_i) = W_2 \tanh(W_1 h_i + b_1) + b_2$$
    Attention weights are computed via a Softmax over the 12 patches and used to pool the sequence into a single 512-dimensional vector.
*   **Classification & Calibration**: A LayerNorm layer followed by a Linear layer mapping to 4 classes. Logits are divided by a model temperature parameter ($T = 1.5$) before the Softmax function is applied, compensating for the overconfidence typical in modern deep networks.

### Explainable AI (XAI)
To explain the prediction:
1.  The Swin Transformer backbone is isolated to extract the feature representation of each individual patch.
2.  **EigenCAM** calculates the principal projection of the final normalization layer (`norm2`) of the Swin blocks for each of the 12 patches.
3.  The 12 individual 2D heatmaps are normalized and stitched back together into a $3 \times 4$ grid format.
4.  The final stitched heatmap is resized and blended as a color-mapped (Jet) overlay onto the original uploaded image.

---

## 4. Backend & Database Architecture

The backend consists of two Python service structures sharing a PostgreSQL database (provided by Supabase):

```
                       [ React Client ]
                           │      │
           Inference / XAI │      │ Database Queries
                           ▼      ▼
                   [ FastAPI ]  [ Supabase API ]
                       │              │
                       ▼              ▼
                     [ PostgreSQL Database ]
                               ▲
                               │ ORM & Migrations
                        [ Django API ]
```

1.  **FastAPI Inference Service**:
    *   Hosts high-throughput, asynchronous endpoints for inference (`/predictions`) and explainability (`/explain`).
    *   Integrates the PyTorch execution environment. On startup, it strictly validates environment requirements, detects MPS/CUDA hardware accelerators, and loads the Swin-BiLSTM checkpoint bundle. If weights are missing, the server fails fast to prevent degraded inference.
    *   Performs database writes to the PostgreSQL tables (`uploads`, `predictions`, `explainability_reports`) using Supabase clients.
2.  **Django Service (Data & Management Layer)**:
    *   Acts as the database administrator, defining the ORM models and schema migrations.
    *   Allows clinicians or administrators to access clinical record tables using Django Admin panel tools.
    *   Ensures clean separation: PyTorch and large dependencies are only loaded in the FastAPI thread, while Django handles the standard web app database management.

### Database Tables (PostgreSQL / Supabase)
*   `uploads`: Tracks uploaded scan files, storage paths, user identifiers, and image content types.
*   `predictions`: Stores classification outputs, raw and calibrated confidence scores, entropy values, uncertainty bands, and model metadata.
*   `explainability_reports`: Stores stitched heatmaps, XAI method metadata, and structured clinical text explanations.

---

## 5. Frontend Architecture

The frontend is a Single Page Application (SPA) built using **React 19**, **Vite**, **TypeScript**, and **Tailwind CSS v4**.

*   **State Management & Auth**: Managed by `AuthBootstrap.tsx`, initializing the Supabase client and listening to session updates.
*   **Main Layout**: `ClinicalShell.tsx` provides navigation, headers, and sidebar components for authenticated views.
*   **UI Components**:
    *   `AuthPage.tsx`: Secure login and registration with PKCE flow support.
    *   `DashboardPage.tsx`: Uses `Recharts` to draw disease severity distributions, daily scans, and average prediction confidence over time.
    *   `UploadPage.tsx`: Interactive dropzone with image previews and validation.
    *   `ResultsPage.tsx`: Renders grading results, uncertainty categories, and coordinates explanation triggers.
    *   `HistoryPage.tsx`: Lists past scans with pagination and search.

---

## 6. Installation & Local Setup

### Model Checkpoint Placement
Before starting the backend, you must obtain the model weights and configuration files. Place the following files in the `backend/ml_models/checkpoints/` directory:

1.  `preprocessing.json` — Defines grid parameters (patch rows: 3, cols: 4, size: 224, normalization parameters).
2.  `class_names.json` — Maps class indices (`0`, `1`, `2`, `3`) to names (`Normal`, `Mild Cataract`, `Moderate Cataract`, `Severe Cataract`).
3.  `swin_transformer.pt` — Checkpoint weights for the Swin Transformer backbone.
4.  `transformer_lstm.pt` — Checkpoint weights for the BiLSTM, Attention, and Classifier layers.
    *(Alternatively, you can provide a unified `best_model.pt` checkpoint containing the combined state dictionary).*

### Backend Setup
1.  Navigate to the `backend` directory:
    ```bash
    cd backend
    ```
2.  Create and activate a virtual environment:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```
3.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
4.  Configure environment variables:
    Create a `.env` file in the `backend` folder based on `.env.example`:
    ```ini
    SUPABASE_URL=https://your-project.supabase.co
    SUPABASE_SERVICE_ROLE_KEY=your-supabase-service-role-key
    SUPABASE_ANON_KEY=your-supabase-anon-key
    SUPABASE_JWT_SECRET=your-jwt-signing-secret
    API_DOCS_ENABLED=true
    ```

### Frontend Setup
1.  Navigate to the `frontend` directory:
    ```bash
    cd ../frontend
    ```
2.  Install dependencies:
    ```bash
    npm install
    ```
3.  Configure environment variables:
    Create a `.env` file in the `frontend` folder based on `.env.example`:
    ```ini
    VITE_SUPABASE_URL=https://your-project.supabase.co
    VITE_SUPABASE_ANON_KEY=your-supabase-anon-key
    VITE_API_BASE_URL=http://127.0.0.1:8000
    ```

---

## 7. How to Run the Application

### 1. Launch Backend
From the `backend` directory, run the FastAPI application:
```bash
python3 -m uvicorn fastapi_service.app.main:app --host 127.0.0.1 --port 8000 --reload
```
The backend service will run at `http://127.0.0.1:8000`. You can access interactive Swagger API documentation at `http://127.0.0.1:8000/docs` (if `API_DOCS_ENABLED=true`).

To verify the backend environment, checkpoints, and inference parity locally, you can run the audit tool:
```bash
python3 verify_backend_alignment.py
```

### 2. Launch Frontend
From the `frontend` directory, start the Vite development server:
```bash
npm run dev
```
Open your browser and navigate to the printed URL (typically `http://localhost:5173`).

---

## 8. Results & Evaluation

The model checkpoints placed in `backend/ml_models/checkpoints/` achieve a **95% accuracy** on the validation set during training. 

Inference calibration maps output predictions to three entropy-based uncertainty bands:
*   **Low Uncertainty (Entropy < 0.3)**: High prediction confidence; typical of definitive normal or severe cataract scans.
*   **Medium Uncertainty (0.3 ≤ Entropy < 0.7)**: Borderline cases, suggesting review.
*   **High Uncertainty (Entropy ≥ 0.7)**: The model output is highly split; manual clinical verification is required.

---

## 9. Directory Structure

```
.
├── assets/                  # Documentation assets
├── docs/                    # Structural documentation
├── backend/
│   ├── django_api/          # Django Database / Admin layer
│   ├── fastapi_service/     # FastAPI Inference service
│   ├── ml_models/           # Swin-BiLSTM pipeline, preprocess, checkpoints
│   ├── storage/             # Runtime local storage mock dirs
│   ├── supabase/            # SQL schemas and migration configs
│   ├── xai/                 # EigenCAM patch explainability engine
│   ├── requirements.txt     # Python backend dependencies
│   └── run.sh               # Local launch script wrapper
├── frontend/
│   ├── src/                 # React source code
│   │   ├── components/      # Common UI and layouts
│   │   ├── pages/           # Dashboard, upload, results, logs
│   │   └── lib/             # API and supabase service clients
│   ├── package.json         # Node.js configuration
│   └── vite.config.ts       # Vite bundler options
└── verify_backend_alignment.py # Local verification script
```
