# 🏠 AusPropVal AI — All-Australia Multimodal Real Estate Valuation & RBA Simulator

A full-stack **supervised machine-learning property valuation platform** spanning **all 8 Australian states and territories** (`NSW, VIC, QLD, WA, SA, TAS, ACT, NT`), combining:
1. **Property Features** (bedrooms, bathrooms, car spaces, land $m^2$, floor $m^2$, building age, heritage, pool, solar, renovation, CBD/coast/station proximity, school rating)
2. **Official RBA Interest Rate & Macroeconomic Signals** (`Table F1` Cash Rate, `Table F5` Mortgage Rate, 6-month lagged rate elasticity, CPI, housing credit growth, borrowing-power index)
3. **Suburb Buyer & Seller Market Behaviour** (buyer demand intensity, seller listing supply, demand/supply ratio, days on market, auction clearance rate, vendor discounting, ABS SEIFA)
4. **Multimodal House Photo Vision AI** (16-D architectural & curb-appeal computer-vision encoder scoring uploaded house photos on *Curb Appeal, Modern Finish, Natural Light,* and *Landscaping* — with a clean `VisionEncoder` interface ready for GPU OpenCLIP/ResNet drop-ins)

Packaged with a **FastAPI** inference & **TreeSHAP** explainability backend and a sleek **Next.js 15 + Tailwind CSS + Recharts** PropTech frontend.

---

## Key ML Engineering Highlights

### 1. Solving the Out-of-Time Tree Extrapolation Trap (Hybrid Macro-Residual AVM)
Evaluating strictly **out-of-time** (Train: `2016–2023`, Conformal Calibration: `2024`, Holdout Test: `2025–2026`), standard pure tree models (`RandomForest` / `GBDT`) cannot extrapolate `sale_year` beyond 2023—resulting in `13%–15%` holdout MAPE.

Introducing a **two-stage `HybridMacroResidualRegressor`** (regularized linear macro-temporal extrapolator for state-specific appreciation & RBA elasticity + GBDT non-linear residual learner for property, suburb behaviour, and 16-D house-photo vision) cut out-of-time error nearly in half:

| Model Architecture | 2025–2026 Holdout MAPE | Holdout $R^2$ | Median Absolute Error |
|---|---:|---:|---:|
| **`Hybrid HistGB` (Winner)** | **`7.90%`** | **`0.9721`** | **`$60,623`** |
| `Hybrid LightGBM` | `8.04%` | `0.9710` | `$61,575` |
| `Hybrid XGBoost` | `8.06%` | `0.9710` | `$62,019` |
| `Pure RandomForest` | `12.98%` | `0.9078` | `$102,735` |
| `Ridge Baseline` | `15.42%` | `0.8987` | `$126,883` |

### 2. Quantitative Multimodal Ablation Study (2025–2026 Holdout)
| Feature Group Stage | Features | Holdout MAPE | Holdout $R^2$ |
|---|---:|---:|---:|
| Property Features Only | 29 | `10.95%` | `0.9513` |
| + Suburb Buyer & Seller Behaviour | 35 | `9.97%` | `0.9609` |
| + RBA Cash Rate & Macro Elasticity | 41 | `8.18%` | `0.9703` |
| **+ House Photo Vision (Full Multimodal)** | **58** | **`8.11%`** | **`0.9706`** |

### 3. Calibrated Uncertainty & Dollar-Level Explainability
* **90% Split Conformal Prediction Intervals:** Calibrated on held-back `2024` sales residuals, achieving **`91.1%` empirical coverage** on `2025–2026` unseen sales.
* **TreeSHAP Dollar Waterfall:** Converts log-space SHAP attributions + macro-trend contributions into transparent AUD dollar impacts (*Suburb Tier, Property Size, RBA Interest Rate, Buyer/Seller Demand, House Photo Condition*).

---

## Frontend UI/UX Features (`frontend/`)
* **Real Australian Address Autocomplete:** Instant search across 40 benchmark suburbs in all 8 states/territories + live OpenStreetMap Nominatim Australia lookup.
* **House Photo Upload & Live Vision Scoring:** Drag-and-drop any house photo (JPG/PNG/WebP) to inspect visual condition sub-scores and dollar valuation impact.
* **Interactive RBA Cash Rate Simulator:** Slide the RBA cash rate (`1.50%–5.75%`) to see predicted house value & 80% LVR monthly mortgage repayments shift in real time.
* **Suburb Buyer vs. Seller Behaviour Panel:** Buyer demand vs. seller supply gauges, market regime tag, days on market, clearance rate, vendor discounting, comparable sales, and embedded map pin.
* **ML Benchmark Modal:** Live view of the 5-model holdout benchmark, 4-stage ablation table, 90% conformal coverage, and per-state accuracy across `NSW, VIC, QLD, WA, SA, TAS, ACT, NT`.

---

## Quickstart

### 1. Train & Run the FastAPI ML Backend
```bash
cd aus-propval-ml
python3 -m venv backend/.venv
source backend/.venv/bin/activate
pip install -r backend/requirements.txt

# Train 5-model benchmark, ablation study & conformal calibration
PYTHONPATH=. python -m backend.ml.train

# Run automated ML & API tests
PYTHONPATH=. pytest -v backend/tests/test_ml_and_api.py

# Start FastAPI server on http://localhost:8000 (Swagger docs at /docs)
PYTHONPATH=. uvicorn backend.api.main:app --reload --port 8000
```

### 2. Run the Next.js Frontend
```bash
cd frontend
npm install
npm run dev
```
Open **http://localhost:3000** in your browser.

### 3. Deploy Free for Live Portfolio Demo
* **Backend (`Dockerfile`):** Deploy directly to **Render**, **Railway**, or **Hugging Face Spaces (Docker)** — the Dockerfile pre-trains the model during build for instant cold starts.
* **Frontend (`frontend/`):** Import this GitHub repo in **Vercel**, set Root Directory to `frontend`, and set `NEXT_PUBLIC_API_URL` to your deployed FastAPI URL.

---

## Future Extensibility Roadmap
* **Real Bulk Government Sales Adapters:** Plug in weekly **NSW Valuer General** / **VIC** / **QLD** sales CSVs directly into `backend/data/`.
* **Deep Vision Backbone Upgrade:** Implement `VisionEncoder` in `backend/ml/vision.py` with `OpenCLIP` / `ConvNeXt` on GPU for multi-room interior + exterior kitchen/bathroom scoring.
* **Multi-Task Forecasting:** Extend the shared backbone to predict *Weekly Rental Yield*, *Auction Over-Reserve Probability*, and *Days-on-Market Survival Curves*.

---

## Repository Structure
```text
aus-propval-ml/
├── Dockerfile                    # Production FastAPI + pre-trained ML Docker image
├── docker-compose.yml            # Full-stack local orchestration
├── backend/
│   ├── data/
│   │   ├── rba_cash_rate.csv     # Official RBA F1/F5 interest rate & macro history (2016–2026)
│   │   ├── aus_suburbs.json      # 40 suburbs & sample addresses across all 8 AU states/territories
│   │   └── generate_dataset.py   # Reproducible all-Australia multimodal dataset builder
│   ├── ml/
│   │   ├── vision.py             # 16-D architectural vision encoder + extensible VisionEncoder ABC
│   │   ├── features.py           # 58-feature property + RBA + suburb behaviour + vision pipeline
│   │   ├── hybrid_model.py       # HybridMacroResidualRegressor (Ridge trend + GBDT residual)
│   │   ├── train.py              # Out-of-time 5-model benchmark, ablation & conformal calibration
│   │   └── predictor.py          # Production inference, TreeSHAP waterfall & RBA sensitivity sweep
│   ├── api/
│   │   ├── schemas.py            # Pydantic v2 schemas
│   │   └── main.py               # FastAPI REST + multipart image upload endpoints
│   └── tests/
│       └── test_ml_and_api.py    # End-to-end pytest suite
└── frontend/                     # Next.js 15 + TypeScript + Tailwind v4 + Recharts PropTech UI
```
