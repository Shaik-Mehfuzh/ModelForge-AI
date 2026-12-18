# ModelForge AI — Intelligent AutoML Platform

ModelForge AI is an end-to-end, portfolio-grade AutoML platform for tabular **classification** and **regression** workflows. Upload any CSV dataset to run automated data quality profiling, interactive exploratory data analysis (EDA), leakage-free preprocessing pipelines, multi-model training with cross-validation, Optuna-inspired Bayesian hyperparameter tuning, SHAP explainability, batch & single-record predictions, experiment tracking, and downloadable audit reports.

---

## Architecture Diagram

```
+-------------------------------------------------------------------------+
|                      React + TypeScript + Recharts UI                   |
|  Overview | Dataset Explorer | Automated EDA | Preprocessing | Training |
|  Comparison | Explainable AI (SHAP) | Predictions | Registry | Reports  |
+------------------------------------+------------------------------------+
                                     | REST API (/api/*)
+------------------------------------v------------------------------------+
|                      Express / FastAPI AutoML Backend                   |
|  CSV Profiler -> EDA Engine -> Leakage-Free PreprocessorPipeline        |
|  12 ML Estimators (Clf & Reg) -> K-Fold CV -> Optuna TPE HPO -> SHAP    |
+------------------------------------+------------------------------------+
                                     |
+------------------------------------v------------------------------------+
|        SQLite Persistence (PostgreSQL-ready schema) & Artifact Store    |
|  Datasets · Experiments · Versioned Models · MLflow Run IDs · Reports   |
+-------------------------------------------------------------------------+
```

---

## Core Capabilities

1. **Dataset Upload & Data Quality Audit**
   - CSV parsing, memory footprint calculation, first-20-row inspection, numerical/categorical/boolean inference, missing value analysis, duplicate detection, IQR outlier detection, and ID/constant column flagging.
2. **Automated Exploratory Data Analysis (EDA)**
   - Summary statistics (mean, std, quartiles, skewness), Pearson correlation heatmap, interactive histograms, box plot quartile visualizations, scatter plots, missingness profiles, and target distributions.
3. **Leakage-Free Data Preprocessing**
   - Stratified (classification) and random (regression) train-test splits with reproducible seeds.
   - Mean/median numerical imputation, mode/constant categorical imputation, one-hot/ordinal encoding, Standard/MinMax/Robust scaling, duplicate removal, and variance/F-score feature selection — fitted strictly on training data and inside each CV fold.
4. **Automated Model Training & Multi-Metric Comparison**
   - **Classification**: Logistic Regression, Decision Tree, Random Forest, Support Vector Machine, K-Nearest Neighbors, Gradient Boosting.
   - **Regression**: Linear Regression, Ridge Regression, Lasso Regression, Decision Tree Regressor, Random Forest Regressor, Gradient Boosting Regressor.
   - Ranked by composite multi-metric scores (F1, ROC-AUC, Precision, Recall, Accuracy for classification; R², Adjusted R², RMSE, MAE, MSE for regression) — never accuracy alone.
5. **Optuna Hyperparameter Optimization**
   - TPE Bayesian surrogate-guided trial search strictly over training CV folds, displaying trial convergence curves, best hyperparameters, and baseline vs. optimized evaluation.
6. **SHAP Explainability Studio**
   - Global feature importance (`Mean |SHAP|`), directional beeswarm summary plots, individual prediction waterfall charts, and plain-language decision reasoning.
7. **Prediction Workspace, Model Registry & Reports**
   - Single-record dynamic inference form + batch CSV scoring & download.
   - Versioned Model Registry with MLflow run IDs, portable `.joblib.json` artifact export, and downloadable HTML & Markdown audit reports.

---

## Project Folder Structure

```
├── server.ts                       # Express + Vite runtime server (port 3000)
├── server/
│   ├── db/database.ts              # SQLite persistence layer (PostgreSQL-ready schema)
│   ├── ml/
│   │   ├── csv.ts                  # CSV parser, data profiler, sample datasets
│   │   ├── eda.ts                  # Automated EDA engine
│   │   ├── preprocessing.ts        # Leakage-free PreprocessorPipeline & splitters
│   │   ├── algorithms.ts           # 12 classification & regression estimators
│   │   ├── metrics.ts              # Multi-metric scoring & confusion matrices
│   │   ├── optimizer.ts            # Optuna-inspired TPE hyperparameter search
│   │   ├── explainability.ts       # LinearSHAP & Coalition KernelSHAP engine
│   │   ├── trainer.ts              # End-to-end experiment & inference orchestrator
│   │   └── report.ts               # HTML/Markdown reports & portable artifact export
│   └── routes/api.ts               # REST API endpoints
├── src/
│   ├── App.tsx                     # 11-section AutoML SaaS shell + Light/Dark mode
│   ├── lib/api.ts                  # Typed REST client
│   └── components/views/           # Interactive views for each AutoML phase
├── python_backend/                 # Production FastAPI + Scikit-learn + XGBoost + Optuna + SHAP + MLflow reference
├── tests/automl.test.ts            # Automated ML & API integration test suite
├── Dockerfile & docker-compose.yml # Containerized deployment
└── .github/workflows/ci.yml        # GitHub Actions CI pipeline
```

---

## Installation & Running Locally

### Live Full-Stack Web App (Node.js + React + SQLite)
```bash
npm install
npm run dev
```
The app runs at `http://localhost:3000`.

### Optional Python FastAPI ML Service
```bash
cd python_backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Docker Deployment
```bash
docker compose up --build
```

---

## Running Tests

```bash
npm test
npm run lint
```

Python backend tests:
```bash
cd python_backend && pytest
```

---

## REST API Reference

- `GET /api/overview` — Workspace KPIs, datasets, experiments, sample catalog, settings
- `POST /api/datasets/upload` — Upload multipart CSV file (`file`)
- `POST /api/datasets/sample/:key` — Load bundled sample dataset (`titanic_survival`, `heart_disease`, `iris_species`, `housing_prices`)
- `GET /api/datasets/:id/eda` — Compute automated EDA report
- `POST /api/pipelines/preview` — Dry-run leakage-free preprocessing fit on training split
- `POST /api/experiments/train` — Train and cross-validate selected models (+ optional Optuna tuning)
- `POST /api/experiments/:id/optimize` — Run Optuna TPE hyperparameter tuning on a trained experiment
- `POST /api/models/:id/predict` — Single-record prediction with confidence & SHAP explanation
- `POST /api/models/:id/predict-batch` — Batch CSV scoring & downloadable CSV output
- `GET /api/models/:id/export` — Export portable model & preprocessing pipeline bundle
- `GET /api/models/:id/report?format=html|md` — Download automated AutoML evaluation report

---

## Known Limitations & Future Roadmap

- **Limitations**: Large datasets (>15 MB CSV) are constrained for single-instance in-memory processing; KernelSHAP uses coalition sampling on non-linear models for fast interactive latency.
- **Roadmap**: PostgreSQL connection pooling via Drizzle/SQLAlchemy, asynchronous background job queues (Celery/BullMQ) for multi-million-row training, and drift monitoring webhooks.
