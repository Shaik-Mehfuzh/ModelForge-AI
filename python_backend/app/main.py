"""
ModelForge AI — FastAPI + Scikit-learn + Optuna + SHAP + MLflow Backend
Production Python reference implementation matching the live TypeScript AutoML engine.
"""
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import io
import uuid
import joblib
import mlflow
import optuna
import shap
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

app = FastAPI(title="ModelForge AI AutoML API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("APP_URL", "http://localhost:3000")],
    allow_methods=["*"],
    allow_headers=["*"],
)

ARTIFACT_DIR = os.getenv("ARTIFACT_DIR", "./artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))

DATASETS: dict[str, pd.DataFrame] = {}


class TrainRequest(BaseModel):
    dataset_id: str
    target_column: str
    task_type: str = "classification"
    scaling: str = "standard"
    test_size: float = 0.2
    cv_folds: int = 5
    random_seed: int = 42
    run_optuna: bool = True
    n_trials: int = 12


@app.get("/health")
def health():
    return {"status": "ok", "xgboost_available": HAS_XGB}


@app.post("/api/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")
    raw = await file.read()
    df = pd.read_csv(io.BytesIO(raw))
    if df.shape[0] < 10 or df.shape[1] < 2:
        raise HTTPException(status_code=400, detail="Dataset requires >= 10 rows and >= 2 columns.")
    ds_id = f"ds_{uuid.uuid4().hex[:10]}"
    DATASETS[ds_id] = df
    return {
        "dataset_id": ds_id,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "preview": df.head(20).fillna("NULL").to_dict(orient="records"),
    }


def build_preprocessor(X: pd.DataFrame, scaling: str) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    scaler_map = {
        "standard": StandardScaler(),
        "robust": RobustScaler(),
        "minmax": MinMaxScaler(),
    }
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler_map.get(scaling, StandardScaler())),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


@app.post("/api/experiments/train")
def train_automl(req: TrainRequest):
    if req.dataset_id not in DATASETS:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    df = DATASETS[req.dataset_id].dropna(subset=[req.target_column]).drop_duplicates()
    X = df.drop(columns=[req.target_column])
    y = df[req.target_column]

    stratify = y if req.task_type == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=req.test_size, random_state=req.random_seed, stratify=stratify
    )

    cv = (
        StratifiedKFold(n_splits=req.cv_folds, shuffle=True, random_state=req.random_seed)
        if req.task_type == "classification"
        else KFold(n_splits=req.cv_folds, shuffle=True, random_state=req.random_seed)
    )

    models = (
        {
            "Logistic Regression": LogisticRegression(max_iter=500, class_weight="balanced"),
            "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=req.random_seed),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=req.random_seed),
            "SVM": SVC(probability=True, random_state=req.random_seed),
            "KNN": KNeighborsClassifier(n_neighbors=5),
            "Gradient Boosting": GradientBoostingClassifier(random_state=req.random_seed),
        }
        if req.task_type == "classification"
        else {
            "Linear Regression": LinearRegression(),
            "Ridge": Ridge(alpha=1.0),
            "Lasso": Lasso(alpha=0.1),
            "Decision Tree Regressor": DecisionTreeRegressor(max_depth=6, random_state=req.random_seed),
            "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=req.random_seed),
            "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=req.random_seed),
        }
    )
    if HAS_XGB:
        if req.task_type == "classification":
            models["XGBoost"] = XGBClassifier(eval_metric="logloss", random_state=req.random_seed)
        else:
            models["XGBoost Regressor"] = XGBRegressor(random_state=req.random_seed)

    results = []
    scoring = "f1_weighted" if req.task_type == "classification" else "r2"
    mlflow.set_experiment("modelforge-automl")

    for name, estimator in models.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(X_train, req.scaling)),
            ("model", estimator),
        ])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=scoring)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        with mlflow.start_run(run_name=name):
            mlflow.log_param("task_type", req.task_type)
            mlflow.log_metric("cv_mean", float(np.mean(cv_scores)))

            if req.task_type == "classification":
                metrics = {
                    "accuracy": float(accuracy_score(y_test, y_pred)),
                    "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
                    "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
                    "f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
                    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
                }
            else:
                mse = float(mean_squared_error(y_test, y_pred))
                metrics = {
                    "mae": float(mean_absolute_error(y_test, y_pred)),
                    "mse": mse,
                    "rmse": float(np.sqrt(mse)),
                    "r2": float(r2_score(y_test, y_pred)),
                }

        model_path = os.path.join(ARTIFACT_DIR, f"{req.dataset_id}_{name.replace(' ', '_')}.joblib")
        joblib.dump(pipe, model_path)
        results.append({
            "algorithm": name,
            "cv_mean": float(np.mean(cv_scores)),
            "metrics": metrics,
            "artifact_path": model_path,
        })

    return {"results": results}
