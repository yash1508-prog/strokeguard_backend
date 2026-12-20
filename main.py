import os
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

APP_VERSION = "1.0.0"
DATA_PATH = os.getenv("STROKE_DATA_PATH", "healthcare-dataset-stroke-data.csv")
MODEL_PATH = "stroke_model.joblib"

FEATURES = [
    "gender", "age", "hypertension", "heart_disease", "ever_married",
    "work_type", "residence_type", "avg_glucose_level", "bmi", "smoking_status"
]
NUMERIC = ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi"]
CATEGORICAL = [
    "gender", "ever_married", "work_type", "residence_type", "smoking_status"
]

app = FastAPI(title="StrokeGuard AI API", version=APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
metrics: dict[str, Any] = {}
dataset_df: pd.DataFrame | None = None
history: list[dict[str, Any]] = []


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    gender: str
    age: float = Field(ge=0, le=120)
    hypertension: int = Field(ge=0, le=1)
    heart_disease: int = Field(ge=0, le=1)
    ever_married: str
    work_type: str
    residence_type: str | None = None
    Residence_type: str | None = None
    avg_glucose_level: float = Field(ge=0)
    bmi: float = Field(ge=0)
    smoking_status: str

    def to_features(self) -> dict[str, Any]:
        residence = self.residence_type or self.Residence_type
        if not residence:
            raise ValueError("residence_type or Residence_type is required")
        return {
            "gender": self.gender,
            "age": self.age,
            "hypertension": self.hypertension,
            "heart_disease": self.heart_disease,
            "ever_married": self.ever_married,
            "work_type": self.work_type,
            "residence_type": residence,
            "avg_glucose_level": self.avg_glucose_level,
            "bmi": self.bmi,
            "smoking_status": self.smoking_status,
        }


def train_and_load():
    global model, metrics, dataset_df
    if not os.path.exists(DATA_PATH):
        raise RuntimeError(f"Dataset not found: {DATA_PATH}")

            df = pd.read_csv(DATA_PATH)
        required = set([c for c in FEATURES if c != "residence_type"] + ["Residence_type", "stroke"])
        missing = required - set(df.columns)
        if missing:
            raise RuntimeError(f"Dataset is missing columns: {sorted(missing)}")

        source_cols = [c for c in FEATURES if c != "residence_type"] + ["stroke"]
        df = df[source_cols].copy()
        df["residence_type"] = pd.read_csv(DATA_PATH, usecols=["Residence_type"])["Residence_type"]
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["avg_glucose_level"] = pd.to_numeric(df["avg_glucose_level"], errors="coerce")
    df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
    df["hypertension"] = pd.to_numeric(df["hypertension"], errors="coerce").fillna(0)
    df["heart_disease"] = pd.to_numeric(df["heart_disease"], errors="coerce").fillna(0)
    df["stroke"] = pd.to_numeric(df["stroke"], errors="coerce").astype(int)
    dataset_df = df.copy()

    X = df[FEATURES]
    y = df["stroke"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("cat", categorical_pipe, CATEGORICAL),
    ])
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1
        ))
    ])
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    cm = confusion_matrix(y_test, predictions, labels=[0, 1]).tolist()
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    auc = float(roc_auc_score(y_test, probabilities))
    classifier = pipeline.named_steps["classifier"]
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = classifier.feature_importances_
    top_features = sorted(
        [{"feature": str(n).replace("num__", "").replace("cat__", ""),
          "importance": float(v)} for n, v in zip(feature_names, importances)],
        key=lambda x: x["importance"], reverse=True
    )[:15]

    metrics = {
        "model_name": "StrokeGuard Random Forest",
        "algorithm": "Random Forest Classifier",
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": auc,
        "confusion_matrix": cm,
        "roc_curve": [
            {"fpr": float(x), "tpr": float(yv)}
            for x, yv in zip(fpr[::max(1, len(fpr)//60)], tpr[::max(1, len(tpr)//60)])
        ],
        "feature_importance": top_features,
        "test_size": int(len(y_test)),
        "training_size": int(len(y_train)),
    }
    model = pipeline
    joblib.dump(pipeline, MODEL_PATH)


def safe_float(v):
    return float(v) if pd.notna(v) else None


def distribution(series, label_name="label"):
    counts = series.value_counts(dropna=False)
    return [{"label": str(k), "count": int(v)} for k, v in counts.items()]


def age_distribution():
    bins = [0, 18, 30, 45, 60, 75, 120]
    labels = ["0-17", "18-29", "30-44", "45-59", "60-74", "75+"]
    grouped = pd.cut(dataset_df["age"], bins=bins, labels=labels, right=False)
    return distribution(grouped)


@app.on_event("startup")
def startup_event():
    train_and_load()


@app.get("/")
def root():
    return {"name": "StrokeGuard AI API", "status": "running", "docs": "/docs"}


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_name": "StrokeGuard Random Forest",
        "version": APP_VERSION,
        "message": "API and model are ready" if model is not None else "Model is not loaded",
    }


@app.get("/api/dashboard")
def dashboard():
    if dataset_df is None:
        raise HTTPException(503, "Dataset is not loaded")
    total = int(len(dataset_df))
    positives = int(dataset_df["stroke"].sum())
    return {
        "total_records": total,
        "stroke_cases": positives,
        "non_stroke_cases": total - positives,
        "stroke_rate": positives / total * 100 if total else 0,
        "model_accuracy": metrics.get("accuracy"),
        "recent_predictions": history[:10],
        "stroke_distribution": [
            {"label": "No Stroke", "count": total - positives},
            {"label": "Stroke", "count": positives},
        ],
        "age_distribution": age_distribution(),
    }


@app.get("/api/dataset/summary")
def dataset_summary():
    if dataset_df is None:
        raise HTTPException(503, "Dataset is not loaded")
    stroke = dataset_df[dataset_df.stroke == 1]
    no_stroke = dataset_df[dataset_df.stroke == 0]
    glucose = dataset_df["avg_glucose_level"]
    return {
        "total_records": int(len(dataset_df)),
        "stroke_cases": int(dataset_df.stroke.sum()),
        "non_stroke_cases": int((dataset_df.stroke == 0).sum()),
        "stroke_distribution": [
            {"label": "No Stroke", "count": int((dataset_df.stroke == 0).sum())},
            {"label": "Stroke", "count": int(dataset_df.stroke.sum())},
        ],
        "age_distribution": age_distribution(),
        "bmi_distribution": distribution(pd.cut(
            dataset_df["bmi"], bins=[0, 18.5, 25, 30, 100],
            labels=["Underweight", "Normal", "Overweight", "Obese"]
        )),
        "gender_distribution": distribution(dataset_df["gender"]),
        "glucose_analysis": {
            "mean": safe_float(glucose.mean()),
            "median": safe_float(glucose.median()),
            "min": safe_float(glucose.min()),
            "max": safe_float(glucose.max()),
            "stroke_mean": safe_float(stroke["avg_glucose_level"].mean()),
            "non_stroke_mean": safe_float(no_stroke["avg_glucose_level"].mean()),
            "distribution": distribution(pd.cut(
                glucose, bins=[0, 80, 120, 160, 200, 1000],
                labels=["0-79", "80-119", "120-159", "160-199", "200+"]
            )),
        },
    }


@app.get("/api/model/metrics")
def model_metrics():
    return metrics


@app.post("/api/predict")
def predict(payload: PredictionRequest):
    if model is None:
        raise HTTPException(503, "Prediction model is not loaded")
    try:
        features = payload.to_features()
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    frame = pd.DataFrame([features], columns=FEATURES)
    probability = float(model.predict_proba(frame)[0][1])
    predicted = int(probability >= 0.5)
    if probability >= 0.5:
        risk_level = "High"
        label = "Stroke Risk Detected"
    elif probability >= 0.20:
        risk_level = "Moderate"
        label = "Elevated Model Score"
    else:
        risk_level = "Low"
        label = "Low Model Score"
    record = {
        "id": str(uuid4()),
        "prediction": predicted,
        "prediction_label": label,
        "risk_level": risk_level,
        "probability": probability,
        "confidence": max(probability, 1 - probability),
        "message": "Educational model output only. This is not a medical diagnosis or a clinically validated risk estimate.",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "input": features,
    }
    history.insert(0, record)
    del history[100:]
    return record


@app.get("/api/history")
def get_history():
    return {"items": history}


@app.delete("/api/history/{record_id}")
def delete_history(record_id: str):
    before = len(history)
    history[:] = [item for item in history if item["id"] != record_id]
    if len(history) == before:
        raise HTTPException(404, "Prediction history record not found")
    return {"status": "deleted", "id": record_id}
