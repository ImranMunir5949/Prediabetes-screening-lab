"""
FastAPI inference server for the Prediabetes screening model.
DISCLAIMER: educational screening demo, NOT a medical diagnosis.

Run (from project root):
    pip install -r requirements.txt
    uvicorn api.main:app --reload --port 8000
Endpoints:
    GET  /health      -> status + model names
    GET  /metrics     -> artifacts/metrics.json
    GET  /samples     -> artifacts/sample_predictions.json
    POST /predict     -> class, probabilities, risk score, anomaly flag, PCA + cluster context
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ml.features import CLASS_NAMES, RAW_FEATURES, engineer  # noqa: E402

ART = ROOT / "artifacts"
MODELS = ART / "models"

try:
    clf = joblib.load(MODELS / "best_classifier.joblib")
    reg = joblib.load(MODELS / "best_regressor.joblib")
    scaler = joblib.load(MODELS / "scaler.joblib")
    pca = joblib.load(MODELS / "pca2.joblib")
    kmeans = joblib.load(MODELS / "kmeans.joblib")
    iso = joblib.load(MODELS / "isolation_forest.joblib")
    meta = json.loads((MODELS / "meta.json").read_text())
except FileNotFoundError as e:  # clear message instead of a stack trace
    raise SystemExit(f"Model artifacts missing ({e.filename}). Run: python train_prediabetes.py") from e

app = FastAPI(title="Prediabetes Screening API", version="1.0.0",
              description="Educational ML demo on CDC BRFSS 2015 survey features. Not a diagnosis.")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173"],
                   allow_methods=["GET", "POST"], allow_headers=["*"])


class Patient(BaseModel):
    """BRFSS codes. Binary fields: 0 = no, 1 = yes."""
    HighBP: int = Field(ge=0, le=1)
    HighChol: int = Field(ge=0, le=1)
    CholCheck: int = Field(1, ge=0, le=1)
    BMI: float = Field(ge=12, le=98)
    Smoker: int = Field(ge=0, le=1)
    Stroke: int = Field(0, ge=0, le=1)
    HeartDiseaseorAttack: int = Field(0, ge=0, le=1)
    PhysActivity: int = Field(ge=0, le=1)
    Fruits: int = Field(ge=0, le=1)
    Veggies: int = Field(ge=0, le=1)
    HvyAlcoholConsump: int = Field(0, ge=0, le=1)
    AnyHealthcare: int = Field(1, ge=0, le=1)
    NoDocbcCost: int = Field(0, ge=0, le=1)
    GenHlth: int = Field(ge=1, le=5, description="1 excellent .. 5 poor")
    MentHlth: int = Field(0, ge=0, le=30, description="bad mental health days in last 30")
    PhysHlth: int = Field(0, ge=0, le=30, description="bad physical health days in last 30")
    DiffWalk: int = Field(0, ge=0, le=1)
    Sex: int = Field(ge=0, le=1, description="0 female, 1 male")
    Age: int = Field(ge=1, le=13, description="BRFSS age code: 1=18-24 ... 13=80+")
    Education: int = Field(ge=1, le=6)
    Income: int = Field(ge=1, le=8)

    model_config = {"json_schema_extra": {"example": {
        "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 31, "Smoker": 0, "Stroke": 0,
        "HeartDiseaseorAttack": 0, "PhysActivity": 0, "Fruits": 1, "Veggies": 1, "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 3, "MentHlth": 2, "PhysHlth": 5, "DiffWalk": 0,
        "Sex": 1, "Age": 9, "Education": 5, "Income": 6}}}


@app.get("/health")
def health():
    return {"status": "ok", "classifier": meta["best_classifier"], "regressor": meta["best_regressor"],
            "data_source": meta["data_source"]}


@app.get("/metrics")
def metrics():
    return json.loads((ART / "metrics.json").read_text())


@app.get("/samples")
def samples():
    return json.loads((ART / "sample_predictions.json").read_text())


@app.post("/predict")
def predict(p: Patient):
    raw = pd.DataFrame([p.model_dump()])[RAW_FEATURES]
    X = engineer(raw).to_numpy()
    try:
        proba = clf.predict_proba(X)[0]
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Model failed: {e}") from e
    Xs = scaler.transform(X)
    reg_pred = float(reg.predict(X)[0])
    pc = pca.transform(Xs)[0]
    cluster = int(kmeans.predict(Xs)[0])
    profile = meta["cluster_profiles"][cluster]
    return {
        "predicted": CLASS_NAMES[int(np.argmax(proba))],
        "probabilities": {CLASS_NAMES[i]: round(float(v), 4) for i, v in enumerate(proba)},
        "risk_score": round(float(np.clip(reg_pred / 2 * 100, 0, 100)), 1),
        "risk_score_note": "Proxy: regression on ordinal Diabetes_012 (0/1/2) scaled to 0-100. Not an HbA1c value.",
        "anomaly": bool(iso.predict(Xs)[0] == -1),
        "anomaly_score": round(float(-iso.score_samples(Xs)[0]), 4),
        "pca": [round(float(pc[0]), 3), round(float(pc[1]), 3)],
        "cluster": cluster, "cluster_label": profile["label"], "cluster_class_rates": profile["class_rates"],
        "model": meta["best_classifier"], "source": "api",
        "disclaimer": "Educational screening estimate only. Not a diagnosis. See a doctor for HbA1c / fasting glucose tests.",
    }
