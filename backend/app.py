"""LoanIntel AI API. An educational prediction service, not a lender."""
from __future__ import annotations
import json
import math
import os
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

ARTIFACTS = Path(__file__).parent / "artifacts"
DISCLAIMER = ("Educational research prototype based on historical data. "
              "Not an actual lending decision, credit assessment, or guarantee.")
app = FastAPI(title="LoanIntel AI", version="1.0.0", description=DISCLAIMER)
origins = [s.strip() for s in os.environ.get("FRONTEND_ORIGINS", "*").split(",")]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type"])

class Applicant(BaseModel):
    no_of_dependents: int = Field(ge=0, le=20)
    self_employed: Literal["Yes", "No"]
    income_annum: float = Field(ge=0, le=1e12)
    loan_amount: float = Field(gt=0, le=1e12)
    loan_term: int = Field(ge=1, le=40)
    cibil_score: int = Field(ge=300, le=900)
    residential_assets_value: float = Field(default=0, ge=0, le=1e12)
    commercial_assets_value: float = Field(default=0, ge=0, le=1e12)
    luxury_assets_value: float = Field(default=0, ge=0, le=1e12)
    bank_asset_value: float = Field(default=0, ge=0, le=1e12)

    @field_validator("income_annum", "loan_amount", "residential_assets_value",
                     "commercial_assets_value", "luxury_assets_value", "bank_asset_value")
    @classmethod
    def finite(cls, value):
        if not math.isfinite(value):
            raise ValueError("A finite number is required")
        return value

class Simulation(BaseModel):
    original: Applicant
    modified: Applicant

@lru_cache(maxsize=1)
def resources():
    names = ["model_metadata.json", "evaluation_metrics.json", "analytics_summary.json",
             "feature_importance.json", "feature_schema.json"]
    try:
        model = joblib.load(ARTIFACTS / "best_model.joblib")
        files = {name: json.loads((ARTIFACTS / name).read_text()) for name in names}
        return model, files
    except (OSError, ValueError, ImportError, AttributeError, ModuleNotFoundError) as exc:
        raise HTTPException(status_code=503, detail="Trained model artifacts are not deployed") from exc

def inference(applicant: Applicant):
    model, files = resources()
    values = applicant.model_dump()
    columns = files["model_metadata.json"]["features"]
    frame = pd.DataFrame([{col: values[col] for col in columns}])
    chance = float(model.predict_proba(frame)[0, 1])
    if not math.isfinite(chance) or chance < 0 or chance > 1:
        raise HTTPException(503, detail="Model produced an invalid probability")
    cutoff = float(files["model_metadata.json"]["threshold"])
    return {
        "assessment_id": str(uuid.uuid4()),
        "outcome": "Approved" if chance >= cutoff else "Rejected",
        "approval_probability": round(chance, 6),
        "rejection_probability": round(1 - chance, 6),
        "threshold": cutoff,
        "model": files["model_metadata.json"]["name"],
        "version": files["model_metadata.json"]["version"],
        "financial_summary": {"annual_income": values["income_annum"],
                              "loan_amount": values["loan_amount"],
                              "loan_term": values["loan_term"],
                              "cibil_score": values["cibil_score"]},
        "limitations": DISCLAIMER
    }

@app.get("/api/health")
def health():
    try:
        resources()
        return {"status": "ok", "model": "ready"}
    except HTTPException:
        return {"status": "degraded", "model": "not_loaded"}

@app.post("/api/predict")
def predict(applicant: Applicant):
    return inference(applicant)

@app.post("/api/explain")
def explain(applicant: Applicant):
    result = inference(applicant)
    _, files = resources()
    reference = files["model_metadata.json"]["reference_profile"]
    current = applicant.model_dump()
    factors = []
    for feature in files["model_metadata.json"]["features"]:
        comparison = dict(current)
        comparison[feature] = reference[feature]
        probability_without = inference(Applicant(**comparison))["approval_probability"]
        delta = round(result["approval_probability"] - probability_without, 5)
        factors.append({"feature": feature, "contribution": delta,
                        "description": "Change in estimated probability when this value is replaced by the training-data reference."})
    factors.sort(key=lambda item: abs(item["contribution"]), reverse=True)
    return {"prediction": result, "factors": factors,
            "method": "One-at-a-time feature replacement (not SHAP; non-causal)"}

@app.post("/api/simulate")
def simulate(payload: Simulation):
    before = inference(payload.original)
    after = inference(payload.modified)
    return {"original": before, "modified": after,
            "delta_probability": round(after["approval_probability"] - before["approval_probability"], 6),
            "limitations": DISCLAIMER}

@app.get("/api/models")
def models():
    return resources()[1]["evaluation_metrics.json"]

@app.get("/api/models/metrics")
def metrics():
    return resources()[1]["evaluation_metrics.json"]

@app.get("/api/analytics")
def analytics():
    return resources()[1]["analytics_summary.json"]

@app.get("/api/features")
def features():
    return resources()[1]["feature_schema.json"]

@app.get("/api/metadata")
def metadata():
    return resources()[1]["model_metadata.json"]

@app.get("/")
def root():
    return {"service": "LoanIntel AI API", "docs": "/docs", "health": "/api/health",
            "disclaimer": DISCLAIMER}
