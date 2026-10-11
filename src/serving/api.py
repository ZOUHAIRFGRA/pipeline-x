from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.cleaning.sanitizer import Sanitizer
from src.config.settings import BEST_MODEL_PATH, SANITIZER_PATH, TARGET_COLUMN

app = FastAPI(title="Pipeline-X API")


class FeaturePayload(BaseModel):
    features: dict[str, Any]


def _load_artifacts() -> tuple[object, Sanitizer]:
    model_path = Path(BEST_MODEL_PATH)
    sanitizer_path = Path(SANITIZER_PATH)
    if not model_path.exists() or not sanitizer_path.exists():
        raise HTTPException(status_code=503, detail="Model artifacts not found. Run the training pipeline first.")
    model = joblib.load(model_path)
    sanitizer = joblib.load(sanitizer_path)
    return model, sanitizer


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: FeaturePayload) -> dict[str, Any]:
    if not payload.features:
        raise HTTPException(status_code=400, detail="No features provided.")

    try:
        model, sanitizer = _load_artifacts()
    except HTTPException:
        raise

    record = payload.features
    if TARGET_COLUMN in record:
        record = {key: value for key, value in record.items() if key != TARGET_COLUMN}

    frame = pd.DataFrame([record])
    cleaned = sanitizer.transform(frame)

    expected_features = list(getattr(model, "feature_names_in_", cleaned.columns))
    missing = [feature for feature in expected_features if feature not in cleaned.columns]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing required features: {missing}")

    cleaned = cleaned[expected_features]
    prediction = model.predict(cleaned)
    return {
        "prediction": float(prediction[0]),
        "model_name": type(model).__name__,
        "status": "success",
    }
