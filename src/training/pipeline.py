from __future__ import annotations

import pandas as pd

from src.cleaning.sanitizer import Sanitizer
from src.config.settings import BEST_MODEL_PATH, SANITIZER_PATH, TARGET_COLUMN
from src.training.trainer import train_models
from src.validation.leakage import drop_leaky_features
import joblib


def run_training_pipeline(df: pd.DataFrame) -> dict:
    """Run the complete preprocessing + validation + training workflow."""
    sanitizer = Sanitizer().fit(df)
    clean_df = sanitizer.transform(df)
    filtered_df, dropped = drop_leaky_features(clean_df, TARGET_COLUMN)
    result = train_models(filtered_df, TARGET_COLUMN)
    result["dropped_features"] = dropped

    SANITIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(sanitizer, SANITIZER_PATH)
    result["sanitizer_path"] = str(SANITIZER_PATH)
    result["model_path"] = str(BEST_MODEL_PATH)
    return result
