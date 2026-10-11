from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import f1_score, mean_squared_error
from sklearn.model_selection import train_test_split

from src.config.settings import BEST_MODEL_PATH, MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI, MLRUNS_DIR, MODELS_DIR, SEED

try:
    from xgboost import XGBClassifier, XGBRegressor
except ImportError:  # pragma: no cover - dependency may be missing in some environments.
    XGBClassifier = None  # type: ignore[assignment]
    XGBRegressor = None  # type: ignore[assignment]


def _is_classification_target(series: pd.Series) -> bool:
    unique = series.dropna().unique()
    return len(unique) <= 10 and series.nunique() <= 10


def _score_model(model, y_test, preds):
    if hasattr(model, "predict_proba") and not isinstance(y_test.iloc[0] if len(y_test) else 0, (int, float)):
        return f1_score(y_test, preds, average="weighted"), "f1_weighted"
    if hasattr(model, "predict_proba") and len(pd.Series(y_test).unique()) <= 10:
        return f1_score(y_test, preds, average="weighted"), "f1_weighted"
    return mean_squared_error(y_test, preds) ** 0.5, "rmse"


def train_models(df: pd.DataFrame, target_col: str) -> dict:
    """Train baseline models and save the best-scoring artifact to disk."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    classification = _is_classification_target(y)
    model_specs: list[tuple[str, object]] = [
        ("RandomForestClassifier", RandomForestClassifier(random_state=SEED, n_estimators=200))
        if classification
        else ("RandomForestRegressor", RandomForestRegressor(random_state=SEED, n_estimators=200))
    ]

    if classification:
        if XGBClassifier is not None:
            model_specs.append(("XGBClassifier", XGBClassifier(random_state=SEED, n_estimators=200, objective="binary:logistic" if y.nunique() == 2 else "multi:softprob", eval_metric="logloss")))
    else:
        if XGBRegressor is not None:
            model_specs.append(("XGBRegressor", XGBRegressor(random_state=SEED, n_estimators=200, objective="reg:squarederror")))

    best_model = None
    best_name = ""
    best_metric = float("-inf") if classification else float("inf")
    best_metric_name = ""
    last_run = None

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for model_name, model in model_specs:
        try:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            metric_value, metric_name = _score_model(model, y_test, preds)
            metric_value = float(metric_value)

            with mlflow.start_run(run_name=model_name.lower()) as run:
                mlflow.log_param("model_name", model_name)
                mlflow.log_param("n_estimators", getattr(model, "n_estimators", "n/a"))
                mlflow.log_param("target_type", "classification" if classification else "regression")
                mlflow.log_metric(metric_name, metric_value)
                if "XGB" in model_name and hasattr(mlflow, "xgboost"):
                    mlflow.xgboost.log_model(model, artifact_path="model")
                else:
                    mlflow.sklearn.log_model(model, artifact_path="model")

            if (classification and metric_value > best_metric) or (not classification and metric_value < best_metric):
                best_model = model
                best_name = model_name
                best_metric = metric_value
                best_metric_name = metric_name
                last_run = run
        except Exception as exc:
            print(f"Model {model_name} failed to train: {exc}")
            continue

    if best_model is None:
        raise RuntimeError("No valid model could be trained on the provided dataset.")

    best_model_path = BEST_MODEL_PATH
    joblib.dump(best_model, best_model_path)

    result = {
        "model_name": best_name,
        "best_model": best_model,
        "best_model_path": str(best_model_path),
        best_metric_name: best_metric,
        "run_id": last_run.info.run_id if last_run is not None else None,
        "n_features": X.shape[1],
        "target_type": "classification" if classification else "regression",
    }
    return result
