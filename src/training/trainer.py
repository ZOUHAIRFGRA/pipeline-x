from __future__ import annotations

import os
import warnings

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings(
    "ignore",
    message=r'Field "model_name" in PromptModelConfig.*',
    category=UserWarning,
)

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


def _score_model(model, y_test, preds, classification: bool):
    if classification:
        return f1_score(y_test, preds, average="weighted"), "f1_weighted"
    return mean_squared_error(y_test, preds) ** 0.5, "rmse"


def train_models(df: pd.DataFrame, target_col: str, seed: int = SEED) -> dict:
    """Train baseline models and save the best-scoring artifact to disk."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed,
        stratify=y if _is_classification_target(y) else None,
    )

    classification = _is_classification_target(y)
    model_specs: list[tuple[str, object]] = [
        ("RandomForestClassifier", RandomForestClassifier(random_state=seed, n_estimators=200))
        if classification
        else ("RandomForestRegressor", RandomForestRegressor(random_state=seed, n_estimators=200))
    ]

    if classification:
        if XGBClassifier is not None:
            xgb_params = {
                "random_state": seed,
                "n_estimators": 200,
                "objective": "binary:logistic" if y.nunique() == 2 else "multi:softprob",
                "eval_metric": "logloss",
            }
            if y.nunique() > 2:
                xgb_params["num_class"] = int(y.nunique())
            model_specs.append(("XGBClassifier", XGBClassifier(**xgb_params)))
    else:
        if XGBRegressor is not None:
            model_specs.append(("XGBRegressor", XGBRegressor(random_state=seed, n_estimators=200, objective="reg:squarederror")))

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
            metric_value, metric_name = _score_model(model, y_test, preds, classification)
            metric_value = float(metric_value)

            with mlflow.start_run(run_name=model_name.lower()) as run:
                mlflow.log_param("model_name", model_name)
                mlflow.log_param("n_estimators", getattr(model, "n_estimators", "n/a"))
                mlflow.log_param("random_state", seed)
                mlflow.log_param("target_type", "classification" if classification else "regression")
                mlflow.log_metric(metric_name, metric_value)
                if "XGB" in model_name and hasattr(mlflow, "xgboost"):
                    mlflow.xgboost.log_model(model, name="model")
                else:
                    mlflow.sklearn.log_model(
                        model,
                        name="model",
                        serialization_format="skops",
                        skops_trusted_types=["sklearn.tree._tree.Tree"],
                    )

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
