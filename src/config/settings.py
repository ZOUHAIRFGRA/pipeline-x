from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MLRUNS_DIR = BASE_DIR / "mlruns"

RAW_DATA_PATH = DATA_DIR / "dirty_data.csv"
CLEAN_DATA_PATH = DATA_DIR / "clean_data.csv"
SANITIZER_PATH = MODELS_DIR / "sanitizer.joblib"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"

SEED = 42
TARGET_COLUMN = "target"
CORRELATION_THRESHOLD = 0.95
ID_PATTERN = r"(?i).*id.*"
LEAKAGE_NAME_PATTERN = r"(?i)(.*id.*|.*future.*|.*target.*|.*label.*|.*score.*)"

MLFLOW_TRACKING_URI = "file:///" + str(MLRUNS_DIR.resolve()).replace('\\', '/')
MLFLOW_EXPERIMENT_NAME = "pipeline_x"

API_HOST = "0.0.0.0"
API_PORT = 8000
