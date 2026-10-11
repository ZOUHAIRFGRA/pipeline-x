# Pipeline-X

![CI](https://github.com/ZOUHAIRFGRA/pipeline-x/actions/workflows/ci.yml/badge.svg)

Pipeline-X is an automated MLOps pipeline that turns deliberately dirty tabular
data into validated model artifacts and a Dockerized FastAPI prediction service.
It demonstrates reusable sanitization, leakage prevention, experiment tracking,
model selection, and inference-time schema enforcement in one compact project.

## What it demonstrates

- Generates reproducibly corrupted California Housing regression data and Breast
  Cancer classification data.
- Learns numeric medians and categorical modes once, then reuses the fitted
  sanitizer during inference.
- Removes ID-like and target-derived features before training.
- Compares Random Forest and XGBoost models using RMSE or weighted F1.
- Logs training runs to a local MLflow file store.
- Serializes the winning sklearn artifact with `skops` and exposes it through
  FastAPI.
- Provides a multi-seed benchmark that persists comparable metrics to CSV.

## Architecture

```mermaid
flowchart LR
    A[Source dataset] --> B[Dirty data generator]
    B --> C[Reusable Sanitizer]
    C --> D[Leakage validation]
    D --> E[Random Forest / XGBoost]
    E --> F[MLflow tracking]
    E --> G[Model + sanitizer artifacts]
    G --> H[Dockerized FastAPI]
    H --> I[Health and prediction endpoints]
```

The training path is:

`Raw data -> Sanitizer -> Leakage validation -> Model selection -> MLflow + artifacts`

The serving path is:

`Request features -> Persisted Sanitizer -> Trained feature schema -> Prediction`

## Quick start

### Local training

Use Python 3.11 or newer:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
python run_pipeline.py
```

This creates:

- `data/dirty_data.csv`
- `models/best_model.joblib`
- `models/sanitizer.joblib`
- MLflow runs under `mlruns/`

### Run the benchmark

Evaluate both supported datasets across five deterministic seeds:

```bash
python benchmark.py --output data/benchmark_metrics.csv
```

The output contains one row per dataset/seed combination with the selected
model, metric, feature count, dropped leakage features, and failure details.

### Run the API locally

After training:

```bash
uvicorn src.serving.api:app --host 0.0.0.0 --port 8000
```

Check service health:

```bash
curl http://localhost:8000/health
```

Send a California Housing prediction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"features\":{\"MedInc\":8.3,\"HouseAge\":41.0,\"AveRooms\":6.98,\"AveBedrms\":1.02,\"Population\":322.0,\"AveOccup\":2.55,\"Latitude\":37.88,\"Longitude\":-122.23}}"
```

### Run with Docker

The Compose configuration mounts the project directory so local artifacts are
available to the container and Uvicorn reloads when source files change:

```bash
python run_pipeline.py
docker compose up --build
```

Then call `http://localhost:8000/health` or the `/predict` request above.
Stop the service with:

```bash
docker compose down
```

Port `8000` must be available on the host.

## Design decisions and trade-offs

### Reusable, stateful sanitization

The `Sanitizer` fits medians and modes on training data and is persisted beside
the model. Serving uses that same fitted object rather than re-learning values
from each request, preventing training/inference drift.

### Defensive feature enforcement

The API reads the model's trained feature names, rejects missing required
features, removes unexpected columns from the prediction frame, and excludes a
client-supplied target. This prevents the common training/serving shape mismatch
that otherwise causes runtime prediction failures.

### Leakage prevention

The validator removes columns matching ID- and target-leakage patterns such as
`id`, `future`, `target`, `label`, and `score`. It also removes numeric features
whose absolute Pearson correlation with the target exceeds the configured
threshold.

### Safer model persistence

MLflow sklearn artifacts use `skops` with only the reviewed
`sklearn.tree._tree.Tree` type trusted. The application also stores a local
joblib artifact for the simple serving path; those artifacts must only be
loaded from a trusted project workspace.

### Local-first MLflow

MLflow uses a file-backed `mlruns/` store to keep the project self-contained.
This is convenient for a portfolio project and local review, while a shared
tracking server and artifact store would be the next step for team or
production deployment.

## Project layout

```text
src/
├── cleaning/       # Stateful data sanitizer
├── config/         # Paths, thresholds, and runtime settings
├── data/           # Dirty regression/classification dataset generation
├── serving/        # FastAPI application and request validation
├── training/       # Model training, selection, and orchestration
└── validation/     # Leakage detection
tests/              # Unit and integration-style smoke tests
benchmark.py        # Multi-dataset, multi-seed evaluation
run_pipeline.py     # Generate data and train the default model
```

## Quality checks

Run the same test suite used by CI:

```bash
pytest -q
```

The GitHub Actions workflow installs `requirements.txt` on Python 3.11 and
runs the complete test suite on every push and pull request.
