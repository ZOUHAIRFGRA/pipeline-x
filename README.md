# Pipeline-X

A lightweight MLOps starter project demonstrating data sanitization, leakage detection, model training, MLflow tracking, and a FastAPI inference API.

## Features
- dirty dataset generation
- reusable cleaning logic
- leakage validation
- baseline model training
- regression and classification dataset variants
- reproducible multi-seed benchmark CSV output
- MLflow artifact tracking
- FastAPI prediction endpoint

## Quick start
```bash
pip install -r requirements.txt
python run_pipeline.py
```

Run the benchmark across both supported dataset types and save metrics:

```bash
python benchmark.py --output data/benchmark_metrics.csv
```

The benchmark records one row per dataset and seed, including the selected
model, metric, dropped leakage features, and failure details when a run cannot
be completed.
