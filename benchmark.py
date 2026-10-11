from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.generator import DatasetName, generate_dirty_data
from src.training.pipeline import run_training_pipeline


DEFAULT_SEEDS = (7, 21, 42, 88, 123)
DEFAULT_DATASETS: tuple[DatasetName, ...] = (
    "california_housing",
    "breast_cancer",
)


def run_benchmark(
    output_path: str | Path = "data/benchmark_metrics.csv",
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    datasets: tuple[DatasetName, ...] = DEFAULT_DATASETS,
) -> pd.DataFrame:
    """Run every dataset/seed combination and persist one row per evaluation."""
    rows: list[dict[str, object]] = []
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for dataset in datasets:
        for seed in seeds:
            raw_path = output_path.parent / f"{dataset}_{seed}_dirty.csv"
            try:
                frame = generate_dirty_data(raw_path, seed=seed, dataset=dataset)
                result = run_training_pipeline(frame, seed=seed)
                metric_name = "f1_weighted" if result["target_type"] == "classification" else "rmse"
                rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "status": "success",
                        "model_name": result["model_name"],
                        "target_type": result["target_type"],
                        "metric_name": metric_name,
                        "metric_value": result[metric_name],
                        "n_features": result["n_features"],
                        "dropped_features": json.dumps(result["dropped_features"]),
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "status": "failed",
                        "model_name": None,
                        "target_type": None,
                        "metric_name": None,
                        "metric_value": None,
                        "n_features": None,
                        "dropped_features": None,
                        "error": str(exc),
                    }
                )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_path, index=False)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Pipeline-X across datasets and seeds.")
    parser.add_argument("--output", default="data/benchmark_metrics.csv")
    args = parser.parse_args()
    metrics = run_benchmark(args.output)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
