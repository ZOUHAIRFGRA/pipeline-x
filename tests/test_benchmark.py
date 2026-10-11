import pandas as pd

from benchmark import run_benchmark


def test_benchmark_persists_metrics_for_each_dataset_and_seed(tmp_path):
    output_path = tmp_path / "metrics.csv"
    metrics = run_benchmark(
        output_path,
        seeds=(7,),
        datasets=("california_housing", "breast_cancer"),
    )

    persisted = pd.read_csv(output_path)
    assert len(metrics) == 2
    assert len(persisted) == 2
    assert set(persisted["status"]) == {"success"}
    assert set(persisted["target_type"]) == {"regression", "classification"}
