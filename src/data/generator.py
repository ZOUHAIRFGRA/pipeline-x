from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing, load_breast_cancer


DatasetName = Literal["california_housing", "breast_cancer"]


def generate_dirty_data(
    output_path: str | Path,
    seed: int = 42,
    dataset: DatasetName = "california_housing",
) -> pd.DataFrame:
    """Generate a deterministic dirty regression or classification dataset."""
    rng = np.random.default_rng(seed)
    if dataset == "california_housing":
        source = fetch_california_housing(as_frame=True)
        df = source.frame.rename(columns={"MedHouseVal": "target"})
    elif dataset == "breast_cancer":
        source = load_breast_cancer(as_frame=True)
        df = source.frame.rename(columns={"target": "target"})
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns.tolist() if c != "target"]
    for col in numeric_cols:
        mask = rng.random(len(df)) < 0.10
        df.loc[mask, col] = np.nan

    corrupt_cols = numeric_cols[: min(5, len(numeric_cols))]
    for col in corrupt_cols:
        df[col] = df[col].astype(object)
        idx = rng.choice(df.index.to_numpy(), size=max(1, int(len(df) * 0.05)), replace=False)
        values: list[str | float] = []
        for value in df.loc[idx, col].to_numpy():
            if pd.isna(value):
                values.append("N/A")
            elif rng.random() < 0.5:
                values.append(f"{float(value):.4f}".rstrip("0").rstrip("."))
            else:
                values.append(f"${float(value):,.2f}")
        df.loc[idx, col] = values

    df["customer_id"] = np.arange(len(df), dtype=int)
    df["future_target_signal"] = df["target"] + rng.normal(0, 0.05, len(df))
    df["target_bucket"] = (df["target"] > df["target"].median()).astype(int)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
