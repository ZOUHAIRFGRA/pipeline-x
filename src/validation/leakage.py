from __future__ import annotations

import re

import pandas as pd


def _matches_leakage_name(column_name: str) -> bool:
    return bool(re.search(r"(?i)(.*id.*|.*future.*|.*target.*|.*label.*|.*score.*)", column_name))


def drop_leaky_features(
    df: pd.DataFrame,
    target_col: str,
    corr_threshold: float = 0.95,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Remove ID-like columns and features excessively correlated with the target."""
    dropped: list[dict[str, str]] = []
    working = df.copy()

    for col in list(working.columns):
        if col == target_col:
            continue
        if _matches_leakage_name(str(col)):
            working = working.drop(columns=[col])
            dropped.append({"column": col, "reason": "id_like_or_target_leakage"})

    if target_col in working.columns:
        corr = working.corr(numeric_only=True)[target_col]
        for col in list(working.columns):
            if col == target_col:
                continue
            value = corr.get(col, 0)
            if abs(float(value)) > corr_threshold:
                working = working.drop(columns=[col])
                dropped.append({"column": col, "reason": "high_correlation_with_target"})

    return working, dropped
