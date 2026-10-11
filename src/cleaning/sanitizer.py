from __future__ import annotations

import re
from typing import Any

import pandas as pd


class Sanitizer:
    """Reusable fitter/transformer for noisy tabular data."""

    def __init__(self) -> None:
        self.numeric_medians_: dict[str, float] = {}
        self.categorical_modes_: dict[str, Any] = {}

    @staticmethod
    def _is_numeric_like(series: pd.Series) -> bool:
        if pd.api.types.is_numeric_dtype(series):
            return True
        coerced = pd.to_numeric(series, errors="coerce")
        valid_ratio = coerced.notna().mean()
        return bool(valid_ratio > 0.5)

    def fit(self, df: pd.DataFrame) -> "Sanitizer":
        for col in df.columns:
            series = df[col]
            if self._is_numeric_like(series):
                numeric_values = pd.to_numeric(series, errors="coerce")
                if numeric_values.notna().any():
                    self.numeric_medians_[col] = float(numeric_values.median())
                else:
                    self.numeric_medians_[col] = 0.0
            else:
                mode = series.mode(dropna=True)
                self.categorical_modes_[col] = mode.iloc[0] if not mode.empty else None
        return self

    def _clean_numeric_value(self, value: Any) -> Any:
        if pd.isna(value):
            return value
        if isinstance(value, (int, float)):
            return float(value)
        text = str(value).strip()
        if not text:
            return None
        text = text.replace(",", "")
        text = re.sub(r"[^0-9.\-eE]", "", text)
        if text in {"", ".", "-", "--", "nan", "NaN", "N/A", "n/a"}:
            return None
        try:
            return float(text)
        except ValueError:
            return None

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.copy()
        for col in cleaned.columns:
            if col in self.numeric_medians_:
                cleaned[col] = pd.to_numeric(cleaned[col].map(self._clean_numeric_value), errors="coerce")
                cleaned[col] = cleaned[col].fillna(self.numeric_medians_[col])
            elif col in self.categorical_modes_:
                cleaned[col] = cleaned[col].fillna(self.categorical_modes_[col])
            else:
                cleaned[col] = cleaned[col].map(lambda value: self._clean_numeric_value(value) if pd.notna(value) else value)
                mode = cleaned[col].mode(dropna=True)
                if not mode.empty:
                    cleaned[col] = cleaned[col].fillna(mode.iloc[0])
        return cleaned

    def transform_record(self, record: dict[str, Any]) -> dict[str, Any]:
        frame = pd.DataFrame([record])
        return self.transform(frame).iloc[0].to_dict()
