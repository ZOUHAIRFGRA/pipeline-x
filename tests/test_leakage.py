import pandas as pd

from src.validation.leakage import drop_leaky_features


def test_drop_leaky_features_removes_id_and_high_corr():
    df = pd.DataFrame({
        "customer_id": list(range(5)),
        "feature_a": [1, 2, 3, 4, 5],
        "target": [10, 20, 30, 40, 50],
    })
    cleaned, dropped = drop_leaky_features(df, "target", corr_threshold=0.9)
    assert "customer_id" not in cleaned.columns
    assert any(item["reason"] == "high_correlation_with_target" for item in dropped)
