from src.data.generator import generate_dirty_data


def test_generate_dirty_data_creates_dataframe():
    df = generate_dirty_data("data/test_dirty.csv", seed=42)
    assert "customer_id" in df.columns
    assert "target" in df.columns
    assert len(df) > 0


def test_generate_classification_data():
    df = generate_dirty_data("data/test_breast_cancer.csv", seed=7, dataset="breast_cancer")
    assert set(df["target"].unique()) <= {0, 1}
    assert "future_target_signal" in df.columns
