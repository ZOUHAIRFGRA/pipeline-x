import pandas as pd

from src.cleaning.sanitizer import Sanitizer


def test_sanitizer_transform_keeps_dataframe_shape():
    df = pd.DataFrame({"a": [1, "2,3", None], "b": ["x", None, "y"]})
    sanitized = Sanitizer().fit(df).transform(df)
    assert sanitized.shape == df.shape
