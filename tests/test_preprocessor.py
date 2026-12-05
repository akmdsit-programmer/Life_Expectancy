import numpy as np

from src.features.engineering import create_feature_engineering
from src.features.preprocessor import build_preprocessor
from src.config import TARGET_COL


def test_preprocessor_builds(sample_df):
    X = create_feature_engineering(sample_df).drop(columns=[TARGET_COL])
    preprocessor = build_preprocessor(X)
    assert preprocessor is not None


def test_fit_transform_preserves_rows(sample_df):
    X = create_feature_engineering(sample_df).drop(columns=[TARGET_COL])
    preprocessor = build_preprocessor(X)
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == len(X)


def test_not_too_many_columns(sample_df):
    X = create_feature_engineering(sample_df).drop(columns=[TARGET_COL])
    preprocessor = build_preprocessor(X)
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[1] < 50, f"Too many: {transformed.shape[1]}"


def test_handles_nan(sample_df):
    X = create_feature_engineering(sample_df).drop(columns=[TARGET_COL])
    X.iloc[0, X.columns.get_loc('Alcohol')] = np.nan
    preprocessor = build_preprocessor(X)
    transformed = preprocessor.fit_transform(X)
    assert not np.isnan(transformed).any()


def test_one_hot_encodes_status(sample_df):
    X = create_feature_engineering(sample_df).drop(columns=[TARGET_COL])
    preprocessor = build_preprocessor(X)
    preprocessor.fit_transform(X)
    feature_names = preprocessor.get_feature_names_out()
    status_cols = [n for n in feature_names if "Status" in n]
    assert len(status_cols) == 2