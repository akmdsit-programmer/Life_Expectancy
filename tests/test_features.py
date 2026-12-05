import pandas as pd
import pytest

from src.config import DROP_AFTER_FE
from src.features.engineering import create_feature_engineering


@pytest.mark.parametrize("feature", [
    "log_measles", "log_gdp", "log_population", "log_expenditure",
    "log_infant_deaths", "log_under5_deaths", "log_hiv",
    "gdp_per_capita", "log_gdp_per_capita",
    "immunization", "thinness_avg", "child_mortality_ratio",
    "has_measles_outbreak", "has_hiv_epidemic",
    "year_since_2000", "health_expenditure_per_gdp",
])

def test_feature_created(sample_df, feature):
    results = create_feature_engineering(sample_df)
    assert feature in results.columns, f"Missing: {feature}"


@pytest.mark.parametrize("col", DROP_AFTER_FE)
def test_source_dropped(sample_df, col):
    results = create_feature_engineering(sample_df)
    assert col not in results.columns, f"Not dropped: {col}"


@pytest.mark.parametrize("col", [
    "log_measles", "log_gdp", "log_population", "log_expenditure", "log_hiv",
])
def test_log_features_non_negative(sample_df, col):
    results = create_feature_engineering(sample_df)
    assert (results[col] >= 0 ).all()


def test_immunization_is_average(sample_df):
    results = create_feature_engineering(sample_df)
    expected = (70 + 72 + 71) / 3
    assert abs(results.iloc[0]["immunization"] - expected) < 0.01


def test_thinness_avg_is_average(sample_df):
    results = create_feature_engineering(sample_df)
    expected = (8.0 + 8.0) / 2
    assert abs(results.iloc[0]["thinness_avg"] - expected) < 0.01


def test_since_year_2000(sample_df):
    results = create_feature_engineering(sample_df)
    assert results.iloc[0]["year_since_2000"] == 0
    assert results.iloc[1]["year_since_2000"] == 5


def test_gdp_per_capita(sample_df):
    results = create_feature_engineering(sample_df)
    expected = 500.0 / 1e6
    assert abs(results.iloc[0]["gdp_per_capita"] - expected) < 1e-9


def test_measles_outbreak_flag(sample_df):
    results = create_feature_engineering(sample_df)
    assert results.iloc[0]["has_measles_outbreak"] == 1
    assert results.iloc[1]["has_measles_outbreak"] == 0


def test_hiv_epidemic_flag(sample_df):
    results = create_feature_engineering(sample_df)
    assert results.iloc[0]["has_hiv_epidemic"] == 1
    assert results.iloc[1]["has_hiv_epidemic"] == 0


def test_rows_preserved(sample_df):
    results = create_feature_engineering(sample_df)
    assert len(results) == len(sample_df)


def test_does_not_modify_input(sample_df):
    original = sample_df.copy()
    create_feature_engineering(sample_df)
    pd.testing.assert_frame_equal(sample_df, original)