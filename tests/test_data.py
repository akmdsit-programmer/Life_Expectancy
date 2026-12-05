import pandas as pd
import pytest

from src.config import TARGET_COL, DROP_COLS


def test_load_returns_dataframe(real_df):
    assert isinstance(real_df, pd.DataFrame)


def test_load_not_empty(real_df):
    assert len(real_df) > 2000


def test_load_has_target(real_df):
    assert TARGET_COL in real_df.columns


def test_load_has_all_columns(real_df):
    expected = {
        "Country", "Year", "Status", "Life expectancy",
        "Adult Mortality", "infant deaths", "Alcohol",
        "percentage expenditure", "Hepatitis B", "Measles",
        "BMI", "under-five deaths", "Polio", "Total expenditure",
        "Diphtheria", "HIV/AIDS", "GDP", "Population",
        "thinness 1-19 years", "thinness 5-9 years",
        "Income composition of resources", "Schooling",
    }
    assert expected.issubset(set(real_df.columns))


def test_no_whitespace_in_columns(real_df):
    for col in real_df.columns:
        assert col == col.strip(), f"Column '{col}' has whitespace"


def test_dropna_removes_nan_target(real_df):
    cleaned = real_df.dropna(subset=[TARGET_COL])
    assert cleaned[TARGET_COL].isna().sum() == 0
    assert len(cleaned) > 0


@pytest.mark.parametrize("col", [
    "GDP", "Population", "Measles", "infant deaths",
    "Hepatitis B", "Polio", "Diphtheria",   # проценты 0-100
    "thinness 1-19 years", "thinness 5-9 years",  # проценты
])
def test_numeric_non_negative(real_df, col):
    values = real_df[col].dropna()
    assert len(values) > 0
    assert (values >= 0).all()


def test_drop_cols_exist(real_df):
    for col in DROP_COLS:
        assert col in real_df.columns, f"{col} not in dataset"
