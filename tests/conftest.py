import pandas as pd
import pytest

from src.config import TARGET_COL
from src.data.loader import load_path
from src.features.engineering import create_feature_engineering
from src.features.preprocessor import build_preprocessor
from src.models.factory import build_pipeline, get_models

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Country": ["A", "B", "C", "D", "E"],
        "Year": [2000, 2005, 2010, 2015, 2000],
        "Status": ["Developing", "Developed", "Developing", "Developed", "Developing"],
        "Life expectancy": [55.0, 78.0, 65.0, 82.0, 50.0],
        "Adult Mortality": [300, 80, 200, 60, 350],
        "infant deaths": [50, 3, 20, 2, 60],
        "Alcohol": [1.5, 10.0, 3.0, 12.0, 0.5],
        "percentage expenditure": [10.0, 2000.0, 50.0, 3000.0, 5.0],
        "Hepatitis B": [70, 95, 85, 98, 60],
        "Measles": [500, 10, 100, 0, 1000],
        "BMI": [20.0, 27.0, 23.0, 26.0, 18.0],
        "under-five deaths": [70, 4, 25, 3, 80],
        "Polio": [72, 96, 86, 99, 62],
        "Total expenditure": [5.0, 9.0, 6.0, 10.0, 4.0],
        "Diphtheria": [71, 95, 84, 98, 61],
        "HIV/AIDS": [2.0, 0.1, 0.5, 0.1, 5.0],
        "GDP": [500.0, 50000.0, 3000.0, 60000.0, 200.0],
        "Population": [1e6, 5e7, 1e7, 8e7, 5e5],
        "thinness 1-19 years": [8.0, 1.0, 4.0, 1.0, 12.0],
        "thinness 5-9 years": [8.0, 1.0, 4.0, 1.0, 12.0],
        "Income composition of resources": [0.4, 0.9, 0.6, 0.92, 0.3],
        "Schooling": [8.0, 16.0, 11.0, 17.0, 6.0],
    })

@pytest.fixture
def real_df():
    return load_path()

@pytest.fixture
def sample_X_y(sample_df):
    X = sample_df.drop(columns=[TARGET_COL])
    y = sample_df[TARGET_COL]
    return X, y

@pytest.fixture
def trained_pipeline(sample_X_y):
    X,y = sample_X_y

    X_fe = create_feature_engineering(X)
    preprocessor = build_preprocessor(X_fe)

    pipeline = build_pipeline(get_models()['Ridge'], preprocessor)
    pipeline.fit(X,y)

    return pipeline

