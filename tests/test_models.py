import pytest
from sklearn.model_selection import KFold

from src.config import N_SPLITS, TARGET_COL
from src.features.engineering import create_feature_engineering
from src.features.preprocessor import build_preprocessor
from src.models.factory import build_pipeline, get_cv, get_models


def test_get_models_returns_five():
    assert len(get_models()) == 5


def test_get_models_expected_names():
    expected = {
        'Ridge', 'RandomForestRegressor',
        'XGBRegressor', 'LGBMRegressor',
        'CatBoostRegressor'
    }
    assert set(get_models().keys()) == expected


def test_cv_is_kfold():
    cv = get_cv()
    assert isinstance(cv, KFold)


def test_cv_n_splits():
    assert get_cv().n_splits == N_SPLITS


def test_build_pipeline_structure(sample_df):
    X = sample_df.drop(columns=[TARGET_COL])
    preprocessor = build_preprocessor(X)
    pipeline = build_pipeline(get_models()["Ridge"], preprocessor)
    step_names = [name for name, _ in pipeline.steps]
    assert step_names == ['features', 'preprocessor', 'model']


@pytest.mark.parametrize('model_name', [
    'Ridge', 'RandomForestRegressor',
    'XGBRegressor', 'LGBMRegressor','CatBoostRegressor'
])

def test_all_models_fit_and_predict(sample_df, model_name):
    X = sample_df.drop(columns=[TARGET_COL])
    y = sample_df[TARGET_COL]
    preprocessor = build_preprocessor(create_feature_engineering(X))
    pipeline = build_pipeline(get_models()[model_name ], preprocessor)
    pipeline.fit(X, y)
    preds = pipeline.predict(X)
    assert len(preds) == len(X)