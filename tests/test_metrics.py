import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import evaluate_model


def test_returns_all_metrics(trained_pipeline,sample_X_y):
    X,y = sample_X_y
    predict = trained_pipeline.predict(X)
    metrics = evaluate_model(trained_pipeline, X,y, X,y, predict)

    for key in [
        'oof_mae', 'oof_rmse', 'oof_r2',
        'train_mae', 'train_rmse', 'train_r2',
        'test_mae', 'test_rmse', 'test_r2',
    ]:
        assert key in metrics
        assert isinstance(metrics[key], (int,float,np.floating))


def test_rmse_non_negative(trained_pipeline, sample_X_y):
    X,y = sample_X_y
    predict = trained_pipeline.predict(X)
    metrics = evaluate_model(trained_pipeline, X,y, X,y, predict)
    assert metrics['test_rmse'] >= 0
    assert metrics['train_rmse'] >= 0


def test_mae_less_than_rmse(trained_pipeline, sample_X_y):
    X,y = sample_X_y
    predict = trained_pipeline.predict(X)
    metrics = evaluate_model(trained_pipeline, X,y, X,y, predict)
    assert metrics['test_mae'] <= metrics['test_rmse']


def test_perfect_prediction_r2_is_one():
    X = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
    y = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])

    class PerfectModel:
        def predict(self, X):
            return y.values

    metrics = evaluate_model(PerfectModel(), X,y, X,y, y.values)
    assert abs(metrics['test_r2']- 1.0) < 1e-9
