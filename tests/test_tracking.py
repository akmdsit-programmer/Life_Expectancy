import pytest

try:
    import mlflow
    from mlflow.tracking import MlflowClient
    MLFLOW_OK = True
except ImportError:
    MLFLOW_OK = False

pytestmark = pytest.mark.skipif(
    not MLFLOW_OK,
    reason="MLflow not installed"
)


def test_setup_mlflow(tmp_path, monkeypatch):
    db_uri = f"sqlite:///{tmp_path}/mlflow_db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", db_uri)
    from src.tracking.mlflow_utils import setup_mlflow
    setup_mlflow("test_experiment")
    assert mlflow.get_experiment_by_name("test_experiment") is not None


def test_log_param(tmp_path, monkeypatch):
    db_uri = f"sqlite:///{tmp_path}/mlflow_db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", db_uri)

    from src.tracking.mlflow_utils import setup_mlflow, log_param
    from src.models.factory import get_cv
    from mlflow.tracking import MlflowClient

    setup_mlflow("test_log_param")

    with mlflow.start_run() as run:
        log_param('Ridge', get_cv(), 20, {"model__alpha": 1.0})

    client = MlflowClient()
    run_data = client.get_run(run.info.run_id)
    assert run_data.data.params['best_model'] == 'Ridge'
    assert run_data.data.params['cv_folds'] == '5'
    assert run_data.data.params['optuna_trials'] == '20'
    assert run_data.data.params['model__alpha'] == '1.0'


def test_log_metrics(tmp_path, monkeypatch):
    db_uri = f"sqlite:///{tmp_path}/mlflow_db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", db_uri)
    from src.tracking.mlflow_utils import setup_mlflow, log_metrics

    setup_mlflow("test_log_metrics")

    metrics = {
        "oof_mae": 1.0, "oof_rmse": 1.5, "oof_r2": 0.9,
        "train_mae": 0.5, "train_rmse": 0.7, "train_r2": 0.99,
        "test_mae": 1.1, "test_rmse": 1.6, "test_r2": 0.9,
    }
    with mlflow.start_run() as run:
        log_metrics(metrics)

    logged_metrics = mlflow.get_run(run.info.run_id).data.metrics
    assert logged_metrics == metrics