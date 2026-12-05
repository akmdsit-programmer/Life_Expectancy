import joblib
import numpy as np
from sklearn.pipeline import Pipeline


def test_save_and_load_pipeline(trained_pipeline, sample_X_y, tmp_path):
    X, _ = sample_X_y
    path = tmp_path / 'test_model.pkl'

    joblib.dump(trained_pipeline, path)
    loaded = joblib.load(path)

    preds_orig = trained_pipeline.predict(X)
    preds_loaded = loaded.predict(X)

    np.testing.assert_array_almost_equal(preds_orig, preds_loaded)



def test_loaded_model_is_pipeline(trained_pipeline, tmp_path):
    path = tmp_path / 'test_model.pkl'
    joblib.dump(trained_pipeline, path)
    loaded = joblib.load(path)
    assert isinstance(loaded, Pipeline)
