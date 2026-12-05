import numpy as np
from sklearn.model_selection import cross_val_score, KFold

from src.config import TARGET_COL
from src.features.engineering import create_feature_engineering
from src.features.preprocessor import build_preprocessor
from src.models.factory import build_pipeline, get_models


def test_full_pipeline_fit_predict(sample_df):
    X = sample_df.drop(columns=[TARGET_COL])
    y = sample_df[TARGET_COL]

    X_fe = create_feature_engineering(X)
    preprocessor = build_preprocessor(X_fe)
    pipeline = build_pipeline(get_models()['Ridge'], preprocessor)

    pipeline.fit(X,y)
    prediction = pipeline.predict(X)

    assert len(prediction) == len(y)
    assert not np.isnan(prediction).any()



def test_cross_val_works(sample_df):
    X = sample_df.drop(columns=[TARGET_COL])
    y = sample_df[TARGET_COL]

    X_fe = create_feature_engineering(X)
    preprocessor = build_preprocessor(X_fe)
    pipeline = build_pipeline(get_models()['Ridge'], preprocessor)

    cv = KFold(n_splits=2, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring='r2')
    assert len(scores) == 2

