import os

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.config import MODEL_PATH

pytestmark = pytest.mark.skipif(
    not os.path.exists(MODEL_PATH),
    reason="Model not found. Run 'python -m scripts.train' first."
)

@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c

@pytest.fixture
def valid_payload():
    return {
        "Country": "Ukraine",
        "Year": 2015,
        "Status": "Developing",
        "Adult Mortality": 150,
        "infant deaths": 10,
        "Alcohol": 8.5,
        "percentage expenditure": 200,
        "Hepatitis B": 85,
        "Measles": 50,
        "BMI": 25.0,
        "under-five deaths": 15,
        "Polio": 85,
        "Total expenditure": 7.0,
        "Diphtheria": 85,
        "HIV/AIDS": 1.0,
        "GDP": 2000,
        "Population": 40000000,
        "thinness 1-19 years": 3.0,
        "thinness 5-9 years": 3.0,
        "Income composition of resources": 0.7,
        "Schooling": 12.0,
    }

def test_health(client):
    r = client.get('/health')
    assert r.status_code == 200
    body = r.json()
    assert body['status'] == 'ok'
    assert body['model_loaded'] is True


def test_predict_valid(client, valid_payload):
    r = client.post('/predict', json=valid_payload)
    assert r.status_code == 200
    body = r.json()
    assert 'prediction' in body
    assert isinstance(body['prediction'], float)
    assert 30 < body['prediction'] < 90


def test_predict_missing_field(client, valid_payload):
    del valid_payload["GDP"]
    r = client.post('/predict', json=valid_payload)
    assert r.status_code == 422


def test_predict_wrong_type(client, valid_payload):
    valid_payload['Year'] = 'not a number'
    r = client.post('/predict', json=valid_payload)
    assert r.status_code == 422



def test_predict_consistency(client, valid_payload):
    r1 = client.post('/predict', json=valid_payload)
    r2 = client.post('/predict', json=valid_payload)
    assert r1.json()['prediction'] == r2.json()['prediction']