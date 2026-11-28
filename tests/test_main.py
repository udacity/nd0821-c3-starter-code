"""API tests for main.py (requires the trained artifacts in model/)."""

import pytest
from fastapi.testclient import TestClient

from main import EXAMPLE, app

HIGH_INCOME = {
    "age": 42,
    "workclass": "Private",
    "fnlgt": 159449,
    "education": "Bachelors",
    "education-num": 13,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 5178,
    "capital-loss": 0,
    "hours-per-week": 40,
    "native-country": "United-States",
}


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_get_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json() == {"message": "Welcome to the Census Income Prediction API"}


def test_post_predict_low_income(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    assert r.json() == {"prediction": "<=50K"}


def test_post_predict_high_income(client):
    r = client.post("/predict", json=HIGH_INCOME)
    assert r.status_code == 200
    assert r.json() == {"prediction": ">50K"}


def test_post_predict_missing_field(client):
    body = {k: v for k, v in EXAMPLE.items() if k != "education-num"}
    r = client.post("/predict", json=body)
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "education-num"]
