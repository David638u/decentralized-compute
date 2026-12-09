"""Tests for app/server.py using FastAPI's TestClient (no live server needed)."""

from fastapi.testclient import TestClient

from app.server import app, CLASSES

client = TestClient(app)


def test_health_returns_ok():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model"] == "placeholder-linear-v1"
    assert body["device"] == "cpu"


def test_predict_returns_prediction_with_expected_shape():
    r = client.post("/predict", json={"features": [0.1, 0.5, -0.2, 0.3]})
    assert r.status_code == 200
    body = r.json()
    # Exactly 3 class probabilities, one per class, summing to ~1.
    assert len(body["probabilities"]) == 3
    assert abs(sum(body["probabilities"]) - 1.0) < 1e-5
    assert all(0.0 <= p <= 1.0 for p in body["probabilities"])
    # Prediction must be the argmax class, by name and by index.
    assert body["prediction"] == CLASSES[body["class_index"]]
    assert body["prediction"] in CLASSES
    assert body["model"] == "placeholder-linear-v1"


def test_predict_is_deterministic():
    payload = {"features": [0.1, 0.5, -0.2, 0.3]}
    first = client.post("/predict", json=payload).json()
    second = client.post("/predict", json=payload).json()
    assert first == second


def test_predict_rejects_wrong_feature_count():
    r = client.post("/predict", json={"features": [0.1, 0.5]})
    assert r.status_code == 422
