import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.config import resolve


@pytest.fixture(scope="module")
def client(trained_model):
    from api.main import app

    # the context manager form runs the lifespan, otherwise app.state is empty
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def sample_row(params):
    test = pd.read_csv(resolve(params["data"]["processed_dir"]) / "test.csv")
    return test.drop(columns=["target"]).iloc[0].to_dict()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model"] is not None


def test_metadata_lists_features(client):
    body = client.get("/metadata").json()
    assert len(body["features"]) == 30
    assert "trained_at" in body


def test_predict_with_named_records(client, sample_row):
    resp = client.post("/predict", json={"records": [sample_row]})
    assert resp.status_code == 200

    body = resp.json()
    assert len(body["predictions"]) == 1
    assert body["predictions"][0]["label"] in (0, 1)
    assert body["latency_ms"] > 0


def test_predict_with_flat_feature_list(client, sample_row):
    columns = client.get("/metadata").json()["features"]
    values = [sample_row[c] for c in columns]

    resp = client.post("/predict", json={"features": values})
    assert resp.status_code == 200

    # both payload shapes must give the same answer
    named = client.post("/predict", json={"records": [sample_row]}).json()
    assert resp.json()["predictions"] == named["predictions"]


def test_predict_rejects_wrong_feature_count(client):
    resp = client.post("/predict", json={"features": [1.0, 2.0]})
    assert resp.status_code == 422


def test_predict_rejects_both_payload_shapes(client, sample_row):
    resp = client.post("/predict", json={"features": [1.0], "records": [sample_row]})
    assert resp.status_code == 422


def test_predictions_are_logged(client, sample_row):
    before = client.get("/monitoring/recent").json()["count"]
    client.post("/predict", json={"records": [sample_row]})
    after = client.get("/monitoring/recent").json()

    assert after["count"] == before + 1
    assert after["rows"][0]["label"] in (0, 1)
    assert after["rows"][0]["latency_ms"] is not None
