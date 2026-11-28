"""API smoke tests (FastAPI TestClient). Skipped until `make train` has produced models/engine1.joblib."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from hnintel.ml_logic.data import ROOT

pytestmark = pytest.mark.skipif(not (ROOT / "models" / "engine1.joblib").exists(), reason="no trained model yet")


@pytest.fixture(scope="module")
def client():
    from hnintel.api.fast import app
    return TestClient(app)


def test_health(client):
    assert client.get("/health").json() == {"ok": True}


def test_predict_returns_a_probability(client):
    r = client.post("/predict", json={"title": "Show HN: I built a tiny database in Rust", "url": "https://github.com/x/y"})
    assert r.status_code == 200
    p = r.json()
    assert 0 <= p["probability"] <= 1 and p["base_rate"] > 0


def test_predict_rejects_a_too_short_title(client):
    assert client.post("/predict", json={"title": "x"}).status_code == 422


def test_no_after_the_fact_feature():
    from hnintel.ml_logic.features import HISTORY, META, assert_no_leak
    assert_no_leak(META + HISTORY)
    with pytest.raises(AssertionError):
        assert_no_leak(["points"])
