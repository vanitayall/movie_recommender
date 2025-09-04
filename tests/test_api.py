import os
import pytest
from fastapi.testclient import TestClient

from app.api import app


@pytest.fixture(autouse=True)
def ensure_db_seeded():
    # If DB doesn't exist, skip tests that require it (ingest script uses network)
    if not os.path.exists("movielens.duckdb"):
        pytest.skip("DuckDB not seeded; run make seed to test API")


def test_recommend_endpoint():
    client = TestClient(app)
    resp = client.get("/recommend/1?k=5")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data


def test_search_endpoint():
    client = TestClient(app)
    resp = client.get("/search", params={"q": "Toy Story", "k": 5})
    # If model downloads fail offline, API still should 200 with empty items
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data
