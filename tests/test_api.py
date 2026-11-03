import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Serve the committed sample analysis results from a temp working directory
    shutil.copytree(REPO / "data" / "analysis", tmp_path / "data" / "analysis")
    monkeypatch.chdir(tmp_path)
    from app.main import app
    return TestClient(app)


def test_health(client):
    assert client.get("/api/health").json()["status"] == "healthy"


def test_latest_analysis(client):
    body = client.get("/api/analysis/latest").json()
    assert body["status"] == "success"
    assert "sentiment_analysis" in body["data"]


def test_sentiment_distribution(client):
    body = client.get("/api/sentiment/distribution").json()
    assert set(body["distribution"]) <= {"positive", "neutral", "negative"}


def test_topics_and_keywords(client):
    assert client.get("/api/topics").status_code == 200
    assert client.get("/api/keywords").status_code == 200
