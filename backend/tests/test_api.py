"""API-level smoke tests using FastAPI's TestClient in demo mode (no API key)."""

import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    # Rebuild settings/app with DEMO_MODE on.
    from app.config import get_settings

    get_settings.cache_clear()
    import importlib

    import app.main as main

    importlib.reload(main)
    return TestClient(main.app)


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["demo_mode"] is True


def test_triage_endpoint_shape(client):
    resp = client.post("/triage", json={"message": "I need a refill on my lisinopril"})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"result", "model", "guardrail_triggered", "demo_mode"}
    assert body["demo_mode"] is True


def test_triage_endpoint_safety_net_in_demo(client):
    resp = client.post("/triage", json={"message": "I'm having chest pain"})
    body = resp.json()
    assert body["result"]["urgency"] == "emergency"
    assert body["guardrail_triggered"] is True


def test_rejects_empty_message(client):
    resp = client.post("/triage", json={"message": ""})
    assert resp.status_code == 422


def test_resolve_endpoint_runs_agent(client):
    resp = client.post(
        "/resolve",
        json={"message": "Hi, this is Maria Garcia, I need a refill on my lisinopril."},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["resolution"]["category"] == "prescription_refill"
    assert isinstance(body["trace"], list) and body["trace"]
    assert body["steps"] >= 2


def test_resolve_endpoint_escalates_emergency(client):
    resp = client.post("/resolve", json={"message": "I'm having chest pain right now"})
    body = resp.json()
    assert body["guardrail_triggered"] is True
    assert body["resolution"]["urgency"] == "emergency"
