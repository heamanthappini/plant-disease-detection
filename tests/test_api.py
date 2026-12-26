"""Integration tests for FloraGuard AI FastAPI backend."""

from __future__ import annotations

import io
import os
import tempfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

# Use isolated temporary SQLite DB for tests
_tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_tmp_db.close()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp_db.name}"
os.environ["RATE_LIMIT_PER_MINUTE"] = "1000"

from backend.app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _png_bytes(color=(40, 150, 50), size=(128, 128)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_ready(client: TestClient):
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    r = client.get("/api/ready")
    assert r.status_code == 200
    assert r.json()["database"] == "connected"


def test_auth_flow_and_rbac(client: TestClient):
    reg = client.post(
        "/api/auth/register",
        json={
            "email": "test_farmer@example.com",
            "full_name": "Test Farmer",
            "password": "StrongPassword123!",
            "role": "farmer",
        },
    )
    assert reg.status_code == 201
    data = reg.json()
    token = data["access_token"]
    assert data["user"]["role"] == "farmer"

    # Duplicate email rejected
    dup = client.post(
        "/api/auth/register",
        json={
            "email": "test_farmer@example.com",
            "full_name": "Dup",
            "password": "StrongPassword123!",
        },
    )
    assert dup.status_code == 409

    # Profile requires valid JWT
    assert client.get("/api/auth/profile").status_code == 401
    prof = client.get("/api/auth/profile", headers={"Authorization": f"Bearer {token}"})
    assert prof.status_code == 200
    assert prof.json()["email"] == "test_farmer@example.com"

    # Farmer forbidden from admin routes & starting training
    assert client.get("/api/admin/users", headers={"Authorization": f"Bearer {token}"}).status_code == 403
    assert (
        client.post(
            "/api/training/start",
            json={},
            headers={"Authorization": f"Bearer {token}"},
        ).status_code
        == 403
    )

    # Wrong password rejected
    bad = client.post("/api/auth/login", json={"email": "test_farmer@example.com", "password": "wrong"})
    assert bad.status_code == 401


def test_disease_encyclopedia_38_classes_and_translations(client: TestClient):
    res = client.get("/api/diseases")
    assert res.status_code == 200
    body = res.json()
    assert body["total"] == 38

    crops = client.get("/api/crops")
    assert crops.status_code == 200
    assert len(crops.json()) == 14

    search_te = client.get("/api/diseases", params={"search": "early blight", "language": "te"})
    assert search_te.status_code == 200
    items = search_te.json()["items"]
    assert len(items) >= 2
    assert items[0]["disease_localized"] != items[0]["disease"]


def test_multilingual_assistant_grounded(client: TestClient):
    r1 = client.post("/api/assistant", json={"query": "What is tomato early blight?", "language": "en"})
    assert r1.status_code == 200
    assert "Alternaria solani" in r1.json()["answer"]

    r2 = client.post("/api/assistant", json={"query": "Why is my prediction confidence low?", "language": "hi"})
    assert r2.status_code == 200
    assert r2.json()["source_type"] == "faq"


def test_upload_validation_and_honest_model_status(client: TestClient):
    # Unsupported file extension rejected
    bad_ext = client.post(
        "/api/predict",
        files={"file": ("script.txt", b"hello", "text/plain")},
    )
    assert bad_ext.status_code == 415

    # Corrupt PNG bytes rejected
    corrupt = client.post(
        "/api/predict",
        files={"file": ("bad.png", b"not-a-valid-png", "image/png")},
    )
    assert corrupt.status_code == 400

    # Valid PNG returns either honest model_not_trained OR real prediction
    ok = client.post(
        "/api/predict",
        files={"file": ("leaf.png", _png_bytes(), "image/png")},
    )
    assert ok.status_code == 200
    assert ok.json()["status"] in ("model_not_trained", "ok", "uncertain")


def test_datasets_and_federated_idle_state(client: TestClient):
    ds = client.get("/api/datasets")
    assert ds.status_code == 200
    assert len(ds.json()["datasets"]) >= 2

    fl = client.get("/api/federated/status")
    assert fl.status_code == 200
    assert fl.json()["mode"] == "local_simulation"
    assert "privacy_disclaimer" in fl.json()

    clients = client.get("/api/federated/clients")
    assert clients.status_code == 200
    assert len(clients.json()["clients"]) == 4
