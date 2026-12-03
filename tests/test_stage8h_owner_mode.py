"""
NEXORA v1.0.0 — Stage 8H: Secure Owner Mode Verification Tests (Session-Migrated)
Validates server-managed HttpOnly Owner Session authentication, CSRF protection,
role elevation, public demo restriction preservation, fail-safe closed behavior,
rate limiting, anti-spoofing, and zero browser raw-key storage.
"""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
from starlette.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_OWNER_KEY = "nexora_stage8h_test_secret_key_987654321"
TEST_SESSION_SECRET = "nexora_stage8h_test_session_secret_123456"

os.environ["CUDA_ENGINE_DEMO_MODE"] = "1"
os.environ["CUDA_ENGINE_ENV"] = "production"
os.environ["CUDA_ENGINE_OWNER_KEY"] = TEST_OWNER_KEY
os.environ["CUDA_ENGINE_SESSION_SECRET"] = TEST_SESSION_SECRET

from backend.app import create_app
from backend.auth import AUTH_RATE_LIMITER, OWNER_SESSION_MANAGER
from backend.config import reload_settings
from backend.serving import ModelServer


@pytest.fixture(autouse=True)
def clean_auth_state():
    """Ensure isolated rate-limiter and session state around every test."""
    os.environ["CUDA_ENGINE_DEMO_MODE"] = "1"
    os.environ["CUDA_ENGINE_ENV"] = "production"
    os.environ["CUDA_ENGINE_OWNER_KEY"] = TEST_OWNER_KEY
    os.environ["CUDA_ENGINE_SESSION_SECRET"] = TEST_SESSION_SECRET
    reload_settings()
    AUTH_RATE_LIMITER.reset()
    OWNER_SESSION_MANAGER.reset()
    yield
    AUTH_RATE_LIMITER.reset()
    OWNER_SESSION_MANAGER.reset()


@pytest.fixture
def app_client():
    return TestClient(create_app())


def _create_owner_client():
    """Create an authenticated owner TestClient with valid HttpOnly session cookie and CSRF token."""
    client = TestClient(create_app())
    login_resp = client.post("/api/auth/session", json={"owner_key": TEST_OWNER_KEY})
    assert login_resp.status_code == 200
    csrf_token = login_resp.json()["csrf_token"]
    return client, {"X-CSRF-Token": csrf_token}


def test_01_health_public_visitor_reports_public_demo(app_client):
    """Anonymous visitors receive public-demo mode on health endpoint."""
    resp = app_client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["mode"] == "public-demo"


def test_02_health_invalid_credentials_remain_public_demo(app_client):
    """Requests with raw headers or failed login remain in public-demo mode."""
    resp = app_client.get("/api/health", headers={"X-Owner-Key": "wrong-key"})
    assert resp.status_code == 200
    assert resp.json()["mode"] == "public-demo"

    resp_login = app_client.post("/api/auth/session", json={"owner_key": "wrong-key"})
    assert resp_login.status_code == 401
    assert app_client.get("/api/health").json()["mode"] == "public-demo"


def test_03_valid_owner_session_reports_owner_mode():
    """Authenticated HttpOnly session reports owner mode on health and session endpoints."""
    owner_client, _ = _create_owner_client()
    resp = owner_client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["mode"] == "owner"

    sess_resp = owner_client.get("/api/auth/session")
    assert sess_resp.status_code == 200
    assert sess_resp.json()["authenticated"] is True
    assert sess_resp.json()["mode"] == "owner"


def test_04_training_job_submission_public_blocked_owner_allowed(app_client):
    """Anonymous/invalid requests receive HTTP 403; valid owner session + CSRF can submit training jobs."""
    job_payload = {
        "model_name": "resnet18",
        "backend": "CPU_NATIVE",
        "dataset": "cifar10",
        "epochs": 1,
        "batch_size": 32,
        "learning_rate": 0.001,
        "max_train_samples": 10,
        "max_val_samples": 10,
    }

    resp_anon = app_client.post("/api/training/jobs", json=job_payload)
    assert resp_anon.status_code == 403
    assert "public demo mode" in resp_anon.json()["detail"].lower()

    resp_raw = app_client.post(
        "/api/training/jobs",
        json=job_payload,
        headers={"X-Owner-Key": TEST_OWNER_KEY},
    )
    assert resp_raw.status_code == 403

    owner_client, csrf_headers = _create_owner_client()
    mock_job = {
        "job_id": "job_20261203_000001_mocked",
        "model_name": "resnet18",
        "backend": "CPU_NATIVE",
        "dataset": "cifar10",
        "status": "QUEUED",
        "epochs": 1,
        "batch_size": 32,
        "learning_rate": 0.001,
        "config": job_payload,
        "progress": {},
        "created_at": "2026-12-03T00:00:00Z",
    }
    with patch("backend.routes.training.TrainingOrchestrator.get_instance") as mock_orch:
        mock_orch.return_value.submit_job.return_value = mock_job
        resp_owner = owner_client.post(
            "/api/training/jobs",
            json=job_payload,
            headers=csrf_headers,
        )
    assert resp_owner.status_code == 201
    job_data = resp_owner.json()
    assert "job_id" in job_data
    assert job_data["status"] in ("QUEUED", "RUNNING", "COMPLETED")


def test_05_training_jobs_list_public_empty_owner_revealed(app_client):
    """Public callers receive empty job list; authorized owner session receives actual jobs."""
    resp_anon = app_client.get("/api/training/jobs")
    assert resp_anon.status_code == 200
    assert resp_anon.json()["total_jobs"] == 0
    assert resp_anon.json()["jobs"] == []

    owner_client, _ = _create_owner_client()
    mock_job = {
        "job_id": "job_20261203_000002_mocked",
        "model_name": "resnet18",
        "backend": "CPU_NATIVE",
        "dataset": "cifar10",
        "status": "COMPLETED",
        "epochs": 1,
        "batch_size": 32,
        "learning_rate": 0.001,
        "config": {},
        "progress": {},
        "created_at": "2026-12-03T00:00:00Z",
    }
    with patch("backend.routes.training.TrainingOrchestrator.get_instance") as mock_orch:
        mock_orch.return_value.list_jobs.return_value = [mock_job]
        resp_owner = owner_client.get("/api/training/jobs")
    assert resp_owner.status_code == 200
    data = resp_owner.json()
    assert data["total_jobs"] >= 1
    assert len(data["jobs"]) >= 1


def test_06_training_job_cancellation_public_blocked_owner_allowed(app_client):
    """Job cancellation is blocked (403) for public, but authorized for owner session + CSRF."""
    resp_anon = app_client.post("/api/training/jobs/fake-job-id/cancel")
    assert resp_anon.status_code == 403
    assert "disabled in public demo mode" in resp_anon.json()["detail"].lower()

    owner_client, csrf_headers = _create_owner_client()
    resp_owner = owner_client.post(
        "/api/training/jobs/fake-job-id/cancel",
        headers=csrf_headers,
    )
    assert resp_owner.status_code == 404


def test_07_laboratory_experiment_public_blocked_owner_allowed(app_client):
    """Comparative laboratory experiment creation is blocked for public, permitted for owner."""
    lab_payload = {
        "configurations": ["Config A"],
        "epochs": 1,
        "batch_size": 16,
    }

    resp_anon = app_client.post("/api/laboratory/experiments", json=lab_payload)
    assert resp_anon.status_code == 403
    assert "disabled in public demo mode" in resp_anon.json()["detail"].lower()

    owner_client, csrf_headers = _create_owner_client()
    resp_owner = owner_client.post(
        "/api/laboratory/experiments",
        json=lab_payload,
        headers=csrf_headers,
    )
    assert resp_owner.status_code == 201
    assert resp_owner.json()["status"] == "created"


def test_08_laboratory_adaptive_select_public_blocked_owner_allowed(app_client):
    """Adaptive execution path mutation is blocked for public, permitted for owner."""
    select_payload = {
        "workload": "training",
        "precision": "FP16",
        "batch_size": 16,
        "sequence_length": 128,
    }

    resp_anon = app_client.post("/api/laboratory/adaptive-select", json=select_payload)
    assert resp_anon.status_code == 403

    owner_client, csrf_headers = _create_owner_client()
    resp_owner = owner_client.post(
        "/api/laboratory/adaptive-select",
        json=select_payload,
        headers=csrf_headers,
    )
    assert resp_owner.status_code == 200
    assert resp_owner.json()["status"] == "success"


def test_09_model_unload_public_blocked_owner_allowed(app_client):
    """Model unload is blocked for public, permitted for owner session + CSRF."""
    resp_anon = app_client.post("/api/models/unload")
    assert resp_anon.status_code == 403

    owner_client, csrf_headers = _create_owner_client()
    with patch.object(ModelServer, "unload_model", return_value={"status": "unloaded", "unloaded_models": []}):
        resp_owner = owner_client.post(
            "/api/models/unload",
            headers=csrf_headers,
        )
    assert resp_owner.status_code == 200
    assert resp_owner.json()["status"] == "unloaded"


def test_10_model_generate_token_clamp_public_vs_owner(app_client):
    """Public callers are clamped to max 48 tokens; Owner session bypasses the clamp."""
    with patch.object(
        ModelServer,
        "generate",
        side_effect=lambda **kwargs: {"status": "success", "generated_tokens": kwargs.get("max_new_tokens", 0)},
    ):
        resp_anon = app_client.post(
            "/api/models/generate",
            json={"prompt": "CUDA kernel optimization", "max_new_tokens": 60},
        )
        assert resp_anon.status_code == 200
        assert resp_anon.json()["generated_tokens"] <= 48

        owner_client, csrf_headers = _create_owner_client()
        resp_owner = owner_client.post(
            "/api/models/generate",
            json={"prompt": "CUDA kernel optimization", "max_new_tokens": 60},
            headers=csrf_headers,
        )
        assert resp_owner.status_code == 200
        assert resp_owner.json()["generated_tokens"] > 48


def test_11_request_size_limit_public_vs_owner(app_client):
    """Public visitors are limited to 32 KB; Owner session can send larger payloads (up to 50 MB)."""
    large_prompt = "X" * 40960

    resp_anon = app_client.post(
        "/api/models/generate",
        json={"prompt": large_prompt, "max_new_tokens": 10},
    )
    assert resp_anon.status_code == 413
    assert "payload exceeds" in resp_anon.json()["detail"].lower()

    owner_client, csrf_headers = _create_owner_client()
    with patch.object(ModelServer, "generate", return_value={"status": "success", "generated_tokens": 10}):
        resp_owner = owner_client.post(
            "/api/models/generate",
            json={"prompt": large_prompt, "max_new_tokens": 10},
            headers=csrf_headers,
        )
    assert resp_owner.status_code == 200


def test_12_path_traversal_containment_preserved_for_owner():
    """Owner mode cannot load files outside PROJECT_ROOT (filesystem boundary enforced)."""
    owner_client, csrf_headers = _create_owner_client()
    resp = owner_client.post(
        "/api/models/load",
        json={"model_name": "custom", "checkpoint": "../../etc/passwd"},
        headers=csrf_headers,
    )
    assert resp.status_code == 400
    assert "traversal" in resp.json()["detail"].lower()


def test_13_fail_safe_closed_when_owner_key_not_configured():
    """When CUDA_ENGINE_OWNER_KEY is empty/unset, login and session authorization fail safe."""
    from fastapi import HTTPException
    from backend.auth import authenticate_owner_login, is_owner_authorized

    mock_request = MagicMock()
    mock_request.client.host = "127.0.0.1"
    mock_request.headers = {}
    mock_request.cookies = {}
    mock_request.scope = {}

    mock_settings = MagicMock()
    mock_settings.owner_key = ""
    mock_settings.session_secret = TEST_SESSION_SECRET
    mock_settings.session_cookie_name = "nexora_owner_session"

    assert is_owner_authorized(mock_request, settings=mock_settings) is False
    with pytest.raises(HTTPException) as exc_info:
        authenticate_owner_login(mock_request, "some-attempted-key", settings=mock_settings)
    assert exc_info.value.status_code == 503


def test_14_auth_rate_limiting_enforcement(app_client):
    """After 10 failed login attempts from a client IP, subsequent attempts return HTTP 429."""
    for i in range(10):
        resp = app_client.post(
            "/api/auth/session",
            json={"owner_key": f"wrong-key-{i}"},
        )
        assert resp.status_code == 401

    resp_locked = app_client.post(
        "/api/auth/session",
        json={"owner_key": "wrong-key-11"},
    )
    assert resp_locked.status_code == 429
    assert "retry-after" in resp_locked.headers
    assert "too many failed" in resp_locked.json()["detail"].lower()


def test_15_auth_rate_limiting_expiry_and_window(app_client):
    """Failed authentication records expire outside the 300-second sliding window."""
    from collections import deque
    import time

    old_time = time.time() - 301.0
    for _ in range(10):
        AUTH_RATE_LIMITER._failures.setdefault("testclient", deque()).append(old_time)

    resp = app_client.post(
        "/api/auth/session",
        json={"owner_key": TEST_OWNER_KEY},
    )
    assert resp.status_code == 200
    assert resp.json()["mode"] == "owner"


def test_16_auth_rate_limiting_cleared_on_owner_success(app_client):
    """Successful owner login clears previous failed attempt counters."""
    for i in range(5):
        resp = app_client.post(
            "/api/auth/session",
            json={"owner_key": f"wrong-key-{i}"},
        )
        assert resp.status_code == 401

    assert len(AUTH_RATE_LIMITER._failures.get("testclient", [])) == 5

    resp_success = app_client.post(
        "/api/auth/session",
        json={"owner_key": TEST_OWNER_KEY},
    )
    assert resp_success.status_code == 200
    assert resp_success.json()["mode"] == "owner"
    assert "testclient" not in AUTH_RATE_LIMITER._failures


def test_17_anti_spoofing_direct_external_ip():
    """Direct external TCP connections ignore spoofed X-Forwarded-For headers."""
    from backend.auth import get_trusted_client_ip

    mock_req = MagicMock()
    mock_req.client.host = "198.51.100.25"
    mock_req.headers = {"x-forwarded-for": "10.0.0.1, 8.8.8.8"}

    resolved_ip = get_trusted_client_ip(mock_req)
    assert resolved_ip == "198.51.100.25"


def test_18_anti_spoofing_proxy_takes_rightmost_ip():
    """Connections through local tunnel proxy take the rightmost valid entry, preventing prefix injection."""
    from backend.auth import get_trusted_client_ip

    mock_req = MagicMock()
    mock_req.client.host = "127.0.0.1"
    mock_req.headers = {"x-forwarded-for": "1.2.3.4, 5.6.7.8, 203.0.113.50"}

    resolved_ip = get_trusted_client_ip(mock_req)
    assert resolved_ip == "203.0.113.50"


def test_19_frontend_storage_code_audit():
    """Verify frontend code does not store owner keys in browser storage and uses cookies + CSRF."""
    api_ts = (PROJECT_ROOT / "frontend/src/services/api.ts").read_text(encoding="utf-8")
    training_api_ts = (PROJECT_ROOT / "frontend/src/services/trainingApi.ts").read_text(encoding="utf-8")

    for src in (api_ts, training_api_ts):
        assert "X-Owner-Key" not in src
        assert "localStorage.setItem('nexora_owner_key'" not in src
        assert "sessionStorage.setItem('nexora_owner_key'" not in src
        assert "sessionStorage.getItem('nexora_owner_key'" not in src
        assert "credentials: 'include'" in src
        assert "X-CSRF-Token" in src

    assert "localStorage.removeItem('nexora_owner_key')" in api_ts
    assert "sessionStorage.removeItem('nexora_owner_key')" in api_ts
