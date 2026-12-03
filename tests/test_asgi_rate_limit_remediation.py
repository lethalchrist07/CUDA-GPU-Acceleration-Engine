"""
NEXORA — Regression Tests for ASGI Middleware Size Limits & Session Isolation
Verifies that RequestSizeLimitMiddleware enforces 32 KB / 50 MB exclusively via
server-verified HttpOnly sessions, never inspecting raw X-Owner-Key headers.
"""
import os
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

from backend.app import create_app
from backend.auth import AUTH_RATE_LIMITER, OWNER_SESSION_MANAGER
from backend.config import reload_settings
from backend.serving import ModelServer


TEST_OWNER_KEY = "nexora_asgi_remediation_test_key_987654321"
TEST_SESSION_SECRET = "nexora_asgi_session_secret_1234567890abcdef"
OVERSIZED_PAYLOAD = {"prompt": "X" * 35000}


@pytest.fixture
def demo_owner_client():
    """Isolated FastAPI TestClient in demo mode with configured owner key and session secret."""
    old_demo = os.environ.get("CUDA_ENGINE_DEMO_MODE")
    old_key = os.environ.get("CUDA_ENGINE_OWNER_KEY")
    old_secret = os.environ.get("CUDA_ENGINE_SESSION_SECRET")

    os.environ["CUDA_ENGINE_DEMO_MODE"] = "1"
    os.environ["CUDA_ENGINE_OWNER_KEY"] = TEST_OWNER_KEY
    os.environ["CUDA_ENGINE_SESSION_SECRET"] = TEST_SESSION_SECRET
    reload_settings()
    AUTH_RATE_LIMITER.reset()
    OWNER_SESSION_MANAGER.reset()

    app = create_app()
    client = TestClient(app)
    yield client

    AUTH_RATE_LIMITER.reset()
    OWNER_SESSION_MANAGER.reset()
    if old_demo is None:
        os.environ.pop("CUDA_ENGINE_DEMO_MODE", None)
    else:
        os.environ["CUDA_ENGINE_DEMO_MODE"] = old_demo
    if old_key is None:
        os.environ.pop("CUDA_ENGINE_OWNER_KEY", None)
    else:
        os.environ["CUDA_ENGINE_OWNER_KEY"] = old_key
    if old_secret is None:
        os.environ.pop("CUDA_ENGINE_SESSION_SECRET", None)
    else:
        os.environ["CUDA_ENGINE_SESSION_SECRET"] = old_secret
    reload_settings()


def test_01_oversized_posts_with_raw_headers_cannot_probe_keys_or_bypass_32kb(demo_owner_client):
    """Raw X-Owner-Key headers on >32KB POSTs uniformly return 413 without touching AUTH_RATE_LIMITER."""
    r_valid = demo_owner_client.post("/api/models/unload", json=OVERSIZED_PAYLOAD, headers={"X-Owner-Key": TEST_OWNER_KEY})
    r_invalid = demo_owner_client.post("/api/models/unload", json=OVERSIZED_PAYLOAD, headers={"X-Owner-Key": "wrong-key"})
    r_anon = demo_owner_client.post("/api/models/unload", json=OVERSIZED_PAYLOAD)

    assert r_valid.status_code == 413
    assert r_invalid.status_code == 413
    assert r_anon.status_code == 413
    assert r_valid.json() == r_invalid.json() == r_anon.json()
    assert "testclient" not in AUTH_RATE_LIMITER._failures


def test_02_authenticated_owner_session_allows_above_32kb_up_to_50mb(demo_owner_client):
    """Valid HttpOnly owner session + CSRF unlocks >32KB up to 50MB; >50MB returns 413."""
    login = demo_owner_client.post("/api/auth/session", json={"owner_key": TEST_OWNER_KEY})
    assert login.status_code == 200
    csrf = login.json()["csrf_token"]

    with patch.object(ModelServer, "unload_model", return_value={"status": "unloaded", "unloaded_models": []}):
        resp = demo_owner_client.post("/api/models/unload", json=OVERSIZED_PAYLOAD, headers={"X-CSRF-Token": csrf})
    assert resp.status_code == 200
    assert resp.json()["status"] == "unloaded"

    huge = demo_owner_client.post(
        "/api/models/unload",
        content=b"{}",
        headers={"X-CSRF-Token": csrf, "Content-Length": str(60 * 1024 * 1024)},
    )
    assert huge.status_code == 413


def test_03_login_rate_limiting_and_anti_spoofing_intact(demo_owner_client):
    """Login endpoint enforces 10 failures / 300s per trusted IP."""
    for i in range(10):
        r = demo_owner_client.post(
            "/api/auth/session",
            json={"owner_key": f"bad-{i}"},
            headers={"X-Forwarded-For": f"10.0.0.{i}, 203.0.113.99"},
        )
        assert r.status_code == 401

    r_11 = demo_owner_client.post(
        "/api/auth/session",
        json={"owner_key": "bad-11"},
        headers={"X-Forwarded-For": "192.0.2.55, 203.0.113.99"},
    )
    assert r_11.status_code == 429
