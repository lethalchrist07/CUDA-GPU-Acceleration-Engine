"""
NEXORA — December 3 Security Hardening (Stage 1) Regression Tests
Verifies Host-header / Origin trust validation and trusted-proxy X-Forwarded-Proto
handling without weakening session authentication, CSRF, or rate limiting.
"""
import os
from unittest.mock import MagicMock, patch

import pytest
from starlette.testclient import TestClient

from backend.app import create_app
from backend.auth import (
    AUTH_RATE_LIMITER,
    OWNER_SESSION_MANAGER,
    is_https_request,
    is_trusted_host,
    is_trusted_proxy,
)
from backend.config import reload_settings
from backend.serving import ModelServer


TEST_OWNER_KEY = "nexora_dec3_hardening_owner_key_987654321"
TEST_SESSION_SECRET = "nexora_dec3_hardening_session_secret_123456"


@pytest.fixture
def hardened_client():
    """Isolated FastAPI TestClient with demo mode, owner key, and session secret."""
    old_demo = os.environ.get("CUDA_ENGINE_DEMO_MODE")
    old_key = os.environ.get("CUDA_ENGINE_OWNER_KEY")
    old_secret = os.environ.get("CUDA_ENGINE_SESSION_SECRET")
    old_sec_cookie = os.environ.get("CUDA_ENGINE_SESSION_COOKIE_SECURE")

    os.environ["CUDA_ENGINE_DEMO_MODE"] = "1"
    os.environ["CUDA_ENGINE_OWNER_KEY"] = TEST_OWNER_KEY
    os.environ["CUDA_ENGINE_SESSION_SECRET"] = TEST_SESSION_SECRET
    os.environ.pop("CUDA_ENGINE_SESSION_COOKIE_SECURE", None)
    reload_settings()
    AUTH_RATE_LIMITER.reset()
    OWNER_SESSION_MANAGER.reset()

    client = TestClient(create_app())
    yield client

    AUTH_RATE_LIMITER.reset()
    OWNER_SESSION_MANAGER.reset()
    for var, old in [
        ("CUDA_ENGINE_DEMO_MODE", old_demo),
        ("CUDA_ENGINE_OWNER_KEY", old_key),
        ("CUDA_ENGINE_SESSION_SECRET", old_secret),
        ("CUDA_ENGINE_SESSION_COOKIE_SECURE", old_sec_cookie),
    ]:
        if old is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = old
    reload_settings()


def test_01_valid_and_invalid_host_headers():
    """Valid localhost/testserver/public-demo hosts pass; malformed/untrusted hosts fail."""
    settings = reload_settings()
    assert is_trusted_host("127.0.0.1:8000", settings) is True
    assert is_trusted_host("localhost:5173", settings) is True
    assert is_trusted_host("testserver", settings) is True
    assert is_trusted_host("demo-app.trycloudflare.com", settings) is True

    assert is_trusted_host("evil.example", settings) is False
    assert is_trusted_host("evil.example:8000", settings) is False
    assert is_trusted_host("user@127.0.0.1", settings) is False
    assert is_trusted_host("127.0.0.1/evil", settings) is False
    assert is_trusted_host("bad host", settings) is False
    assert is_trusted_host("", settings) is False


def test_02_host_header_manipulation_cannot_make_untrusted_origin_trusted(hardened_client):
    """Forged Host: evil.example + Origin: https://evil.example must be rejected with 403."""
    resp = hardened_client.post(
        "/api/auth/session",
        json={"owner_key": TEST_OWNER_KEY},
        headers={"Host": "evil.example", "Origin": "https://evil.example"},
    )
    assert resp.status_code == 403
    assert "host" in resp.json()["detail"].lower()


def test_03_legitimate_localhost_and_public_demo_host_allowed(hardened_client):
    """Legitimate localhost and configured *.trycloudflare.com hosts succeed."""
    r_local = hardened_client.post(
        "/api/auth/session",
        json={"owner_key": TEST_OWNER_KEY},
        headers={"Host": "localhost:8000", "Origin": "http://localhost:8000"},
    )
    assert r_local.status_code == 200

    r_tunnel = hardened_client.post(
        "/api/auth/session",
        json={"owner_key": TEST_OWNER_KEY},
        headers={"Host": "nexora-demo.trycloudflare.com", "Origin": "https://nexora-demo.trycloudflare.com"},
    )
    assert r_tunnel.status_code == 200
    csrf = r_tunnel.json()["csrf_token"]

    with patch.object(ModelServer, "unload_model", return_value={"status": "unloaded", "unloaded_models": []}):
        r_unload = hardened_client.post(
            "/api/models/unload",
            headers={
                "Host": "nexora-demo.trycloudflare.com",
                "Origin": "https://nexora-demo.trycloudflare.com",
                "X-CSRF-Token": csrf,
            },
        )
    assert r_unload.status_code == 200


def test_04_spoofed_x_forwarded_proto_from_untrusted_client_ignored():
    """Direct untrusted external client spoofing X-Forwarded-Proto: https must NOT be treated as HTTPS."""
    settings = reload_settings()
    req = MagicMock()
    req.url.scheme = "http"
    req.client.host = "198.51.100.25"
    req.headers = {"x-forwarded-proto": "https"}

    assert is_trusted_proxy(req, settings) is False
    assert is_https_request(req, settings) is False


def test_05_trusted_proxy_https_sets_secure_cookie(hardened_client):
    """Trusted loopback/proxy forwarding X-Forwarded-Proto: https receives Secure flag on session cookie."""
    resp_https = hardened_client.post(
        "/api/auth/session",
        json={"owner_key": TEST_OWNER_KEY},
        headers={
            "Host": "nexora-demo.trycloudflare.com",
            "Origin": "https://nexora-demo.trycloudflare.com",
            "X-Forwarded-Proto": "https",
        },
    )
    assert resp_https.status_code == 200
    cookie_https = resp_https.headers.get("set-cookie", "").lower()
    assert "httponly" in cookie_https
    assert "secure" in cookie_https

    # Plain HTTP without X-Forwarded-Proto omits Secure flag
    resp_http = hardened_client.post(
        "/api/auth/session",
        json={"owner_key": TEST_OWNER_KEY},
        headers={"Host": "127.0.0.1:8000", "Origin": "http://127.0.0.1:8000"},
    )
    assert resp_http.status_code == 200
    cookie_http = resp_http.headers.get("set-cookie", "").lower()
    assert "httponly" in cookie_http
    assert "; secure" not in cookie_http
