"""
NEXORA — Comprehensive Regression Tests for Secure HttpOnly Owner Session & CSRF Migration
Covers all 15 session lifecycle, cookie, CSRF, rate-limiter, anti-spoofing,
ASGI 32KB/50MB enforcement, and frontend source-audit requirements.
"""
import os
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

from backend.app import create_app
from backend.auth import AUTH_RATE_LIMITER, OWNER_SESSION_MANAGER
from backend.config import reload_settings
from backend.serving import ModelServer


TEST_OWNER_KEY = "nexora_session_test_owner_key_987654321"
TEST_SESSION_SECRET = "nexora_session_signing_secret_abcdef_1234567890"
OVERSIZED_40KB = {"prompt": "A" * 40000}


@pytest.fixture
def session_client():
    """Isolated FastAPI TestClient with demo mode, owner key, and session secret configured."""
    old_demo = os.environ.get("CUDA_ENGINE_DEMO_MODE")
    old_key = os.environ.get("CUDA_ENGINE_OWNER_KEY")
    old_secret = os.environ.get("CUDA_ENGINE_SESSION_SECRET")
    old_ttl = os.environ.get("CUDA_ENGINE_SESSION_TTL_SECONDS")

    os.environ["CUDA_ENGINE_DEMO_MODE"] = "1"
    os.environ["CUDA_ENGINE_OWNER_KEY"] = TEST_OWNER_KEY
    os.environ["CUDA_ENGINE_SESSION_SECRET"] = TEST_SESSION_SECRET
    os.environ["CUDA_ENGINE_SESSION_TTL_SECONDS"] = "3600"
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
        ("CUDA_ENGINE_SESSION_TTL_SECONDS", old_ttl),
    ]:
        if old is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = old
    reload_settings()


def _login_owner(client: TestClient) -> str:
    """Helper to authenticate as owner and return CSRF token."""
    resp = client.post("/api/auth/session", json={"owner_key": TEST_OWNER_KEY})
    assert resp.status_code == 200
    data = resp.json()
    assert data["authenticated"] is True
    assert data["mode"] == "owner"
    return data["csrf_token"]


def test_01_valid_owner_login_issues_httponly_cookie_and_csrf(session_client):
    """Valid owner login sets HttpOnly cookie and returns CSRF token without exposing owner key."""
    resp = session_client.post("/api/auth/session", json={"owner_key": TEST_OWNER_KEY})
    assert resp.status_code == 200
    data = resp.json()
    assert data["authenticated"] is True
    assert data["mode"] == "owner"
    assert "csrf_token" in data and len(data["csrf_token"]) >= 16
    assert TEST_OWNER_KEY not in resp.text
    assert TEST_SESSION_SECRET not in resp.text

    set_cookie = resp.headers.get("set-cookie", "")
    assert "nexora_owner_session=" in set_cookie
    assert "httponly" in set_cookie.lower()
    assert "path=/" in set_cookie.lower()


def test_02_03_invalid_login_rate_limited_and_11th_blocked_without_double_count(session_client):
    """Invalid logins consume exactly 1 budget per attempt and lock out at attempt 11 with 429."""
    for i in range(10):
        resp = session_client.post("/api/auth/session", json={"owner_key": f"wrong-{i}"})
        assert resp.status_code == 401

    # No double-counting: exactly 10 failures recorded
    assert len(AUTH_RATE_LIMITER._failures.get("testclient", [])) == 10

    resp_11 = session_client.post("/api/auth/session", json={"owner_key": "wrong-11"})
    assert resp_11.status_code == 429
    assert "retry-after" in resp_11.headers


def test_04_valid_session_authorizes_owner_endpoints(session_client):
    """Authenticated owner session + CSRF token unlocks owner-only endpoints."""
    csrf = _login_owner(session_client)

    h_resp = session_client.get("/api/health")
    assert h_resp.status_code == 200
    assert h_resp.json()["mode"] == "owner"

    with patch.object(ModelServer, "unload_model", return_value={"status": "unloaded", "unloaded_models": []}):
        u_resp = session_client.post("/api/models/unload", headers={"X-CSRF-Token": csrf})
    assert u_resp.status_code == 200
    assert u_resp.json()["status"] == "unloaded"


def test_05_missing_invalid_expired_and_tampered_sessions_rejected(session_client):
    """Missing, invalid, tampered, and expired session cookies are rejected."""
    # Missing cookie -> public-demo / 403
    assert session_client.get("/api/health").json()["mode"] == "public-demo"
    assert session_client.post("/api/models/unload").status_code == 403

    # Tampered cookie
    csrf = _login_owner(session_client)
    orig_cookie = session_client.cookies.get("nexora_owner_session")
    assert orig_cookie
    parts = orig_cookie.split(".")
    tampered = f"{parts[0]}.{parts[1]}.{'0' * 64}"
    session_client.cookies.set("nexora_owner_session", tampered)
    assert session_client.get("/api/health").json()["mode"] == "public-demo"
    assert session_client.post("/api/models/unload", headers={"X-CSRF-Token": csrf}).status_code == 403

    # Expired session
    session_client.cookies.clear()
    os.environ["CUDA_ENGINE_SESSION_TTL_SECONDS"] = "60"
    reload_settings()
    csrf2 = _login_owner(session_client)
    with patch("backend.auth.time.time", return_value=time.time() + 120):
        assert session_client.get("/api/health").json()["mode"] == "public-demo"
        assert session_client.post("/api/models/unload", headers={"X-CSRF-Token": csrf2}).status_code == 403


def test_06_07_logout_invalidates_session_server_side_and_blocks_replay(session_client):
    """Logout revokes jti server-side so replaying the old cookie fails."""
    csrf = _login_owner(session_client)
    stolen_cookie = session_client.cookies.get("nexora_owner_session")
    assert stolen_cookie

    out_resp = session_client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf})
    assert out_resp.status_code == 200
    assert out_resp.json()["authenticated"] is False

    # Replay the old cookie after logout
    session_client.cookies.set("nexora_owner_session", stolen_cookie)
    assert session_client.get("/api/health").json()["mode"] == "public-demo"
    assert session_client.post("/api/models/unload", headers={"X-CSRF-Token": csrf}).status_code == 403


def test_08_raw_owner_key_header_cannot_bypass_session_on_api_routes(session_client):
    """Raw X-Owner-Key header alone must NOT authorize owner routes or bypass session auth."""
    resp_health = session_client.get("/api/health", headers={"X-Owner-Key": TEST_OWNER_KEY})
    assert resp_health.json()["mode"] == "public-demo"

    resp_unload = session_client.post("/api/models/unload", headers={"X-Owner-Key": TEST_OWNER_KEY})
    assert resp_unload.status_code == 403


def test_09_oversized_requests_with_raw_headers_uniformly_return_413_no_oracle(session_client):
    """
    Oversized (>32KB) POSTs with valid, invalid, or missing raw X-Owner-Key headers
    all produce identical HTTP 413 responses (zero credential oracle).
    """
    r_valid_raw = session_client.post("/api/models/unload", json=OVERSIZED_40KB, headers={"X-Owner-Key": TEST_OWNER_KEY})
    r_invalid_raw = session_client.post("/api/models/unload", json=OVERSIZED_40KB, headers={"X-Owner-Key": "wrong-key"})
    r_anon = session_client.post("/api/models/unload", json=OVERSIZED_40KB)

    assert r_valid_raw.status_code == 413
    assert r_invalid_raw.status_code == 413
    assert r_anon.status_code == 413
    assert r_valid_raw.json() == r_invalid_raw.json() == r_anon.json()


def test_10_11_valid_session_allows_above_32kb_and_rejects_above_50mb(session_client):
    """Authenticated owner session + CSRF unlocks >32KB up to 50MB; >50MB is rejected with 413."""
    csrf = _login_owner(session_client)

    with patch.object(ModelServer, "unload_model", return_value={"status": "unloaded", "unloaded_models": []}):
        r_40kb = session_client.post("/api/models/unload", json=OVERSIZED_40KB, headers={"X-CSRF-Token": csrf})
    assert r_40kb.status_code == 200

    # >50 MB rejected with 413 even with valid session
    r_60mb = session_client.post(
        "/api/models/unload",
        content=b"{}",
        headers={"X-CSRF-Token": csrf, "Content-Length": str(60 * 1024 * 1024)},
    )
    assert r_60mb.status_code == 413


def test_12_13_csrf_rejects_untrusted_origin_and_missing_token_allows_same_origin(session_client):
    """CSRF blocks untrusted Origin and missing/wrong X-CSRF-Token; allows valid same-origin."""
    csrf = _login_owner(session_client)

    # Missing CSRF token -> 403
    r_no_csrf = session_client.post("/api/models/unload")
    assert r_no_csrf.status_code == 403

    # Wrong CSRF token -> 403
    r_bad_csrf = session_client.post("/api/models/unload", headers={"X-CSRF-Token": "wrong-csrf"})
    assert r_bad_csrf.status_code == 403

    # Untrusted Origin -> 403 even with valid CSRF token
    r_bad_origin = session_client.post(
        "/api/models/unload",
        headers={"X-CSRF-Token": csrf, "Origin": "https://evil-attacker.example"},
    )
    assert r_bad_origin.status_code == 403

    # Legitimate same-origin + valid CSRF token -> 200
    with patch.object(ModelServer, "unload_model", return_value={"status": "unloaded", "unloaded_models": []}):
        r_ok = session_client.post(
            "/api/models/unload",
            headers={"X-CSRF-Token": csrf, "Origin": "http://testserver"},
        )
    assert r_ok.status_code == 200


def test_14_login_concurrency_and_spoofing_protection(session_client):
    """Concurrent login bursts and spoofed X-Forwarded-For prefixes cannot bypass rate limit."""
    # Spoofed X-Forwarded-For prefix
    for i in range(10):
        r = session_client.post(
            "/api/auth/session",
            json={"owner_key": f"bad-{i}"},
            headers={"X-Forwarded-For": f"10.0.0.{i}, 203.0.113.77"},
        )
        assert r.status_code == 401

    r_locked = session_client.post(
        "/api/auth/session",
        json={"owner_key": "bad-11"},
        headers={"X-Forwarded-For": "192.0.2.88, 203.0.113.77"},
    )
    assert r_locked.status_code == 429

    # Concurrent burst for a fresh IP
    AUTH_RATE_LIMITER.reset()
    num_threads = 20
    barrier = threading.Barrier(num_threads)
    codes = []
    lock = threading.Lock()

    def worker(idx: int):
        barrier.wait()
        resp = session_client.post(
            "/api/auth/session",
            json={"owner_key": f"burst-{idx}"},
            headers={"CF-Connecting-IP": "198.51.100.90"},
        )
        with lock:
            codes.append(resp.status_code)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert codes.count(401) == 10
    assert codes.count(429) == 10


def test_15_fails_closed_when_session_secret_missing(session_client):
    """Missing CUDA_ENGINE_SESSION_SECRET fails closed with HTTP 503."""
    os.environ["CUDA_ENGINE_SESSION_SECRET"] = ""
    reload_settings()

    resp = session_client.post("/api/auth/session", json={"owner_key": TEST_OWNER_KEY})
    assert resp.status_code == 503
    assert session_client.get("/api/auth/session").json()["authenticated"] is False


def test_16_frontend_no_raw_key_storage_or_header_transmission():
    """Verify frontend api.ts and trainingApi.ts contain zero raw owner-key storage or X-Owner-Key headers."""
    api_ts = Path("frontend/src/services/api.ts").read_text(encoding="utf-8")
    training_ts = Path("frontend/src/services/trainingApi.ts").read_text(encoding="utf-8")

    for src in (api_ts, training_ts):
        assert "X-Owner-Key" not in src
        assert "localStorage.setItem('nexora_owner_key'" not in src
        assert "sessionStorage.setItem('nexora_owner_key'" not in src
        assert "sessionStorage.getItem('nexora_owner_key'" not in src
        assert "X-CSRF-Token" in src
        assert "credentials: 'include'" in src
