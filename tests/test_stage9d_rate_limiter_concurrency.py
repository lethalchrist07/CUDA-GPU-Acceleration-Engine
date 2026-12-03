"""
NEXORA v1.0.0 — Stage 9D: Authentication Rate-Limiter Concurrency Regression Tests (Session-Migrated)
Deterministic verification of thread-safe atomic check-and-record operations
preventing TOCTOU race conditions under high-concurrency authentication bursts.
"""
import os
import threading
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from backend.auth import (
    AUTH_RATE_LIMITER,
    OWNER_SESSION_MANAGER,
    authenticate_owner_login,
)
from backend.config import reload_settings


TEST_KEY = "test-secret-owner-key-stage9d-concurrency-32char"
TEST_SESSION_SECRET = "test-session-secret-stage9d-concurrency-32char"


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    """Ensure a clean rate limiter and session state for every test."""
    AUTH_RATE_LIMITER.reset()
    OWNER_SESSION_MANAGER.reset()
    yield
    AUTH_RATE_LIMITER.reset()
    OWNER_SESSION_MANAGER.reset()


def make_mock_request(client_ip: str) -> MagicMock:
    """Create a mock Request with specified client IP and trusted Host."""
    req = MagicMock()
    req.client.host = client_ip
    req.headers = {"host": "127.0.0.1:8000"}
    return req


def make_mock_settings(owner_key: str = TEST_KEY, session_secret: str = TEST_SESSION_SECRET) -> MagicMock:
    """Create mock settings with specified owner key and session secret."""
    settings = MagicMock()
    settings.owner_key = owner_key
    settings.session_secret = session_secret
    settings.session_ttl_seconds = 3600
    settings.trusted_hosts = ["127.0.0.1", "localhost", "testserver"]
    settings.cors_origins = []
    settings.cors_origin_regex = ""
    return settings


class TestRateLimiterConcurrency:
    """Deterministic concurrency tests for atomic check-and-record rate limiter on login."""

    def test_01_concurrent_failed_attempts_cannot_exceed_limit(self):
        """
        Verify that 30 simultaneous failed login attempts from the same IP cannot
        bypass the 10-attempt limit through a check-then-record race.
        Precisely 10 attempts must return HTTP 401 (failures recorded),
        and precisely 20 attempts must be blocked with HTTP 429.
        """
        num_threads = 30
        client_ip = "198.51.100.50"
        barrier = threading.Barrier(num_threads)
        settings = make_mock_settings()

        results = []
        lock = threading.Lock()

        def worker(thread_idx: int):
            req = make_mock_request(client_ip)
            barrier.wait()
            try:
                authenticate_owner_login(req, f"invalid-token-{thread_idx}", settings=settings)
                with lock:
                    results.append(("200", 200, None))
            except HTTPException as exc:
                with lock:
                    results.append((str(exc.status_code), exc.status_code, exc.headers.get("Retry-After") if exc.headers else None))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        failed_401 = [r for r in results if r[1] == 401]
        rate_limited_429 = [r for r in results if r[1] == 429]

        assert len(failed_401) == 10, f"Expected 10 401s, got {len(failed_401)}"
        assert len(rate_limited_429) == 20, f"Expected 20 429s, got {len(rate_limited_429)}"
        for _, status_code, retry_after in rate_limited_429:
            assert status_code == 429
            assert retry_after is not None
            assert 0 < int(retry_after) <= 300

        assert len(AUTH_RATE_LIMITER._failures[client_ip]) == 10

    def test_02_subsequent_attempts_remain_rate_limited(self):
        """After 10 failures have been recorded within the window, subsequent attempts receive HTTP 429."""
        client_ip = "198.51.100.51"
        settings = make_mock_settings()

        for i in range(10):
            req = make_mock_request(client_ip)
            with pytest.raises(HTTPException) as exc_info:
                authenticate_owner_login(req, f"wrong-{i}", settings=settings)
            assert exc_info.value.status_code == 401

        with pytest.raises(HTTPException) as exc_11:
            authenticate_owner_login(make_mock_request(client_ip), "wrong-11", settings=settings)
        assert exc_11.value.status_code == 429
        assert "Retry-After" in exc_11.value.headers
        assert int(exc_11.value.headers["Retry-After"]) > 0

    def test_03_separate_client_ips_remain_independently_limited_under_concurrency(self):
        """Concurrent login attempts from independent client IPs are tracked and limited independently."""
        ip1 = "198.51.100.61"
        ip2 = "198.51.100.62"
        threads_per_ip = 25
        barrier = threading.Barrier(threads_per_ip * 2)
        settings = make_mock_settings()

        results_ip1 = []
        results_ip2 = []
        lock = threading.Lock()

        def worker(ip: str, idx: int):
            req = make_mock_request(ip)
            barrier.wait()
            try:
                authenticate_owner_login(req, f"bad-key-{idx}", settings=settings)
            except HTTPException as exc:
                with lock:
                    if ip == ip1:
                        results_ip1.append(exc.status_code)
                    else:
                        results_ip2.append(exc.status_code)

        threads = []
        for i in range(threads_per_ip):
            threads.append(threading.Thread(target=worker, args=(ip1, i)))
            threads.append(threading.Thread(target=worker, args=(ip2, i)))
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert results_ip1.count(401) == 10
        assert results_ip1.count(429) == 15
        assert results_ip2.count(401) == 10
        assert results_ip2.count(429) == 15
        assert len(AUTH_RATE_LIMITER._failures[ip1]) == 10
        assert len(AUTH_RATE_LIMITER._failures[ip2]) == 10

    def test_04_successful_owner_authentication_clears_history_atomically(self):
        """Legitimate owner login succeeds, creates a session, and atomically resets failure history."""
        client_ip = "198.51.100.70"
        settings = make_mock_settings()

        for i in range(7):
            with pytest.raises(HTTPException) as exc_info:
                authenticate_owner_login(make_mock_request(client_ip), f"wrong-{i}", settings=settings)
            assert exc_info.value.status_code == 401

        assert len(AUTH_RATE_LIMITER._failures[client_ip]) == 7

        session = authenticate_owner_login(make_mock_request(client_ip), TEST_KEY, settings=settings)
        assert "cookie_value" in session and "csrf_token" in session
        assert client_ip not in AUTH_RATE_LIMITER._failures

    def test_05_locked_out_ip_blocks_even_valid_owner_key(self):
        """Once an IP is locked out (10 failures), even a valid owner key receives HTTP 429."""
        client_ip = "198.51.100.80"
        settings = make_mock_settings()

        for i in range(10):
            with pytest.raises(HTTPException) as exc_info:
                authenticate_owner_login(make_mock_request(client_ip), f"wrong-{i}", settings=settings)
            assert exc_info.value.status_code == 401

        with pytest.raises(HTTPException) as exc_locked:
            authenticate_owner_login(make_mock_request(client_ip), TEST_KEY, settings=settings)
        assert exc_locked.value.status_code == 429
        assert "Retry-After" in exc_locked.value.headers

    def test_06_fastapi_app_client_concurrency(self):
        """End-to-end HTTP login concurrency through FastAPI TestClient POST /api/auth/session."""
        from fastapi.testclient import TestClient
        from backend.app import create_app

        old_demo = os.environ.get("CUDA_ENGINE_DEMO_MODE")
        old_key = os.environ.get("CUDA_ENGINE_OWNER_KEY")
        old_secret = os.environ.get("CUDA_ENGINE_SESSION_SECRET")
        os.environ["CUDA_ENGINE_DEMO_MODE"] = "1"
        os.environ["CUDA_ENGINE_OWNER_KEY"] = TEST_KEY
        os.environ["CUDA_ENGINE_SESSION_SECRET"] = TEST_SESSION_SECRET
        reload_settings()

        try:
            client = TestClient(create_app())
            num_requests = 20
            barrier = threading.Barrier(num_requests)
            status_codes = []
            lock = threading.Lock()

            def send_req(i: int):
                barrier.wait()
                resp = client.post(
                    "/api/auth/session",
                    json={"owner_key": f"concurrent-bad-{i}"},
                )
                with lock:
                    status_codes.append(resp.status_code)

            threads = [threading.Thread(target=send_req, args=(i,)) for i in range(num_requests)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert status_codes.count(401) == 10
            assert status_codes.count(429) == 10
        finally:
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
