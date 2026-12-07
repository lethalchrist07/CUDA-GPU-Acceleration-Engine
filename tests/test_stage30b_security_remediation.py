"""
NEXORA — Stage 30B Security & Deployment Remediation Regression Suite.

Covers all Stage 30 smoke-test findings:
1. Fail-closed public-demo mode defaults for non-loopback hosts & container/cloud runtimes.
2. Trusted client IP extraction (blocks CF-Connecting-IP spoofing behind ngrok unless opted in).
3. Tightened CORS regex, explicit allow_headers, Render origin/host support, and CSRF origin-trust checks.
4. Owner authorization for POST /api/models/unload and clean ASGI lifespan teardown in demo mode.
5. Render security defaults, single-worker enforcement, Dockerfile multi-stage build & non-root user,
   .dockerignore hygiene, and frontend asset packaging checks.
"""
from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from starlette.testclient import TestClient

from backend.app import create_app
from backend.auth import (
    AUTH_RATE_LIMITER,
    OWNER_SESSION_MANAGER,
    _is_origin_trusted,
    get_trusted_client_ip,
    is_trusted_host,
    validate_trusted_origin,
)
from backend.config import EngineSettings, reload_settings
from backend.data import ArtifactStore
from backend.serving import ModelServer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_OWNER_KEY = "nexora_stage30b_owner_key_987654321"
TEST_SESSION_SECRET = "nexora_stage30b_session_secret_abcdef"


@pytest.fixture
def isolated_env(monkeypatch):
    """Ensure clean auth/settings state around each test."""
    for var in (
        "CUDA_ENGINE_DEMO_MODE",
        "CUDA_ENGINE_HOST",
        "CUDA_ENGINE_OWNER_KEY",
        "CUDA_ENGINE_SESSION_SECRET",
        "CUDA_ENGINE_SESSION_COOKIE_SECURE",
        "CUDA_ENGINE_TRUST_CF_HEADERS",
        "CUDA_ENGINE_TRUSTED_HOSTS",
        "CUDA_ENGINE_TRUSTED_PROXIES",
        "CUDA_ENGINE_CORS_ORIGINS",
        "CUDA_ENGINE_CORS_ORIGIN_REGEX",
        "RENDER",
        "RENDER_EXTERNAL_URL",
        "KUBERNETES_SERVICE_HOST",
    ):
        monkeypatch.delenv(var, raising=False)
    AUTH_RATE_LIMITER.reset()
    OWNER_SESSION_MANAGER.reset()
    reload_settings()
    yield monkeypatch
    AUTH_RATE_LIMITER.reset()
    OWNER_SESSION_MANAGER.reset()
    reload_settings()


class TestFailClosedDemoDefaults:
    """Finding 1: Public/container deployments fail closed into public-demo mode."""

    @pytest.mark.parametrize("host", ["0.0.0.0", "::"])
    def test_non_loopback_host_fails_closed_to_demo_mode(self, isolated_env, host):
        isolated_env.setenv("CUDA_ENGINE_HOST", host)
        settings = reload_settings()
        assert settings.demo_mode is True

    @pytest.mark.parametrize(
        "cloud_var,cloud_val",
        [
            ("RENDER", "true"),
            ("RENDER_EXTERNAL_URL", "https://nexora-gpu-acceleration-engine.onrender.com"),
            ("KUBERNETES_SERVICE_HOST", "10.0.0.1"),
        ],
    )
    def test_cloud_runtime_fails_closed_to_demo_mode(self, isolated_env, cloud_var, cloud_val):
        isolated_env.setenv("CUDA_ENGINE_HOST", "127.0.0.1")
        isolated_env.setenv(cloud_var, cloud_val)
        settings = reload_settings()
        assert settings.demo_mode is True

    def test_local_loopback_defaults_to_read_write_when_unset(self, isolated_env):
        isolated_env.setenv("CUDA_ENGINE_HOST", "127.0.0.1")
        with patch("backend.config.Path.exists", return_value=False):
            settings = EngineSettings()
        assert settings.demo_mode is False

    def test_explicit_demo_mode_zero_overrides_non_loopback(self, isolated_env):
        isolated_env.setenv("CUDA_ENGINE_HOST", "0.0.0.0")
        isolated_env.setenv("CUDA_ENGINE_DEMO_MODE", "0")
        settings = reload_settings()
        assert settings.demo_mode is False


class TestTrustedClientIPAndRateLimiting:
    """Finding 2: Prevent CF-Connecting-IP spoofing behind ngrok from bypassing rate limits."""

    def test_cf_connecting_ip_spoof_cannot_bypass_lockout_by_default(self, isolated_env):
        isolated_env.setenv("CUDA_ENGINE_DEMO_MODE", "1")
        isolated_env.setenv("CUDA_ENGINE_OWNER_KEY", TEST_OWNER_KEY)
        isolated_env.setenv("CUDA_ENGINE_SESSION_SECRET", TEST_SESSION_SECRET)
        reload_settings()

        with TestClient(create_app()) as client:
            for i in range(10):
                r = client.post("/api/auth/session", json={"owner_key": f"bad-{i}"})
                assert r.status_code == 401

            r_locked = client.post("/api/auth/session", json={"owner_key": "bad-11"})
            assert r_locked.status_code == 429

            # Spoofed CF-Connecting-IP must NOT create a fresh rate-limit bucket behind loopback/ngrok
            r_spoof = client.post(
                "/api/auth/session",
                json={"owner_key": "bad-12"},
                headers={"CF-Connecting-IP": "198.51.100.77"},
            )
            assert r_spoof.status_code == 429

    def test_cf_connecting_ip_honored_only_when_explicitly_enabled(self, isolated_env):
        isolated_env.setenv("CUDA_ENGINE_TRUST_CF_HEADERS", "1")
        settings = reload_settings()

        req = MagicMock()
        req.client.host = "127.0.0.1"
        req.headers = {
            "cf-connecting-ip": "198.51.100.77",
            "x-forwarded-for": "10.0.0.1, 203.0.113.50",
        }
        assert get_trusted_client_ip(req, settings=settings) == "198.51.100.77"

    def test_rightmost_xff_used_for_trusted_proxy_and_ignored_for_untrusted_peer(self, isolated_env):
        isolated_env.setenv("CUDA_ENGINE_TRUSTED_PROXIES", "127.0.0.1,10.0.0.5")
        settings = reload_settings()

        trusted_req = MagicMock()
        trusted_req.client.host = "10.0.0.5"
        trusted_req.headers = {
            "cf-connecting-ip": "198.51.100.77",
            "x-forwarded-for": "1.2.3.4, 203.0.113.42",
        }
        assert get_trusted_client_ip(trusted_req, settings=settings) == "203.0.113.42"

        untrusted_req = MagicMock()
        untrusted_req.client.host = "198.51.100.25"
        untrusted_req.headers = {
            "cf-connecting-ip": "127.0.0.1",
            "x-forwarded-for": "127.0.0.1",
        }
        assert get_trusted_client_ip(untrusted_req, settings=settings) == "198.51.100.25"


class TestCorsAndOriginValidation:
    """Finding 3 & 5: Tightened CORS regex, origin-trust validation, Render host support, and CSRF."""

    @pytest.mark.parametrize(
        "origin",
        [
            "https://demo-123.ngrok-free.app",
            "https://nexora.ngrok.app",
            "https://nexora.ngrok.io",
            "https://peace-words.trycloudflare.com",
            "https://nexora-gpu-acceleration-engine.onrender.com",
        ],
    )
    def test_legitimate_single_label_origins_accepted(self, isolated_env, origin):
        settings = reload_settings()
        assert _is_origin_trusted(origin, "127.0.0.1:8000", settings) is True

    @pytest.mark.parametrize(
        "bad_origin",
        [
            "https://attacker.github.io",
            "https://attacker.pages.dev",
            "https://evil.com/.github.io",
            "https://evil.com/.ngrok-free.app",
            "https://evil.com?next=.onrender.com",
            "https://user@demo.ngrok-free.app",
            "https://nested.sub.ngrok-free.app",
            "https://demo.ngrok-free.app/extra-path",
            "https://evil.example.com",
        ],
    )
    def test_multi_tenant_and_regex_bypass_origins_rejected(self, isolated_env, bad_origin):
        settings = reload_settings()
        assert _is_origin_trusted(bad_origin, "127.0.0.1:8000", settings) is False

    def test_cors_preflight_allows_render_and_ngrok_and_blocks_wildcard_github_io(self, isolated_env):
        isolated_env.setenv("CUDA_ENGINE_DEMO_MODE", "1")
        reload_settings()

        with TestClient(create_app()) as client:
            r_render = client.options(
                "/api/health",
                headers={
                    "Origin": "https://nexora-gpu-acceleration-engine.onrender.com",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert r_render.status_code == 200
            assert (
                r_render.headers.get("access-control-allow-origin")
                == "https://nexora-gpu-acceleration-engine.onrender.com"
            )

            r_ngrok = client.options(
                "/api/health",
                headers={
                    "Origin": "https://smoke-test.ngrok-free.app",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type,x-csrf-token,ngrok-skip-browser-warning",
                },
            )
            assert r_ngrok.status_code == 200
            assert r_ngrok.headers.get("access-control-allow-origin") == "https://smoke-test.ngrok-free.app"

            r_github = client.options(
                "/api/health",
                headers={
                    "Origin": "https://attacker.github.io",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert r_github.status_code == 400
            assert r_github.headers.get("access-control-allow-origin") is None

    def test_render_host_and_sec_fetch_site_cross_site_without_origin(self, isolated_env):
        isolated_env.setenv("CUDA_ENGINE_DEMO_MODE", "1")
        isolated_env.setenv("CUDA_ENGINE_OWNER_KEY", TEST_OWNER_KEY)
        isolated_env.setenv("CUDA_ENGINE_SESSION_SECRET", TEST_SESSION_SECRET)
        isolated_env.setenv("CUDA_ENGINE_SESSION_COOKIE_SECURE", "1")
        reload_settings()

        assert is_trusted_host("nexora-gpu-acceleration-engine.onrender.com", reload_settings()) is True
        assert is_trusted_host("evil.com/.onrender.com", reload_settings()) is False

        with TestClient(create_app()) as client:
            r_login = client.post(
                "/api/auth/session",
                json={"owner_key": TEST_OWNER_KEY},
                headers={
                    "Host": "nexora-gpu-acceleration-engine.onrender.com",
                    "Origin": "https://nexora-gpu-acceleration-engine.onrender.com",
                },
            )
            assert r_login.status_code == 200
            assert "secure" in r_login.headers.get("set-cookie", "").lower()

            # Cross-site request omitting Origin header must be blocked
            r_cross_site = client.post(
                "/api/auth/session",
                json={"owner_key": TEST_OWNER_KEY},
                headers={
                    "Host": "nexora-gpu-acceleration-engine.onrender.com",
                    "Sec-Fetch-Site": "cross-site",
                },
            )
            assert r_cross_site.status_code == 403


class TestOwnerUnloadAndLifespanShutdown:
    """Finding 7: Owner POST /api/models/unload and lifespan teardown in demo mode."""

    def test_unmocked_owner_unload_succeeds_and_anon_denied(self, isolated_env):
        isolated_env.setenv("CUDA_ENGINE_DEMO_MODE", "1")
        isolated_env.setenv("CUDA_ENGINE_OWNER_KEY", TEST_OWNER_KEY)
        isolated_env.setenv("CUDA_ENGINE_SESSION_SECRET", TEST_SESSION_SECRET)
        reload_settings()

        with TestClient(create_app()) as client:
            r_anon = client.post("/api/models/unload")
            assert r_anon.status_code == 403

            r_login = client.post("/api/auth/session", json={"owner_key": TEST_OWNER_KEY})
            assert r_login.status_code == 200
            csrf = r_login.json()["csrf_token"]

            r_owner = client.post("/api/models/unload", headers={"X-CSRF-Token": csrf})
            assert r_owner.status_code == 200
            assert r_owner.json()["status"] == "unloaded"

    def test_lifespan_shutdown_does_not_fail_with_403_in_demo_mode(self, isolated_env, caplog):
        isolated_env.setenv("CUDA_ENGINE_DEMO_MODE", "1")
        reload_settings()

        with caplog.at_level(logging.WARNING, logger="cuda_engine.app"):
            with TestClient(create_app()) as client:
                r_load = client.post("/api/models/load", json={"model_name": "baseline_mlp", "device": "cpu"})
                assert r_load.status_code == 200

        assert "Error unloading serving models" not in caplog.text
        assert "Model unloading is forbidden" not in caplog.text


class TestPackagingAndDeploymentManifests:
    """Findings 4, 5, 6: Dockerfile, render.yaml, .dockerignore, start_public_demo.bat, and frontend/dist."""

    def test_dockerfile_hardening_and_multistage_build(self):
        df = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
        assert "AS frontend-builder" in df
        assert "npm ci" in df and "npm run build" in df
        assert "COPY --from=frontend-builder /frontend/dist/ /app/frontend/dist/" in df
        assert "CUDA_ENGINE_DEMO_MODE=1" in df
        assert "CUDA_ENGINE_SESSION_COOKIE_SECURE=1" in df
        assert "CUDA_ENGINE_TRUST_CF_HEADERS=0" in df
        assert "WEB_CONCURRENCY=1" in df
        assert "--workers 1" in df
        assert "USER nexora" in df
        assert "chmod -R 777" not in df
        assert '"torch>=2.4.0,<2.7.0"' in df
        assert " torch>=2.4.0,<2.7.0 " not in df

    def test_dockerignore_supports_clean_clone_frontend_build_and_excludes_secrets(self):
        di = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
        lines = {line.strip() for line in di.splitlines() if line.strip() and not line.strip().startswith("#")}
        assert "frontend/src" not in lines
        assert "frontend/public" not in lines
        assert "frontend/dist" in lines
        assert ".env" in lines
        assert ".env.*" in lines
        assert "data/*.db" in lines
        assert "results/.digest_cache.json" in lines

    def test_render_yaml_security_defaults(self):
        ry = (PROJECT_ROOT / "render.yaml").read_text(encoding="utf-8")
        for expected in (
            "CUDA_ENGINE_DEMO_MODE",
            "CUDA_ENGINE_SESSION_COOKIE_SECURE",
            "CUDA_ENGINE_TRUST_CF_HEADERS",
            "CUDA_ENGINE_TRUSTED_HOSTS",
            "nexora-gpu-acceleration-engine.onrender.com",
            "WEB_CONCURRENCY",
        ):
            assert expected in ry

    def test_start_public_demo_bat_single_worker_and_asset_check(self):
        bat = (PROJECT_ROOT / "start_public_demo.bat").read_text(encoding="utf-8")
        assert "CUDA_ENGINE_DEMO_MODE=1" in bat
        assert "CUDA_ENGINE_TRUST_CF_HEADERS=0" in bat
        assert "WEB_CONCURRENCY=1" in bat
        assert "--workers 1" in bat
        assert "/assets/" in bat

    def test_frontend_dist_referenced_assets_exist(self):
        dist_dir = PROJECT_ROOT / "frontend" / "dist"
        index_html = (dist_dir / "index.html").read_text(encoding="utf-8")
        refs = re.findall(r'(?:src|href)="(/assets/[^"]+)"', index_html)
        assert len(refs) >= 2
        for ref in refs:
            asset_path = dist_dir / ref.lstrip("/")
            assert asset_path.is_file() and asset_path.stat().st_size > 0


class TestWindowsLauncherCmdAssetCheck:
    """P1 Regression: start_public_demo.bat CMD.exe quoting and asset-check execution."""

    @staticmethod
    def _extract_asset_check_block() -> str:
        bat = (PROJECT_ROOT / "start_public_demo.bat").read_text(encoding="utf-8")
        m = re.search(
            r'set "NEED_FRONTEND_BUILD=0".*?if errorlevel 1 set "NEED_FRONTEND_BUILD=1"',
            bat,
            flags=re.DOTALL,
        )
        assert m is not None, "Asset check block not found in start_public_demo.bat"
        return m.group(0)

    def test_asset_check_block_avoids_parenthesized_escaped_quote_bug(self):
        block = self._extract_asset_check_block()
        assert '\\"' not in block
        assert ") else (" not in block

        bat = (PROJECT_ROOT / "start_public_demo.bat").read_text(encoding="utf-8")
        assert '--host 127.0.0.1 --port 8000 --workers 1' in bat
        assert 'set "CUDA_ENGINE_DEMO_MODE=1"' in bat
        assert 'set "CUDA_ENGINE_TRUST_CF_HEADERS=0"' in bat
        assert 'set "WEB_CONCURRENCY=1"' in bat

    @pytest.mark.skipif(os.name != "nt", reason="Requires Windows cmd.exe")
    def test_cmd_exe_asset_detection_missing_incomplete_present_and_repo(self, tmp_path):
        block = self._extract_asset_check_block()

        def run_block(project_root: Path) -> int:
            harness = tmp_path / "harness_asset_check.bat"
            root_str = str(project_root).rstrip("\\/") + "\\"
            content = (
                "@echo off\n"
                "setlocal enabledelayedexpansion\n"
                f'set "PROJECT_ROOT={root_str}"\n'
                f'set "PYTHON_EXE={sys.executable}"\n'
                'set "PYTHONDONTWRITEBYTECODE=1"\n'
                f"{block}\n"
                "echo NEED_FRONTEND_BUILD=!NEED_FRONTEND_BUILD!\n"
                "exit /b 0\n"
            )
            harness.write_text(content, encoding="utf-8", newline="\r\n")
            proc = subprocess.run(
                ["cmd", "/c", str(harness)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            assert proc.returncode == 0, f"cmd.exe failed ({proc.returncode}): {proc.stderr} {proc.stdout}"
            assert "was unexpected at this time" not in (proc.stderr + proc.stdout)
            m = re.search(r"NEED_FRONTEND_BUILD=(\d)", proc.stdout)
            assert m is not None, f"Missing output marker in: {proc.stdout}"
            return int(m.group(1))

        # 1. Missing dist/index.html -> needs build (1)
        case_missing = tmp_path / "case_missing"
        case_missing.mkdir()
        assert run_block(case_missing) == 1

        # 2. index.html references missing asset -> needs build (1)
        case_incomplete = tmp_path / "case_incomplete"
        (case_incomplete / "frontend" / "dist" / "assets").mkdir(parents=True)
        (case_incomplete / "frontend" / "dist" / "index.html").write_text(
            '<script type="module" src="/assets/missing.js"></script>',
            encoding="utf-8",
        )
        assert run_block(case_incomplete) == 1

        # 3. index.html references existing assets -> no build needed (0)
        case_present = tmp_path / "case_present"
        (case_present / "frontend" / "dist" / "assets").mkdir(parents=True)
        (case_present / "frontend" / "dist" / "assets" / "app.js").write_text("console.log(1);", encoding="utf-8")
        (case_present / "frontend" / "dist" / "assets" / "app.css").write_text("body{}", encoding="utf-8")
        (case_present / "frontend" / "dist" / "index.html").write_text(
            '<script type="module" src="/assets/app.js"></script>'
            '<link rel="stylesheet" href="/assets/app.css">',
            encoding="utf-8",
        )
        assert run_block(case_present) == 0

        # 4. Actual repository frontend/dist -> no build needed (0)
        assert run_block(PROJECT_ROOT) == 0


class TestForceRehashProtection:
    """P2a Regression: Prevent anonymous public-demo callers from triggering force_rehash=true."""

    def test_force_rehash_blocked_for_anon_and_raw_key_but_allowed_for_owner_and_normal_listing(self, isolated_env):
        isolated_env.setenv("CUDA_ENGINE_DEMO_MODE", "1")
        isolated_env.setenv("CUDA_ENGINE_OWNER_KEY", TEST_OWNER_KEY)
        isolated_env.setenv("CUDA_ENGINE_SESSION_SECRET", TEST_SESSION_SECRET)
        reload_settings()

        fake_catalog = {
            "status": "available",
            "fetched_at": "2026-12-07T00:00:00Z",
            "checkpoints": [{"id": "best_model", "filename": "best_model.pt"}],
        }

        with patch.object(ArtifactStore, "checkpoints_catalog", return_value=fake_catalog) as mock_cat:
            with TestClient(create_app()) as client:
                # Normal listing preserved for anonymous public callers
                r_normal = client.get("/api/checkpoints")
                assert r_normal.status_code == 200
                mock_cat.assert_called_with(force_rehash=False)
                mock_cat.reset_mock()

                # force_rehash=true denied for anonymous callers (both list & detail)
                r_anon_rehash = client.get("/api/checkpoints?force_rehash=true")
                assert r_anon_rehash.status_code == 403
                r_detail_rehash = client.get("/api/checkpoints/best_model?force_rehash=true")
                assert r_detail_rehash.status_code == 403
                mock_cat.assert_not_called()

                # Raw X-Owner-Key header without session cookie is also denied
                r_raw = client.get("/api/checkpoints?force_rehash=true", headers={"X-Owner-Key": TEST_OWNER_KEY})
                assert r_raw.status_code == 403
                mock_cat.assert_not_called()

                # Valid owner session unlocks force_rehash=true
                r_login = client.post("/api/auth/session", json={"owner_key": TEST_OWNER_KEY})
                assert r_login.status_code == 200

                r_owner_list = client.get("/api/checkpoints?force_rehash=true")
                assert r_owner_list.status_code == 200
                mock_cat.assert_called_with(force_rehash=True)
                mock_cat.reset_mock()

                r_owner_detail = client.get("/api/checkpoints/best_model?force_rehash=true")
                assert r_owner_detail.status_code == 200
                mock_cat.assert_called_with(force_rehash=True)

    def test_force_rehash_allowed_in_standard_read_write_mode(self, isolated_env):
        isolated_env.setenv("CUDA_ENGINE_DEMO_MODE", "0")
        reload_settings()

        fake_catalog = {"status": "available", "fetched_at": "2026-12-07T00:00:00Z", "checkpoints": []}
        with patch.object(ArtifactStore, "checkpoints_catalog", return_value=fake_catalog) as mock_cat:
            with TestClient(create_app()) as client:
                r = client.get("/api/checkpoints?force_rehash=true")
                assert r.status_code == 200
                mock_cat.assert_called_once_with(force_rehash=True)


class TestCrLfRejectionBeforeNormalization:
    """P2b Regression: Reject CR and LF in host/origin/referer before whitespace stripping."""

    @pytest.mark.parametrize(
        "bad_host",
        [
            "127.0.0.1:8000\n",
            "127.0.0.1:8000\r",
            "demo.ngrok-free.app\r\n",
            "\nlocalhost",
            "localhost\r\nX-Injected: 1",
        ],
    )
    def test_is_trusted_host_rejects_crlf(self, isolated_env, bad_host):
        settings = reload_settings()
        assert is_trusted_host(bad_host, settings) is False

    @pytest.mark.parametrize(
        "bad_origin",
        [
            "https://demo.ngrok-free.app\n",
            "https://demo.ngrok-free.app\r",
            "https://demo.ngrok-free.app\r\n",
            "\nhttp://localhost:8000",
            "http://localhost:8000\r\n",
        ],
    )
    def test_is_origin_trusted_rejects_crlf(self, isolated_env, bad_origin):
        settings = reload_settings()
        assert _is_origin_trusted(bad_origin, "127.0.0.1:8000", settings) is False

    def test_validate_trusted_origin_rejects_crlf_in_host_origin_and_referer(self, isolated_env):
        settings = reload_settings()

        req_host = MagicMock()
        req_host.headers = {"host": "127.0.0.1:8000\n"}
        with pytest.raises(HTTPException) as exc1:
            validate_trusted_origin(req_host, settings=settings)
        assert exc1.value.status_code == 403

        req_origin = MagicMock()
        req_origin.headers = {"host": "127.0.0.1:8000", "origin": "https://demo.ngrok-free.app\r\n"}
        with pytest.raises(HTTPException) as exc2:
            validate_trusted_origin(req_origin, settings=settings)
        assert exc2.value.status_code == 403

        req_ref = MagicMock()
        req_ref.headers = {"host": "127.0.0.1:8000", "referer": "https://demo.ngrok-free.app/page\n"}
        with pytest.raises(HTTPException) as exc3:
            validate_trusted_origin(req_ref, settings=settings)
        assert exc3.value.status_code == 403

        # Legitimate host/origin still accepted
        req_ok = MagicMock()
        req_ok.headers = {"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:8000"}
        validate_trusted_origin(req_ok, settings=settings)


class TestCleanCloneLauncherSafeguards:
    """Stage 3B Regression: Clean-clone npm ci bootstrap, missing npm handling, asset checks, and Git index state."""

    def test_all_three_launchers_include_npm_ci_missing_npm_and_asset_checks(self):
        for filename in ("start_public_demo.bat", "start_platform.bat", "start_platform.ps1"):
            content = (PROJECT_ROOT / filename).read_text(encoding="utf-8")
            assert "node_modules" in content, f"{filename} missing node_modules check"
            assert "npm" in content and "ci" in content, f"{filename} missing npm ci step"
            assert "run build" in content, f"{filename} missing npm run build step"
            assert "/assets/" in content, f"{filename} missing hashed /assets/ validation"
            assert "Node.js / npm was not found on PATH" in content, f"{filename} missing clear npm-not-found error"
            assert "backend.app:app --host 127.0.0.1 --port 8000" in content

        demo_bat = (PROJECT_ROOT / "start_public_demo.bat").read_text(encoding="utf-8")
        assert 'set "CUDA_ENGINE_DEMO_MODE=1"' in demo_bat
        assert 'set "CUDA_ENGINE_TRUST_CF_HEADERS=0"' in demo_bat
        assert 'set "WEB_CONCURRENCY=1"' in demo_bat
        assert "--workers 1" in demo_bat

    @pytest.mark.skipif(os.name != "nt", reason="Requires Windows cmd.exe")
    @pytest.mark.parametrize("launcher_name", ["start_public_demo.bat", "start_platform.bat"])
    def test_batch_launchers_clean_clone_safeguards_in_cmd_exe(self, tmp_path, launcher_name):
        bat = (PROJECT_ROOT / launcher_name).read_text(encoding="utf-8")
        m = re.search(
            r'(set "NEED_FRONTEND_BUILD=0".*?echo \[-\] Frontend build completed.*?\r?\n\))',
            bat,
            flags=re.DOTALL,
        )
        assert m is not None, f"Clean-clone build/verify block not found in {launcher_name}"
        block = re.sub(r"^\s*pause\s*$", "", m.group(1), flags=re.MULTILINE)

        fake_bin = tmp_path / f"fake_bin_{launcher_name.replace('.', '_')}"
        fake_bin.mkdir(parents=True)
        (fake_bin / "npm.cmd").write_text(
            "@echo off\r\n"
            'echo %*>>"%NPM_LOG%"\r\n'
            'if "%NPM_SKIP_ASSETS%"=="1" exit /b 0\r\n'
            'echo %* | findstr /C:" run build" >nul\r\n'
            "if not errorlevel 1 (\r\n"
            '    if not exist "%FAKE_DIST%\\assets" mkdir "%FAKE_DIST%\\assets"\r\n'
            '    >"%FAKE_DIST%\\assets\\index-test123.js" echo console.log(1^);\r\n'
            '    >"%FAKE_DIST%\\assets\\index-test123.css" echo body{}\r\n'
            '    >"%FAKE_DIST%\\index.html" echo ^<script src="/assets/index-test123.js"^>^</script^>^<link href="/assets/index-test123.css"^>\r\n'
            ")\r\n"
            "exit /b 0\r\n",
            encoding="utf-8",
        )

        system32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")

        def run_case(name: str, with_node_modules: bool, with_dist: bool, skip_assets: bool = False, include_npm: bool = True):
            case_root = tmp_path / f"{launcher_name}_{name}"
            frontend_dir = case_root / "frontend"
            frontend_dir.mkdir(parents=True)
            if with_node_modules:
                (frontend_dir / "node_modules").mkdir()
            if with_dist:
                assets = frontend_dir / "dist" / "assets"
                assets.mkdir(parents=True)
                (assets / "index-ok.js").write_text("console.log(1);", encoding="utf-8")
                (assets / "index-ok.css").write_text("body{}", encoding="utf-8")
                (frontend_dir / "dist" / "index.html").write_text(
                    '<script src="/assets/index-ok.js"></script><link href="/assets/index-ok.css">',
                    encoding="utf-8",
                )

            npm_log = tmp_path / f"{launcher_name}_{name}_npm.log"
            harness = tmp_path / f"{launcher_name}_{name}_harness.bat"
            root_str = str(case_root).rstrip("\\/") + "\\"
            harness.write_text(
                "@echo off\n"
                "setlocal enabledelayedexpansion\n"
                f'set "PROJECT_ROOT={root_str}"\n'
                f'set "PYTHON_EXE={sys.executable}"\n'
                'set "PYTHONDONTWRITEBYTECODE=1"\n'
                f"{block}\n"
                "exit /b 0\n",
                encoding="utf-8",
                newline="\r\n",
            )
            env = os.environ.copy()
            env["PATH"] = f"{fake_bin};{system32}" if include_npm else system32
            env["NPM_LOG"] = str(npm_log)
            env["FAKE_DIST"] = str(frontend_dir / "dist")
            env["NPM_SKIP_ASSETS"] = "1" if skip_assets else "0"
            proc = subprocess.run(["cmd", "/c", str(harness)], capture_output=True, text=True, env=env, timeout=15)
            log_lines = npm_log.read_text(encoding="utf-8").splitlines() if npm_log.exists() else []
            assert "was unexpected at this time" not in (proc.stderr + proc.stdout)
            return proc, log_lines

        # a. Clean clone (no dist, no node_modules) -> runs ci then build
        p_clean, logs_clean = run_case("clean", with_node_modules=False, with_dist=False)
        assert p_clean.returncode == 0, p_clean.stdout + p_clean.stderr
        assert len(logs_clean) == 2
        assert " ci" in logs_clean[0]
        assert " run build" in logs_clean[1]

        # b. Existing node_modules, missing dist -> skips ci, runs build only
        p_mods, logs_mods = run_case("with_mods", with_node_modules=True, with_dist=False)
        assert p_mods.returncode == 0, p_mods.stdout + p_mods.stderr
        assert len(logs_mods) == 1
        assert " run build" in logs_mods[0]

        # c. Existing complete dist -> runs neither ci nor build
        p_dist, logs_dist = run_case("with_dist", with_node_modules=True, with_dist=True)
        assert p_dist.returncode == 0, p_dist.stdout + p_dist.stderr
        assert logs_dist == []

        # d. Build exits 0 without producing assets -> fails post-build validation
        p_bad_build, _ = run_case("bad_build", with_node_modules=True, with_dist=False, skip_assets=True)
        assert p_bad_build.returncode != 0
        assert "dist\\index.html or referenced hashed assets are missing" in p_bad_build.stdout

        # e. Missing npm on PATH -> exits non-zero with clear message
        p_no_npm, _ = run_case("no_npm", with_node_modules=False, with_dist=False, include_npm=False)
        assert p_no_npm.returncode != 0
        assert "Node.js / npm was not found on PATH" in p_no_npm.stdout

    @pytest.mark.skipif(os.name != "nt", reason="Requires Windows PowerShell")
    def test_powershell_launcher_clean_clone_safeguards(self, tmp_path):
        ps1 = (PROJECT_ROOT / "start_platform.ps1").read_text(encoding="utf-8")
        m = re.search(
            r"(function Test-FrontendDistValid.*?)(?=# 1\. Start Single-Server Production Service)",
            ps1,
            flags=re.DOTALL,
        )
        assert m is not None, "Test-FrontendDistValid block not found in start_platform.ps1"
        block = m.group(1)

        fake_bin = tmp_path / "ps_fake_bin"
        fake_bin.mkdir(parents=True)
        (fake_bin / "npm.cmd").write_text(
            "@echo off\r\n"
            'echo %*>>"%NPM_LOG%"\r\n'
            'if "%NPM_SKIP_ASSETS%"=="1" exit /b 0\r\n'
            'echo %* | findstr /C:" run build" >nul\r\n'
            "if not errorlevel 1 (\r\n"
            '    if not exist "%FAKE_DIST%\\assets" mkdir "%FAKE_DIST%\\assets"\r\n'
            '    >"%FAKE_DIST%\\assets\\index-test123.js" echo console.log(1^);\r\n'
            '    >"%FAKE_DIST%\\assets\\index-test123.css" echo body{}\r\n'
            '    >"%FAKE_DIST%\\index.html" echo ^<script src="/assets/index-test123.js"^>^</script^>^<link href="/assets/index-test123.css"^>\r\n'
            ")\r\n"
            "exit /b 0\r\n",
            encoding="utf-8",
        )

        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        ps_dir = os.path.join(system_root, "System32", "WindowsPowerShell", "v1.0")
        system32 = os.path.join(system_root, "System32")

        def run_ps_case(name: str, with_node_modules: bool, with_dist: bool, skip_assets: bool = False, include_npm: bool = True):
            case_root = tmp_path / f"ps_{name}"
            frontend_dir = case_root / "frontend"
            frontend_dir.mkdir(parents=True)
            if with_node_modules:
                (frontend_dir / "node_modules").mkdir()
            if with_dist:
                assets = frontend_dir / "dist" / "assets"
                assets.mkdir(parents=True)
                (assets / "index-ok.js").write_text("console.log(1);", encoding="utf-8")
                (assets / "index-ok.css").write_text("body{}", encoding="utf-8")
                (frontend_dir / "dist" / "index.html").write_text(
                    '<script src="/assets/index-ok.js"></script><link href="/assets/index-ok.css">',
                    encoding="utf-8",
                )

            npm_log = tmp_path / f"ps_{name}_npm.log"
            script = tmp_path / f"ps_{name}.ps1"
            script.write_text(
                '$ErrorActionPreference = "Stop"\r\n'
                f'$projectRoot = "{case_root}"\r\n'
                f"{block}\r\n"
                "exit 0\r\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            env["PATH"] = f"{fake_bin};{ps_dir};{system32}" if include_npm else f"{ps_dir};{system32}"
            env["NPM_LOG"] = str(npm_log)
            env["FAKE_DIST"] = str(frontend_dir / "dist")
            env["NPM_SKIP_ASSETS"] = "1" if skip_assets else "0"
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                capture_output=True,
                text=True,
                env=env,
                timeout=20,
            )
            log_lines = npm_log.read_text(encoding="utf-8").splitlines() if npm_log.exists() else []
            return proc, log_lines

        # a. Clean clone -> npm ci + npm run build
        p_clean, logs_clean = run_ps_case("clean", with_node_modules=False, with_dist=False)
        assert p_clean.returncode == 0, p_clean.stdout + p_clean.stderr
        assert len(logs_clean) == 2
        assert " ci" in logs_clean[0]
        assert " run build" in logs_clean[1]

        # b. Existing node_modules -> npm run build only
        p_mods, logs_mods = run_ps_case("with_mods", with_node_modules=True, with_dist=False)
        assert p_mods.returncode == 0, p_mods.stdout + p_mods.stderr
        assert len(logs_mods) == 1
        assert " run build" in logs_mods[0]

        # c. Existing complete dist -> neither ci nor build
        p_dist, logs_dist = run_ps_case("with_dist", with_node_modules=True, with_dist=True)
        assert p_dist.returncode == 0, p_dist.stdout + p_dist.stderr
        assert logs_dist == []

        # d. Build succeeds without assets -> post-build verification fails
        p_bad_build, _ = run_ps_case("bad_build", with_node_modules=True, with_dist=False, skip_assets=True)
        assert p_bad_build.returncode != 0
        assert "dist\\index.html or referenced hashed assets are missing" in p_bad_build.stdout

        # e. Missing npm -> fails clearly
        p_no_npm, _ = run_ps_case("no_npm", with_node_modules=False, with_dist=False, include_npm=False)
        assert p_no_npm.returncode != 0
        assert "Node.js / npm was not found on PATH" in p_no_npm.stdout

        # f. Repo frontend/dist validates True
        repo_check = tmp_path / "ps_repo_check.ps1"
        repo_check.write_text(
            f"$projectRoot = '{PROJECT_ROOT}'\r\n"
            f"{block}\r\n"
            "if (-not (Test-FrontendDistValid -DistDir (Join-Path $projectRoot 'frontend\\dist'))) { exit 1 }\r\n",
            encoding="utf-8",
        )
        p_repo = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(repo_check)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert p_repo.returncode == 0, p_repo.stdout + p_repo.stderr

    def test_legacy_frontend_dist_untracked_ignored_and_local_bundle_intact(self):
        tracked = subprocess.run(
            ["git", "ls-files", "frontend/dist"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert tracked.stdout.strip() == ""

        ignored = subprocess.run(
            ["git", "check-ignore", "frontend/dist/"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )
        assert ignored.returncode == 0

        dist_dir = PROJECT_ROOT / "frontend" / "dist"
        index_html = (dist_dir / "index.html").read_text(encoding="utf-8")
        refs = re.findall(r'(?:src|href)="(/assets/[^"]+)"', index_html)
        assert len(refs) >= 2
        for ref in refs:
            asset = dist_dir / ref.lstrip("/")
            assert asset.is_file() and asset.stat().st_size > 0
