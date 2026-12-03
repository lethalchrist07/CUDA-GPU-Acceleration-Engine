from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def client():
    with TestClient(create_app(ROOT)) as test_client:
        yield test_client


@pytest.mark.parametrize("section", ["overview", "benchmarks", "training", "inference", "hardware", "verification"])
def test_six_sections_return_backend_data(client, section):
    response = client.get(f"/api/{section}")
    assert response.status_code == 200
    data = response.json()
    assert data["fetched_at"]
    assert data["status"] in ("available", "unavailable", "degraded")
    if section != "hardware":
        assert data["status"] == "available"


def test_benchmark_api_matches_file_exactly(client):
    import json
    path = ROOT / "results/phase2_verification_20261016/final_run/benchmark_results.json"
    assert client.get("/api/benchmarks").json()["rows"] == json.loads(path.read_text())["benchmarks"]


def test_download_is_exact_artifact(client):
    path = ROOT / "results/phase2_verification_20261016/final_run/benchmark_results.csv"
    response = client.get("/api/artifacts/benchmark-csv")
    assert response.status_code == 200
    assert response.content == path.read_bytes()


def test_invalid_artifact_and_write_request_are_rejected(client):
    assert client.get("/api/artifacts/unknown").status_code == 404
    assert client.get("/api/artifacts/..%2F..%2Frequirements.txt").status_code == 404
    assert client.get("/api/artifacts/invalid*id").status_code == 404
    assert client.get("/api/artifacts/benchmark%20csv").status_code == 404
    assert client.post("/api/benchmarks", json={}).status_code == 405


def test_missing_data_stays_explicitly_unavailable(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/benchmarks").json()["status"] == "unavailable"
        assert client.get("/api/overview").json()["status"] == "degraded"


def test_cors_allows_only_local_frontend(client):
    assert client.get("/api/health", headers={"Origin": "http://127.0.0.1:5173"}).headers[
        "access-control-allow-origin"] == "http://127.0.0.1:5173"
    assert "access-control-allow-origin" not in client.get(
        "/api/health", headers={"Origin": "https://unrelated.example"}).headers


def test_security_headers_present_on_responses(client):
    res = client.get("/api/health")
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "DENY"
    assert res.headers["x-xss-protection"] == "1; mode=block"
    assert res.headers["referrer-policy"] == "strict-origin-when-cross-origin"


def test_verification_api_exposes_source_only_status_and_classifications(tmp_path):
    from backend.tests.test_data import _build_phase2_tree

    _build_phase2_tree(tmp_path, omit_excluded_binaries=True)
    with TestClient(create_app(tmp_path)) as test_client:
        res = test_client.get("/api/verification")
    assert res.status_code == 200
    body = res.json()
    assert body["manifest_status"] == "source_only_matched"
    assert body["distributed_count"] == 14
    assert body["matched_count"] == 14
    assert body["mismatch_count"] == 0
    assert body["not_distributed_count"] == 3
    statuses = {c["path"]: c["status"] for c in body["checks"]}
    assert statuses["bin/benchmark_suite.exe"] == "not_distributed"
    assert statuses["bin/benchmark_regression.exe"] == "not_distributed"
    assert statuses["results/phase2_verification_20261016/original_run/benchmark_suite.exe"] == "not_distributed"
    assert statuses["src/matmul.cu"] == "matched"


def test_verification_and_benchmarks_api_with_committed_lf_source_files(tmp_path):
    from backend.tests.test_data import _build_phase2_tree

    _build_phase2_tree(tmp_path, omit_excluded_binaries=True, use_source_lf=True)
    with TestClient(create_app(tmp_path)) as test_client:
        v_res = test_client.get("/api/verification")
        b_res = test_client.get("/api/benchmarks")
    assert v_res.status_code == 200
    v_body = v_res.json()
    assert v_body["manifest_status"] == "source_only_matched"
    assert v_body["distributed_count"] == 14
    assert v_body["matched_count"] == 14
    assert v_body["mismatch_count"] == 0
    assert v_body["not_distributed_count"] == 3
    assert b_res.status_code == 200
    assert b_res.json()["source"]["provenance"] == "phase2_hash_verified"


def test_verification_api_reflects_byte_count_mismatch(tmp_path):
    import json
    from backend.tests.test_data import _build_phase2_tree

    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True)
    manifest["src/matmul.cu"]["bytes"] = manifest["src/matmul.cu"]["bytes"] + 5
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with TestClient(create_app(tmp_path)) as test_client:
        res = test_client.get("/api/verification")
    assert res.status_code == 200
    body = res.json()
    assert body["manifest_status"] == "mismatch"
    assert body["mismatch_count"] == 1

