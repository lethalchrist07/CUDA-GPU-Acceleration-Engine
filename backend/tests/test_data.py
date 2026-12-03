import json
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.data import ArtifactStore, collect_hardware, read_json

ROOT = Path(__file__).resolve().parents[2]


def test_actual_phase2_results_and_manifest():
    store = ArtifactStore(ROOT)
    result = store.benchmarks()
    assert result["status"] == "available"
    assert result["source"]["provenance"] == "phase2_hash_verified"
    assert len(result["rows"]) == 12
    assert all(row["verified"] for row in result["rows"])
    assert store.verification()["manifest_status"] == "matched"


def test_actual_historical_experiments_remain_labeled_unverified():
    store = ArtifactStore(ROOT)
    for kind, count in [("training", 3), ("inference", 6)]:
        result = store.experiments(kind)
        assert len(result["rows"]) == count
        assert result["source"]["provenance"] == "historical_unverified"
    assert "do not independently prove GPU offload" in store.experiments("inference")["warnings"][1]


def test_missing_files_are_unavailable_not_fake_measurements(tmp_path):
    store = ArtifactStore(tmp_path)
    for result in [store.benchmarks(), store.experiments("training"), store.experiments("inference")]:
        assert result["status"] == "unavailable"
        assert result["rows"] == []
        assert result["source"] is None
    assert store.overview()["status"] == "degraded"
    assert store.verification()["manifest_status"] == "unavailable"


@pytest.mark.parametrize("text", ['{"benchmarks": NaN}', '{"benchmarks": Infinity}', '[]', '{broken'])
def test_bad_json_is_rejected(tmp_path, text):
    path = tmp_path / "invalid.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        read_json(path)


def test_nonpositive_timing_rejected(tmp_path):
    directory = tmp_path / "results"
    directory.mkdir()
    (directory / "benchmark_results.json").write_text(json.dumps({"benchmarks": [
        {"cpu_time_ms": 1, "gpu_kernel_ms": 0, "gpu_end_to_end_ms": 2, "verified": True}
    ]}), encoding="utf-8")
    assert ArtifactStore(tmp_path).benchmarks()["status"] == "unavailable"


def test_manifest_mismatch_is_visible(tmp_path):
    directory = tmp_path / "results/phase2_verification_test"
    (directory / "final_run").mkdir(parents=True)
    original = ROOT / "results/phase2_verification_20261016/final_run/benchmark_results.json"
    path = directory / "final_run/benchmark_results.json"
    path.write_bytes(original.read_bytes())
    (directory / "manifest.json").write_text(json.dumps({
        path.relative_to(tmp_path).as_posix(): {"sha256": "incorrect"}
    }), encoding="utf-8")
    store = ArtifactStore(tmp_path)
    assert store.benchmarks()["source"]["provenance"] == "hash_mismatch"
    assert store.verification()["manifest_status"] == "mismatch"


def test_artifact_paths_are_allowlisted_and_confined():
    store = ArtifactStore(ROOT)
    paths = store.artifact_paths()
    assert "benchmark-json" in paths
    assert all(path.resolve().is_relative_to(ROOT) for path in paths.values())
    assert "../requirements.txt" not in paths
    with pytest.raises(ValueError):
        store._inside_root(ROOT.parent / "outside.txt")


def test_telemetry_unavailable_does_not_report_zero_performance():
    with patch("backend.data.shutil.which", return_value=None):
        result = collect_hardware()
    assert result["status"] == "unavailable"
    assert result["gpus"] == []


def test_nvidia_unavailable_metric_remains_null():
    # Explicit parser fixture, never returned by the real dashboard API.
    from subprocess import CompletedProcess
    output = "0, Test GPU, test-uuid, 1.0, 6144, 10, 6000, 0, 45, 11.2, [N/A]\n"
    with patch("backend.data.shutil.which", return_value="nvidia-smi"), patch(
        "backend.data.subprocess.run", return_value=CompletedProcess([], 0, output, "")
    ):
        result = collect_hardware()
    assert result["gpus"][0]["power_limit_w"] is None
    assert result["gpus"][0]["utilization_percent"] == 0
    assert result["gpus"][0]["memory_total_mib"] == 6144


def _build_phase2_tree(
    tmp_path: Path,
    *,
    omit_excluded_binaries: bool = False,
    use_source_lf: bool = False,
    legacy_mode: bool = False,
) -> tuple[Path, dict[str, dict]]:
    """Copy the Phase 2 manifest and files into tmp_path."""
    import hashlib
    src_dir = ROOT / "results/phase2_verification_20261016"
    dst_dir = tmp_path / "results/phase2_verification_20261016"
    (dst_dir / "final_run").mkdir(parents=True)

    orig_manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    new_manifest: dict[str, dict] = {}
    if not legacy_mode and "_manifest_meta" in orig_manifest:
        new_manifest["_manifest_meta"] = dict(orig_manifest["_manifest_meta"])

    for rel, info in orig_manifest.items():
        if rel == "_manifest_meta":
            continue
        is_excluded_exe = rel in ArtifactStore.SOURCE_EXCLUDED_BINARY_ARTIFACTS
        if omit_excluded_binaries and is_excluded_exe:
            new_manifest[rel] = dict(info)
            continue
        src_file = ROOT / rel
        dst_file = tmp_path / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        raw_payload = src_file.read_bytes()
        lf_payload = raw_payload.replace(b"\r\n", b"\n")
        payload = lf_payload if (use_source_lf and not is_excluded_exe) else raw_payload
        dst_file.write_bytes(payload)
        entry = {
            "sha256": info["sha256"] if (use_source_lf and not is_excluded_exe) else hashlib.sha256(raw_payload).hexdigest(),
            "bytes": info["bytes"] if (use_source_lf and not is_excluded_exe) else len(raw_payload),
        }
        if not legacy_mode and not is_excluded_exe:
            entry["source_sha256"] = info.get("source_sha256", hashlib.sha256(lf_payload).hexdigest())
            entry["source_bytes"] = info.get("source_bytes", len(lf_payload))
        new_manifest[rel] = entry

    (dst_dir / "manifest.json").write_text(json.dumps(new_manifest), encoding="utf-8")
    return dst_dir, new_manifest


def test_source_only_verification_when_three_designated_binaries_absent(tmp_path):
    _build_phase2_tree(tmp_path, omit_excluded_binaries=True)
    ver = ArtifactStore(tmp_path).verification()
    assert ver["status"] == "available"
    assert ver["manifest_status"] == "source_only_matched"
    assert ver["distributed_count"] == 14
    assert ver["matched_count"] == 14
    assert ver["mismatch_count"] == 0
    assert ver["not_distributed_count"] == 3
    by_path = {c["path"]: c for c in ver["checks"]}
    for rel in ArtifactStore.SOURCE_EXCLUDED_BINARY_ARTIFACTS:
        assert by_path[rel]["status"] == "not_distributed"
        assert by_path[rel]["actual_sha256"] is None


def test_source_only_missing_included_artifact_reports_mismatch(tmp_path):
    _build_phase2_tree(tmp_path, omit_excluded_binaries=True)
    (tmp_path / "src/matmul.cu").unlink()
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    assert ver["mismatch_count"] == 1
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["src/matmul.cu"]["status"] == "mismatch"


def test_source_only_corrupted_included_artifact_reports_mismatch(tmp_path):
    _build_phase2_tree(tmp_path, omit_excluded_binaries=True)
    (tmp_path / "src/matmul.cu").write_text("// tampered\n", encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    assert ver["mismatch_count"] == 1
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["src/matmul.cu"]["status"] == "mismatch"


def test_corrupted_excluded_binary_still_reports_mismatch(tmp_path):
    _build_phase2_tree(tmp_path, omit_excluded_binaries=True)
    corrupt_exe = tmp_path / "bin/benchmark_suite.exe"
    corrupt_exe.parent.mkdir(parents=True, exist_ok=True)
    corrupt_exe.write_bytes(b"MZ-corrupt")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["bin/benchmark_suite.exe"]["status"] == "mismatch"


def test_byte_count_mismatch_on_distributed_file_fails_verification(tmp_path):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True)
    manifest["src/matmul.cu"]["bytes"] = manifest["src/matmul.cu"]["bytes"] + 1
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["src/matmul.cu"]["status"] == "mismatch"


@pytest.mark.parametrize("bad_bytes", [None, -1, True, False, "13419", 13419.5])
def test_invalid_or_missing_byte_count_in_updated_manifest_fails(tmp_path, bad_bytes):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True)
    if bad_bytes is None:
        del manifest["src/matmul.cu"]["bytes"]
    else:
        manifest["src/matmul.cu"]["bytes"] = bad_bytes
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["src/matmul.cu"]["status"] == "mismatch"


def test_invalid_byte_count_on_absent_excluded_exe_fails_safely(tmp_path):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True)
    del manifest["bin/benchmark_suite.exe"]["bytes"]
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["bin/benchmark_suite.exe"]["status"] == "mismatch"
    assert by_path["bin/benchmark_regression.exe"]["status"] == "not_distributed"


def test_legacy_manifest_without_bytes_retains_compatibility(tmp_path):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True, legacy_mode=True)
    del manifest["src/matmul.cu"]["bytes"]
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "source_only_matched"


def test_incorrect_source_byte_count_fails_verification(tmp_path):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True, use_source_lf=True)
    manifest["src/matmul.cu"]["source_bytes"] = manifest["src/matmul.cu"]["source_bytes"] + 1
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["src/matmul.cu"]["status"] == "mismatch"


@pytest.mark.parametrize("bad_source_bytes", [None, -1, True, False, "13113", 13113.5])
def test_invalid_or_missing_source_byte_count_fails(tmp_path, bad_source_bytes):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True, use_source_lf=True)
    if bad_source_bytes is None:
        del manifest["src/matmul.cu"]["source_bytes"]
    else:
        manifest["src/matmul.cu"]["source_bytes"] = bad_source_bytes
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["src/matmul.cu"]["status"] == "mismatch"


def test_cross_pair_hash_and_bytes_mix_rejected(tmp_path):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True, use_source_lf=True)
    # Swap source_bytes to historical bytes so LF file has matching source_sha256 but mismatched source_bytes
    manifest["src/matmul.cu"]["source_bytes"] = manifest["src/matmul.cu"]["bytes"]
    manifest["src/matmul.cu"]["bytes"] = 999999
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["src/matmul.cu"]["status"] == "mismatch"


def test_unrelated_missing_executable_reports_mismatch(tmp_path):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True)
    manifest["bin/gpu_check.exe"] = {"sha256": "0" * 64, "bytes": 123}
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["bin/gpu_check.exe"]["status"] == "mismatch"


def test_source_only_committed_lf_bytes_match_source_sha256(tmp_path):
    _build_phase2_tree(tmp_path, omit_excluded_binaries=True, use_source_lf=True)
    store = ArtifactStore(tmp_path)
    ver = store.verification()
    assert ver["status"] == "available"
    assert ver["manifest_status"] == "source_only_matched"
    assert ver["distributed_count"] == 14
    assert ver["matched_count"] == 14
    assert ver["mismatch_count"] == 0
    assert ver["not_distributed_count"] == 3
    bench = store.benchmarks()
    assert bench["source"]["provenance"] == "phase2_hash_verified"


def test_source_only_lf_one_byte_edit_fails_both_hashes(tmp_path):
    _build_phase2_tree(tmp_path, omit_excluded_binaries=True, use_source_lf=True)
    target = tmp_path / "src/matmul.cu"
    data = bytearray(target.read_bytes())
    data[0] = ord(" ") if data[0] != ord(" ") else ord("/")
    target.write_bytes(bytes(data))
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["src/matmul.cu"]["status"] == "mismatch"


def test_malformed_source_sha256_fails_safely(tmp_path):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True, use_source_lf=True)
    manifest["src/matmul.cu"]["source_sha256"] = "not-a-valid-sha256"
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["src/matmul.cu"]["status"] == "mismatch"


def test_missing_source_sha256_in_updated_manifest_fails_safely(tmp_path):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True, use_source_lf=True)
    del manifest["src/matmul.cu"]["source_sha256"]
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["src/matmul.cu"]["status"] == "mismatch"


def test_legacy_manifest_without_meta_retains_strict_sha256(tmp_path):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True, legacy_mode=True)
    assert "_manifest_meta" not in manifest
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "source_only_matched"
    # Even if source_sha256 is injected without _manifest_meta, legacy mode rejects LF mismatch
    lf_bytes = (tmp_path / "src/matmul.cu").read_bytes().replace(b"\r\n", b"\n")
    (tmp_path / "src/matmul.cu").write_bytes(lf_bytes)
    import hashlib
    manifest["src/matmul.cu"]["source_sha256"] = hashlib.sha256(lf_bytes).hexdigest()
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver_after = ArtifactStore(tmp_path).verification()
    assert ver_after["manifest_status"] == "mismatch"


def test_excluded_executable_with_source_sha256_rejected(tmp_path):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=False)
    manifest["bin/benchmark_suite.exe"]["source_sha256"] = manifest["bin/benchmark_suite.exe"]["sha256"]
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["bin/benchmark_suite.exe"]["status"] == "mismatch"


def test_byte_count_mismatch_on_distributed_file_fails_verification(tmp_path):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True)
    manifest["src/matmul.cu"]["bytes"] = manifest["src/matmul.cu"]["bytes"] + 1
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["src/matmul.cu"]["status"] == "mismatch"


@pytest.mark.parametrize("bad_bytes", [None, -1, True, False, "13419", 13419.5])
def test_invalid_or_missing_byte_count_in_updated_manifest_fails(tmp_path, bad_bytes):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True)
    if bad_bytes is None:
        del manifest["src/matmul.cu"]["bytes"]
    else:
        manifest["src/matmul.cu"]["bytes"] = bad_bytes
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["src/matmul.cu"]["status"] == "mismatch"


def test_invalid_byte_count_on_absent_excluded_exe_fails_safely(tmp_path):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True)
    del manifest["bin/benchmark_suite.exe"]["bytes"]
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["bin/benchmark_suite.exe"]["status"] == "mismatch"
    assert by_path["bin/benchmark_regression.exe"]["status"] == "not_distributed"


def test_legacy_manifest_without_bytes_retains_compatibility(tmp_path):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True, legacy_mode=True)
    del manifest["src/matmul.cu"]["bytes"]
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "source_only_matched"


def test_incorrect_source_byte_count_fails_verification(tmp_path):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True, use_source_lf=True)
    manifest["src/matmul.cu"]["source_bytes"] = manifest["src/matmul.cu"]["source_bytes"] + 1
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["src/matmul.cu"]["status"] == "mismatch"


@pytest.mark.parametrize("bad_source_bytes", [None, -1, True, False, "13113", 13113.5])
def test_invalid_or_missing_source_byte_count_fails(tmp_path, bad_source_bytes):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True, use_source_lf=True)
    if bad_source_bytes is None:
        del manifest["src/matmul.cu"]["source_bytes"]
    else:
        manifest["src/matmul.cu"]["source_bytes"] = bad_source_bytes
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["src/matmul.cu"]["status"] == "mismatch"


def test_cross_pair_hash_and_bytes_mix_rejected(tmp_path):
    dst_dir, manifest = _build_phase2_tree(tmp_path, omit_excluded_binaries=True, use_source_lf=True)
    # Swap source_bytes to historical bytes so LF file has matching source_sha256 but mismatched source_bytes
    manifest["src/matmul.cu"]["source_bytes"] = manifest["src/matmul.cu"]["bytes"]
    manifest["src/matmul.cu"]["bytes"] = 999999
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ver = ArtifactStore(tmp_path).verification()
    assert ver["manifest_status"] == "mismatch"
    by_path = {c["path"]: c for c in ver["checks"]}
    assert by_path["src/matmul.cu"]["status"] == "mismatch"
