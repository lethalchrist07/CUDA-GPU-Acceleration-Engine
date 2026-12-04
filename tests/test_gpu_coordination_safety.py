"""
Stage 36: CPU-Mocked Regression Tests for GPU Resource Coordination & Hardware Safety.
Validates lock ordering, TOCTOU elimination, exception/cancellation/startup cleanup,
demo vs standard hardware safeguards, fail-closed telemetry, and CPU-only fallback.
"""
import subprocess
import threading
import time
from unittest.mock import MagicMock, patch

import pytest
import torch
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import reload_settings
from backend.serving import ModelServer, _INFERENCE_LOCK, _SERVING_LOCK
from engine.device.hardware_monitor import HardwareMonitor
from engine.training.job_store import JobStore
from engine.training.orchestrator import TrainingOrchestrator


@pytest.fixture(autouse=True)
def reset_env_and_locks(monkeypatch):
    monkeypatch.delenv("CUDA_ENGINE_DEMO_MODE", raising=False)
    monkeypatch.delenv("CUDA_ENGINE_THERMAL_LIMIT_C", raising=False)
    monkeypatch.delenv("CUDA_ENGINE_MAX_VRAM_RESERVE_MB", raising=False)
    reload_settings()
    yield
    reload_settings()


def _mock_cuda_available(monkeypatch, available=True):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)


class TestGPUCoordination:
    def test_training_vs_inference_and_load_contention(self, monkeypatch):
        """ModelServer.load_model, _execute_generate, and _execute_predict reject when gpu_lock is held."""
        _mock_cuda_available(monkeypatch, True)
        orch = TrainingOrchestrator.get_instance()
        assert orch.gpu_lock.acquire(blocking=False)
        orch.active_gpu_job_id = "job_gpu_busy"
        try:
            with pytest.raises(RuntimeError, match="actively reserved by training job"):
                ModelServer.load_model("ResNet18", device_str="cuda:0")

            with pytest.raises(RuntimeError, match="actively reserved by training job"):
                ModelServer._execute_generate(prompt="hi", device_str="cuda:0")

            with patch("backend.serving._VISION_DEVICE", "cuda:0"):
                with pytest.raises(RuntimeError, match="actively reserved by training job"):
                    ModelServer._execute_predict(sample_index=0)
        finally:
            orch.active_gpu_job_id = None
            orch.gpu_lock.release()

    def test_laboratory_contention_and_fail_closed(self, monkeypatch):
        """POST /api/laboratory/experiments returns 409 on gpu_lock contention and 503 if orchestrator fails."""
        app = create_app()
        client = TestClient(app)
        orch = TrainingOrchestrator.get_instance()

        assert orch.gpu_lock.acquire(blocking=False)
        orch.active_gpu_job_id = "job_lab_conflict"
        try:
            resp = client.post("/api/laboratory/experiments", json={"configurations": ["Config A"]})
            assert resp.status_code == 409
        finally:
            orch.active_gpu_job_id = None
            orch.gpu_lock.release()

        with patch.object(TrainingOrchestrator, "get_instance", side_effect=RuntimeError("db error")):
            resp_err = client.post("/api/laboratory/experiments", json={"configurations": ["Config A"]})
            assert resp_err.status_code == 503

    def test_gpu_guard_releases_lock_on_exception(self, monkeypatch):
        """_gpu_execution_guard releases orch.gpu_lock even when inner code raises."""
        _mock_cuda_available(monkeypatch, True)
        orch = TrainingOrchestrator.get_instance()

        with pytest.raises(ValueError, match="boom"):
            with ModelServer._gpu_execution_guard(torch.device("cuda:0")):
                assert not orch.gpu_lock.acquire(blocking=False)
                raise ValueError("boom")

        # Lock must be released now
        assert orch.gpu_lock.acquire(blocking=False)
        orch.gpu_lock.release()

    def test_orchestrator_worker_startup_failure_cleans_lock(self, monkeypatch, tmp_path):
        """If Thread.start() fails in _scheduler_loop, gpu_lock is released and active_gpu_job_id cleared."""
        orch = TrainingOrchestrator(
            job_store=JobStore(db_path=tmp_path / "jobs.db"),
            checkpoints_base_dir=tmp_path / "ckpts",
        )
        orch.shutdown()
        try:
            job_id = orch.submit_job("cifar10_mlp", "GPU_NATIVE", epochs=1)["job_id"]

            def stop_after_one():
                time.sleep(0.05)
                orch.is_running = False

            orch.is_running = True
            stopper = threading.Thread(target=stop_after_one)
            stopper.start()

            with patch("threading.Thread.start", side_effect=RuntimeError("thread spawn failed")):
                orch._scheduler_loop()
            stopper.join(timeout=2)

            assert orch.active_gpu_job_id is None
            assert orch.gpu_lock.acquire(blocking=False)
            orch.gpu_lock.release()
            job = orch.job_store.get_job(job_id)
            assert job["status"] == "FAILED"
        finally:
            orch.shutdown()

    def test_orchestrator_early_cancellation_releases_lock_on_db_error(self, tmp_path):
        """Early-exit cancellation in _run_job_worker releases gpu_lock even if cancel_job raises."""
        orch = TrainingOrchestrator(
            job_store=JobStore(db_path=tmp_path / "jobs.db"),
            checkpoints_base_dir=tmp_path / "ckpts",
        )
        orch.shutdown()
        try:
            job_id = orch.submit_job("cifar10_mlp", "GPU_NATIVE", epochs=1)["job_id"]
            with orch.active_jobs_lock:
                orch.active_jobs[job_id]["cancel_event"].set()

            orch.gpu_lock.acquire()
            orch.active_gpu_job_id = job_id

            with patch.object(orch.job_store, "cancel_job", side_effect=RuntimeError("db failure")):
                with pytest.raises(RuntimeError, match="db failure"):
                    orch._run_job_worker(job_id, is_gpu_job=True)

            assert orch.active_gpu_job_id is None
            assert orch.gpu_lock.acquire(blocking=False)
            orch.gpu_lock.release()
        finally:
            orch.shutdown()

    def test_demo_predict_none_does_not_self_429(self, monkeypatch):
        """Demo non-owner predict(sample_index=None) no longer self-rejects with HTTP 429."""
        monkeypatch.setenv("CUDA_ENGINE_DEMO_MODE", "1")
        reload_settings()
        _mock_cuda_available(monkeypatch, False)

        fake_result = {"status": "success", "predicted_class": "cat"}
        with patch.object(ModelServer, "_execute_predict_guarded", return_value=fake_result) as mock_exec:
            res = ModelServer.predict(sample_index=None, tensor_data=None, is_owner=False)
            assert res == fake_result
            mock_exec.assert_called_once()

    def test_owner_and_public_demo_serialize_via_serving_lock(self, monkeypatch):
        """Public demo and owner inference both acquire _SERVING_LOCK and cannot overlap."""
        monkeypatch.setenv("CUDA_ENGINE_DEMO_MODE", "1")
        reload_settings()
        _mock_cuda_available(monkeypatch, False)

        active_count = 0
        max_concurrent = 0
        count_lock = threading.Lock()

        def slow_exec(*args, **kwargs):
            nonlocal active_count, max_concurrent
            with count_lock:
                active_count += 1
                max_concurrent = max(max_concurrent, active_count)
            time.sleep(0.05)
            with count_lock:
                active_count -= 1
            return {"status": "success"}

        with patch.object(ModelServer, "_execute_generate_guarded", side_effect=slow_exec):
            t_pub = threading.Thread(target=lambda: ModelServer.generate("hi", is_owner=False))
            t_own = threading.Thread(target=lambda: ModelServer.generate("hi", is_owner=True))
            t_pub.start()
            t_own.start()
            t_pub.join(timeout=5)
            t_own.join(timeout=5)

        assert max_concurrent == 1


class TestHardwareSafety:
    def test_thermal_and_vram_telemetry_failure_fail_closed(self, monkeypatch):
        """Both thermal and physical VRAM telemetry failures fail closed with HTTP 503."""
        _mock_cuda_available(monkeypatch, True)

        # VRAM mem_get_info failure -> 503
        with patch.object(torch.cuda, "mem_get_info", side_effect=RuntimeError("cuda error")), \
             patch.object(ModelServer, "_get_gpu_temperature", return_value=50.0):
            with pytest.raises(HTTPException) as exc:
                ModelServer._enforce_hardware_safeguards(torch.device("cuda:0"))
            assert exc.value.status_code == 503

        # Thermal failure -> 503
        with patch.object(torch.cuda, "mem_get_info", return_value=(4000 * 1024 * 1024, 6000 * 1024 * 1024)), \
             patch.object(ModelServer, "_get_gpu_temperature", return_value=None):
            with pytest.raises(HTTPException) as exc2:
                ModelServer._enforce_hardware_safeguards(torch.device("cuda:0"))
            assert exc2.value.status_code == 503

        # HardwareMonitor fail-closed checks
        mon = HardwareMonitor(log_file=None)
        with patch.object(mon, "get_telemetry", return_value={"temperature_c": None}):
            ok_t, msg_t = mon.check_thermal_safety(fail_closed=True)
            assert not ok_t
            assert "unavailable" in msg_t.lower()

        with patch.object(torch.cuda, "mem_get_info", side_effect=RuntimeError("nvml err")):
            ok_v, msg_v = mon.check_vram_safety(fail_closed=True)
            assert not ok_v
            assert "unavailable" in msg_v.lower()

    def test_demo_vs_standard_threshold_selection(self, monkeypatch):
        """Demo mode enforces 75C/1024MB; standard mode enforces 82C/2000MB."""
        _mock_cuda_available(monkeypatch, True)

        # Standard mode: 78C + 1500MB free -> thermal OK (<82C), VRAM FAILS (<2000MB)
        monkeypatch.setenv("CUDA_ENGINE_DEMO_MODE", "0")
        reload_settings()
        with patch.object(torch.cuda, "mem_get_info", return_value=(1500 * 1024 * 1024, 6000 * 1024 * 1024)), \
             patch.object(ModelServer, "_get_gpu_temperature", return_value=78.0):
            with pytest.raises(HTTPException) as exc_std:
                ModelServer._enforce_hardware_safeguards(torch.device("cuda:0"))
            assert exc_std.value.status_code == 503
            assert "2000 MB" in exc_std.value.detail

        # Standard mode: 78C + 2500MB free -> PASS
        with patch.object(torch.cuda, "mem_get_info", return_value=(2500 * 1024 * 1024, 6000 * 1024 * 1024)), \
             patch.object(ModelServer, "_get_gpu_temperature", return_value=78.0):
            ModelServer._enforce_hardware_safeguards(torch.device("cuda:0"))

        # Demo mode: 78C + 2500MB free -> thermal FAILS (>=75C)
        monkeypatch.setenv("CUDA_ENGINE_DEMO_MODE", "1")
        reload_settings()
        with patch.object(torch.cuda, "mem_get_info", return_value=(2500 * 1024 * 1024, 6000 * 1024 * 1024)), \
             patch.object(ModelServer, "_get_gpu_temperature", return_value=78.0):
            with pytest.raises(HTTPException) as exc_demo:
                ModelServer._enforce_hardware_safeguards(torch.device("cuda:0"))
            assert exc_demo.value.status_code == 503
            assert "75.0" in exc_demo.value.detail

    def test_cpu_only_fallback_bypasses_gpu_checks(self, monkeypatch):
        """When CUDA is unavailable, guards and HardwareMonitor checks safely pass."""
        _mock_cuda_available(monkeypatch, False)
        ModelServer._enforce_hardware_safeguards(torch.device("cpu"))
        ModelServer._enforce_hardware_safeguards(torch.device("cuda:0"))

        mon = HardwareMonitor(log_file=None)
        assert mon.check_thermal_safety(fail_closed=True) == (True, None)
        assert mon.check_vram_safety(fail_closed=True) == (True, None)

    def test_laboratory_nvidia_smi_timeout_and_mem_get_info(self, monkeypatch):
        """Laboratory /gpu-monitoring uses timeout on nvidia-smi and mem_get_info for physical VRAM."""
        _mock_cuda_available(monkeypatch, True)
        app = create_app()
        client = TestClient(app)

        mock_props = MagicMock(total_memory=6144 * 1024 * 1024, multi_processor_count=20)
        with patch.object(torch.cuda, "get_device_name", return_value="Mock RTX 3050"), \
             patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)), \
             patch.object(torch.cuda, "get_device_properties", return_value=mock_props), \
             patch.object(torch.cuda, "memory_allocated", return_value=100 * 1024 * 1024), \
             patch.object(torch.cuda, "memory_reserved", return_value=200 * 1024 * 1024), \
             patch.object(torch.cuda, "mem_get_info", return_value=(3500 * 1024 * 1024, 6144 * 1024 * 1024)), \
             patch("subprocess.check_output", side_effect=subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=3)) as mock_sub:
            resp = client.get("/api/laboratory/gpu-monitoring")
            assert resp.status_code == 200
            data = resp.json()
            assert data["vram_free_mb"] == 3500.0
            assert data["can_launch_experiment"] is False
            assert mock_sub.call_args.kwargs.get("timeout") == 3
