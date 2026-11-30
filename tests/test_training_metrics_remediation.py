"""
NEXORA — Regression Tests for Checkpoint Inspector Metric Labelling & Transformer Token Budget
All tests run strictly on CPU with synthetic/mocked data (no GPU, no checkpoint overwrites).
"""
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from torch.utils.data import DataLoader, TensorDataset

from backend.app import app
from engine.transformer.trainer import TransformerTrainer, TransformerTrainingConfig


class _TinyDummyTransformer(nn.Module):
    """Minimal CPU-only causal LM mock for deterministic trainer step-budget verification."""

    def __init__(self, vocab_size: int = 32, hidden_dim: int = 16):
        super().__init__()
        self.config = SimpleNamespace(to_dict=lambda: {"vocab_size": vocab_size, "hidden_dim": hidden_dim})
        self.emb = nn.Embedding(vocab_size, hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size)

    def count_parameters(self):
        return {"total_parameters": sum(p.numel() for p in self.parameters())}

    def forward(self, x, targets=None):
        logits = self.head(self.emb(x))
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


class TestCheckpointInspectorMetricLabelling:
    """Fix 1: Verify explicit metric_label and val_perplexity metadata in checkpoint API & UI."""

    @pytest.mark.parametrize(
        "model_name,stored_acc,expected_ppl",
        [
            ("transformer_50m", 129.11, 129.11),
            ("transformer_100m", 129.98, 129.98),
        ],
    )
    def test_transformer_checkpoint_metadata_exposes_val_perplexity(
        self, model_name: str, stored_acc: float, expected_ppl: float
    ):
        """
        Transformer checkpoints whose job_id and checkpoint_path do NOT contain 'transformer'
        must still return model_name, metric_label='Val Perplexity', and val_perplexity.
        """
        job_id = "job_20261130_120000_abcdef"
        mock_job = {
            "job_id": job_id,
            "model_name": model_name,
            "backend": "CPU_NATIVE",
            "status": "COMPLETED",
        }
        mock_ckpts = [
            {
                "id": 1,
                "job_id": job_id,
                "epoch": 1,
                "accuracy": stored_acc,
                "checkpoint_path": f"C:\\checkpoints\\training_jobs\\{job_id}\\best_model.pt",
                "size_bytes": 1031627090,
                "sha256": "a" * 64,
                "created_at": "2026-11-30T00:00:00+00:00",
            }
        ]

        client = TestClient(app)
        with patch("backend.routes.training.TrainingOrchestrator.get_instance") as mock_get_orch, \
             patch("backend.config.get_settings") as mock_settings:
            mock_settings.return_value.demo_mode = False
            orch = mock_get_orch.return_value
            orch.get_job.return_value = mock_job
            orch.get_job_checkpoints.return_value = mock_ckpts

            resp = client.get(f"/api/training/jobs/{job_id}/checkpoints")

        assert resp.status_code == 200
        data = resp.json()
        assert data["model_name"] == model_name
        assert len(data["checkpoints"]) == 1
        ckpt = data["checkpoints"][0]
        assert ckpt["model_name"] == model_name
        assert ckpt["metric_label"] == "Val Perplexity"
        assert ckpt["val_perplexity"] == pytest.approx(expected_ppl)

    def test_vision_checkpoint_metadata_preserves_accuracy_label(self):
        """Vision models (e.g. resnet18) must preserve metric_label='Accuracy' and null val_perplexity."""
        job_id = "job_20261130_120500_112233"
        mock_job = {
            "job_id": job_id,
            "model_name": "resnet18",
            "backend": "GPU_NATIVE",
            "status": "COMPLETED",
        }
        mock_ckpts = [
            {
                "id": 2,
                "job_id": job_id,
                "epoch": 3,
                "accuracy": 85.25,
                "checkpoint_path": f"C:\\checkpoints\\training_jobs\\{job_id}\\best_model.pt",
                "size_bytes": 44700000,
                "sha256": "b" * 64,
                "created_at": "2026-11-30T00:05:00+00:00",
            }
        ]

        client = TestClient(app)
        with patch("backend.routes.training.TrainingOrchestrator.get_instance") as mock_get_orch, \
             patch("backend.config.get_settings") as mock_settings:
            mock_settings.return_value.demo_mode = False
            orch = mock_get_orch.return_value
            orch.get_job.return_value = mock_job
            orch.get_job_checkpoints.return_value = mock_ckpts

            resp = client.get(f"/api/training/jobs/{job_id}/checkpoints")

        assert resp.status_code == 200
        data = resp.json()
        assert data["model_name"] == "resnet18"
        ckpt = data["checkpoints"][0]
        assert ckpt["metric_label"] == "Accuracy"
        assert ckpt["val_perplexity"] is None
        assert ckpt["accuracy"] == pytest.approx(85.25)

    def test_checkpoint_inspector_frontend_uses_explicit_metadata(self):
        """Ensure CheckpointInspector.tsx no longer relies on brittle path/jobId substring heuristics."""
        inspector_path = Path("frontend/src/components/training/CheckpointInspector.tsx")
        src = inspector_path.read_text(encoding="utf-8")

        assert "ckpt.checkpoint_path.includes('transformer')" not in src
        assert "jobId.includes('transformer')" not in src
        assert "ckpt.metric_label === 'Val Perplexity'" in src
        assert "ckpt.val_perplexity" in src
        assert "Accuracy: ${ckpt.accuracy.toFixed(2)}%" in src


class TestTransformerTokenBudget:
    """Fix 2: Verify total_tokens_budget remains consistent across partial accumulation batches."""

    def test_final_partial_accumulation_token_budget_matches_processed_tokens(self):
        """
        With 15 microbatches, batch_size=2, seq_len=128, accum=2, epochs=1, max_steps=15:
        - Total optimizer steps = 8
        - Total processed tokens = 15 * 2 * 128 = 3840
        - Final total_tokens_budget must equal 3840 (never drop to 2048 on final partial batch).
        """
        num_samples = 30  # 30 / batch_size 2 = 15 microbatches
        seq_len = 128
        batch_size = 2
        x_data = torch.randint(0, 32, (num_samples, seq_len))
        y_data = torch.randint(0, 32, (num_samples, seq_len))
        loader = DataLoader(TensorDataset(x_data, y_data), batch_size=batch_size, shuffle=False)

        assert len(loader) == 15

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = TransformerTrainingConfig(
                epochs=1,
                gradient_accumulation_steps=2,
                mixed_precision=False,
                device="cpu",
                eval_interval_steps=100,
                checkpoint_interval_steps=0,
                warmup_steps=2,
            )
            model = _TinyDummyTransformer()
            trainer = TransformerTrainer(
                model=model,
                train_loader=loader,
                val_loader=None,
                config=cfg,
                checkpoint_dir=tmpdir,
            )
            results = trainer.fit(epochs=1, max_steps=15)

        assert results["global_steps"] == 8
        assert results["microbatches_processed"] == 15
        assert results["total_tokens_processed"] == 3840
        assert len(results["step_records"]) == 8
        for rec in results["step_records"]:
            assert rec["total_tokens_budget"] == 3840

    def test_max_steps_cap_computes_exact_capped_token_budget(self):
        """When max_steps < total_dataset_steps, token budget reflects max_steps * accum * batch * seq."""
        num_samples = 30  # 15 microbatches
        seq_len = 128
        batch_size = 2
        x_data = torch.randint(0, 32, (num_samples, seq_len))
        y_data = torch.randint(0, 32, (num_samples, seq_len))
        loader = DataLoader(TensorDataset(x_data, y_data), batch_size=batch_size, shuffle=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = TransformerTrainingConfig(
                epochs=1,
                gradient_accumulation_steps=2,
                mixed_precision=False,
                device="cpu",
                eval_interval_steps=100,
                checkpoint_interval_steps=0,
                warmup_steps=2,
            )
            model = _TinyDummyTransformer()
            trainer = TransformerTrainer(
                model=model,
                train_loader=loader,
                val_loader=None,
                config=cfg,
                checkpoint_dir=tmpdir,
            )
            results = trainer.fit(epochs=1, max_steps=5)

        assert results["global_steps"] == 5
        assert results["total_tokens_processed"] == 2560
        assert results["step_records"][-1]["total_tokens_budget"] == 2560
