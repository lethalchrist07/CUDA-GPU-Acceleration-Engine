"""
Stage 44: Request-Local Transformer KV-Cache Regression Tests.
Validates cached vs uncached logits, greedy generation equivalence, positional offsets,
context-window overflow/re-prefill, attention masks, multi-batch isolation, exception cleanup,
bounded allocation, CPU execution, and conditional CUDA parity.
"""
from unittest.mock import patch

import pytest
import torch

from engine.transformer.config import TransformerConfig
from engine.transformer.model import GPTTransformer


def _make_model(max_seq_len=16, n_layer=2, n_head=2, d_model=16, vocab_size=48, device="cpu", dtype=torch.float32):
    torch.manual_seed(1234)
    cfg = TransformerConfig(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        d_model=d_model,
        n_layer=n_layer,
        n_head=n_head,
        dropout=0.0,
        tie_weights=True,
    )
    model = GPTTransformer(cfg).to(device=device, dtype=dtype)
    model.eval()
    return model


class TestKVCacheCPU:
    def test_cached_vs_uncached_next_token_logits(self):
        """Prefill + incremental single-token decode logits match full-sequence forward."""
        model = _make_model(max_seq_len=16)
        tokens = torch.tensor([[1, 5, 9, 12, 3, 7]], dtype=torch.long)

        with torch.no_grad():
            full_logits, _ = model(tokens, use_cache=False)

            prefill_logits, _, cache = model(tokens[:, :-1], use_cache=True)
            torch.testing.assert_close(prefill_logits, full_logits[:, :-1, :], atol=1e-5, rtol=1e-5)

            step_logits, _, _ = model(tokens[:, -1:], past_kv=cache, use_cache=True)
            torch.testing.assert_close(step_logits, full_logits[:, -1:, :], atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("use_sdpa", [True, False])
    def test_multi_token_chunked_incremental_and_attention_mask(self, use_sdpa):
        """Multi-token chunked past_kv (T_q > 1, past_len > 0) matches full forward for SDPA and manual masks."""
        model = _make_model(max_seq_len=16)
        tokens = torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16]], dtype=torch.long)

        with torch.no_grad():
            full_logits, _ = model(tokens, use_sdpa=use_sdpa)
            _, _, cache = model(tokens[:, :3], use_sdpa=use_sdpa, use_cache=True)
            chunk_logits, _, cache2 = model(tokens[:, 3:], use_sdpa=use_sdpa, past_kv=cache, use_cache=True)

            assert cache2[0][0].size(2) == 8
            torch.testing.assert_close(chunk_logits, full_logits[:, 3:, :], atol=1e-5, rtol=1e-5)

    def test_positional_offset_correctness(self):
        """Passing past_len offsets learned positional embeddings rather than restarting at 0."""
        model = _make_model(max_seq_len=16)
        prompt = torch.tensor([[3, 7, 11]], dtype=torch.long)
        next_tok = torch.tensor([[15]], dtype=torch.long)

        with torch.no_grad():
            _, _, cache = model(prompt, use_cache=True)
            logits_cached, _, _ = model(next_tok, past_kv=cache, use_cache=True)
            logits_full, _ = model(torch.cat([prompt, next_tok], dim=1))
            logits_pos0_wrong, _ = model(next_tok)

            torch.testing.assert_close(logits_cached, logits_full[:, -1:, :], atol=1e-5, rtol=1e-5)
            assert not torch.allclose(logits_cached, logits_pos0_wrong, atol=1e-3)

    def test_greedy_generation_equivalence_and_batch_gt_one(self):
        """Cached greedy generation matches uncached generation for B=1 and B=3."""
        model = _make_model(max_seq_len=24)
        for prompt in [
            torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
            torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.long),
        ]:
            out_uncached = model.generate(prompt.clone(), max_new_tokens=10, temperature=0.0, use_cache=False)
            out_cached = model.generate(prompt.clone(), max_new_tokens=10, temperature=0.0, use_cache=True)
            assert torch.equal(out_cached, out_uncached)

    def test_context_window_overflow_and_reprefill(self):
        """When prompt + max_new_tokens > max_seq_len, cache discards and re-prefills matching uncached output."""
        model = _make_model(max_seq_len=8)
        prompt = torch.tensor([[1, 3, 5, 7, 9, 11]], dtype=torch.long)

        out_uncached = model.generate(prompt.clone(), max_new_tokens=6, temperature=0.0, use_cache=False)
        out_cached = model.generate(prompt.clone(), max_new_tokens=6, temperature=0.0, use_cache=True)
        assert out_cached.shape == (1, 12)
        assert torch.equal(out_cached, out_uncached)

        # Also test prompt already longer than max_seq_len
        long_prompt = torch.arange(1, 13, dtype=torch.long).unsqueeze(0)
        out_long_uncached = model.generate(long_prompt.clone(), max_new_tokens=4, temperature=0.0, use_cache=False)
        out_long_cached = model.generate(long_prompt.clone(), max_new_tokens=4, temperature=0.0, use_cache=True)
        assert torch.equal(out_long_cached, out_long_uncached)

    def test_independent_request_isolation_and_no_model_state(self):
        """Sequential requests have zero cross-request leakage and store no cache on the model."""
        model = _make_model(max_seq_len=16)
        p1 = torch.tensor([[1, 2, 3]], dtype=torch.long)
        p2 = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)

        out1_a = model.generate(p1, max_new_tokens=5, temperature=0.0, use_cache=True)
        _ = model.generate(p2, max_new_tokens=6, temperature=0.0, use_cache=True)
        out1_b = model.generate(p1, max_new_tokens=5, temperature=0.0, use_cache=True)

        assert torch.equal(out1_a, out1_b)
        assert not hasattr(model, "_kv_cache")
        for blk in model.blocks:
            assert not hasattr(blk.attn, "_kv_cache")

    def test_cache_cleanup_after_exception(self):
        """Exception mid-generation leaves model clean and subsequent requests succeed."""
        model = _make_model(max_seq_len=16)
        prompt = torch.tensor([[2, 4, 6]], dtype=torch.long)
        expected = model.generate(prompt.clone(), max_new_tokens=4, temperature=0.0, use_cache=False)

        orig_forward = model.forward
        calls = {"n": 0}

        def failing_forward(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("simulated decode failure")
            return orig_forward(*args, **kwargs)

        with patch.object(model, "forward", side_effect=failing_forward):
            with pytest.raises(RuntimeError, match="simulated decode failure"):
                model.generate(prompt.clone(), max_new_tokens=4, temperature=0.0, use_cache=True)

        actual = model.generate(prompt.clone(), max_new_tokens=4, temperature=0.0, use_cache=True)
        assert torch.equal(actual, expected)

    def test_bounded_cache_and_allocation_failure(self):
        """Cache capacity is bounded by max_seq_len; overflow and allocation failures raise cleanly."""
        model = _make_model(max_seq_len=12)
        allocated_caps = []
        orig_empty = torch.empty

        def spy_empty(size, *args, **kwargs):
            if isinstance(size, tuple) and len(size) == 4:
                allocated_caps.append(size[2])
            return orig_empty(size, *args, **kwargs)

        prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        with patch("torch.empty", side_effect=spy_empty):
            model.generate(prompt, max_new_tokens=3, temperature=0.0, use_cache=True)
        assert allocated_caps and all(c == 7 for c in allocated_caps)

        allocated_caps.clear()
        with patch("torch.empty", side_effect=spy_empty):
            model.generate(prompt, max_new_tokens=20, temperature=0.0, use_cache=True)
        assert allocated_caps and all(c == 12 for c in allocated_caps)

        # Direct preallocated buffer overflow raises ValueError
        with torch.no_grad():
            tiny_buf = [
                (
                    torch.empty((1, 2, 4, 8)),
                    torch.empty((1, 2, 4, 8)),
                )
                for _ in range(2)
            ]
            with pytest.raises(ValueError, match="KV cache capacity exceeded"):
                model(torch.tensor([[1, 2, 3]]), past_kv=tiny_buf, use_cache=True, past_len=2)

        # Simulated allocation OOM propagates cleanly
        with patch("torch.empty", side_effect=RuntimeError("CUDA out of memory")):
            with pytest.raises(RuntimeError, match="out of memory"):
                model.generate(prompt, max_new_tokens=3, temperature=0.0, use_cache=True)

    def test_default_forward_contract_preserved(self):
        """Default forward() without use_cache still returns (logits, loss)."""
        model = _make_model(max_seq_len=16)
        x = torch.randint(0, 48, (2, 6))
        y = torch.randint(0, 48, (2, 6))
        res = model(x, targets=y)
        assert isinstance(res, tuple) and len(res) == 2
        logits, loss = res
        assert logits.shape == (2, 6, 48)
        assert loss is not None and loss.ndim == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU KV-cache parity")
def test_cuda_kv_cache_parity_and_bounded_vram():
    """Limited CUDA parity test verifying cached == uncached greedy generation on GPU."""
    torch.cuda.empty_cache()
    model = _make_model(max_seq_len=32, n_layer=2, n_head=4, d_model=64, device="cuda", dtype=torch.float16)
    prompt = torch.tensor([[1, 4, 7, 10, 13]], dtype=torch.long, device="cuda")

    out_uncached = model.generate(prompt.clone(), max_new_tokens=12, temperature=0.0, use_cache=False)
    out_cached = model.generate(prompt.clone(), max_new_tokens=12, temperature=0.0, use_cache=True)
    assert torch.equal(out_cached, out_uncached)

    # Overflow re-prefill on CUDA
    out_overflow_uncached = model.generate(prompt.clone(), max_new_tokens=32, temperature=0.0, use_cache=False)
    out_overflow_cached = model.generate(prompt.clone(), max_new_tokens=32, temperature=0.0, use_cache=True)
    assert torch.equal(out_overflow_cached, out_overflow_uncached)


def test_cpu_bf16_autocast_kv_cache_parity():
    """CPU BF16 autocast allocates BF16 cache buffers and matches uncached autocast generation."""
    model = _make_model(max_seq_len=24, n_layer=2, n_head=4, d_model=32, device="cpu", dtype=torch.float32)
    prompt = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)

    allocated_dtypes = []
    orig_empty = torch.empty

    def spy_empty(size, *args, **kwargs):
        if isinstance(size, tuple) and len(size) == 4:
            allocated_dtypes.append(kwargs.get("dtype"))
        return orig_empty(size, *args, **kwargs)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_uncached = model.generate(prompt.clone(), max_new_tokens=8, temperature=0.0, use_cache=False)
        with patch("torch.empty", side_effect=spy_empty):
            out_cached = model.generate(prompt.clone(), max_new_tokens=8, temperature=0.0, use_cache=True)

    assert allocated_dtypes and all(dt == torch.bfloat16 for dt in allocated_dtypes)
    assert torch.equal(out_cached, out_uncached)


def test_kv_cache_dtype_mismatch_fails_safely():
    """Explicit mismatched preallocated cache dtype raises a clear ValueError."""
    model = _make_model(max_seq_len=16, n_layer=2, n_head=2, d_model=16)
    bad_buf = [
        (torch.empty((1, 2, 8, 8), dtype=torch.float16), torch.empty((1, 2, 8, 8), dtype=torch.float16))
        for _ in range(2)
    ]
    with torch.no_grad():
        with pytest.raises(ValueError, match="KV cache dtype mismatch"):
            model(torch.tensor([[1, 2]]), past_kv=bad_buf, use_cache=True, past_len=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU autocast KV-cache tests")
@pytest.mark.parametrize("autocast_dtype", [torch.float16, torch.bfloat16])
def test_cuda_autocast_kv_cache_parity(autocast_dtype):
    """FP16 and BF16 CUDA autocast KV-cache matches uncached autocast logits and greedy generation."""
    if autocast_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 not supported on this CUDA device")

    torch.cuda.empty_cache()
    model = _make_model(max_seq_len=24, n_layer=2, n_head=4, d_model=64, device="cuda", dtype=torch.float32)
    prompt = torch.tensor([[1, 4, 7, 10, 13]], dtype=torch.long, device="cuda")

    allocated_dtypes = []
    orig_empty = torch.empty

    def spy_empty(size, *args, **kwargs):
        if isinstance(size, tuple) and len(size) == 4:
            allocated_dtypes.append(kwargs.get("dtype"))
        return orig_empty(size, *args, **kwargs)

    with torch.amp.autocast("cuda", dtype=autocast_dtype):
        out_uncached = model.generate(prompt.clone(), max_new_tokens=10, temperature=0.0, use_cache=False)
        with patch("torch.empty", side_effect=spy_empty):
            out_cached = model.generate(prompt.clone(), max_new_tokens=10, temperature=0.0, use_cache=True)

    assert allocated_dtypes and all(dt == autocast_dtype for dt in allocated_dtypes)
    assert torch.equal(out_cached, out_uncached)
