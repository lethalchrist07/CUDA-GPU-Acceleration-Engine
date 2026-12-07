> [!NOTE]
> **Historical Status Clarification (2026-12-07):** The text below preserves the pre-Stage-1/Stage-2 blocked preflight snapshot (`Stage 0`) as originally recorded. All custom CUDA kernels, FP16 WMMA Tensor Core kernels (`4.854 TFLOPS` peak at `1024×1024` in `PHASE10_STAGE2_MILESTONE2_REPORT.md`), PyTorch autograd backward operations (`PHASE10_STAGE2_MILESTONE3_REPORT.md`), and clean-clone native build verification (`is_native=True`, `is_fallback=False`, `11/11` `TestMatmulAutograd` passing) were subsequently implemented and verified.

# Phase 10 kernel benchmarks

Status: NOT STARTED; Phase 10 is BLOCKED at Stage 0. No custom kernel performance
or speedup measurements exist. Required fused bias/ReLU, reductions, LayerNorm,
RMSNorm, tiled GEMM/experimental WMMA, and fused Conv2D remain unimplemented.

The existing native regression executable passed. It is a correctness check of
historical kernels, not a Phase 10 performance benchmark. No JSON/CSV performance
dataset has been generated. No numerical parity or gradient results are claimed.

Environment, executed commands, test totals/skips, hardware constraints and
reproduction instructions are in [the implementation report](PHASE10_IMPLEMENTATION_REPORT.md).
Raw environment/preservation data is under `results/phase10/audit/`.
After the gate is resolved, validate each operation before collecting warm-up and
synchronized latency distributions against matched precision/shape references.
Kernel-only and end-to-end results must remain separate.
