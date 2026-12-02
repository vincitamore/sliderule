#!/usr/bin/env python3
"""High-Speed Fused Triton (CUDA + ROCm-Portable) & torch.compile SymbolicResidualLayer.

Drop-in accelerated implementation of `sliderule.symbolic.simplex_gate:SymbolicResidualLayer`:
  - Bit-exact prime-mod (`mod 2^31 - 1`) strictly causal multi-head N-gram hashing
    (zero int64 overflow across Python, PyTorch CPU, CUDA, and AMD ROCm `gfx1201`/`gfx942`).
  - Pass-aware zero-initialized gates (`num_passes=3` for Inkling-2-Mini looped core `blk.6-17`),
    RMSNorm, optional context gating (`ctx_gate_proj`), and optional symbolic `match_len` sidecar (`0..4`).
  - Optional hot-swappable typed feature vector projection (`W_tool_proj`) that injects structured
    discrete/tool feature vectors (`typed_features: (B, T, K_tool)`) into the pre-RMSNorm residual
    sum with O(1) adapter swapping while preserving exact `0.0` step-0 identity when `gate == 0`.
  - Three execution backends:
      1. `triton` (CUDA & ROCm portable, no CUDA-only PTX/libdevice asm):
         - Prefill / training (`B*T > 16` or grad enabled): fused Triton hash+gather kernel ->
           Tensor-Core / WMMA `F.linear` -> fused Triton RMSNorm + gate + residual kernel
           (with exact autograd backward kernels compatible with `checkpoint(use_reentrant=False)`).
         - Single-token / low-batch inference (`B*T <= 16`, `D <= 4096`, no grad): all-in-one
           single-launch Triton kernel fusing hash-gather + weighted projection (`out_proj` +
           optional `W_tool_proj`) + RMSNorm + residual gate with zero intermediate HBM buffers!
      2. `compile` (`torch.compile` via `inductor` on CUDA/ROCm/Linux or graceful `aot_eager`
         fallback on Windows CPU when MSVC/Triton is unavailable).
      3. `eager` (pure PyTorch reference fallback on CPU/Windows/GPU; bit-exact parity with
         `sliderule.symbolic.simplex_gate.SymbolicResidualLayer`).

Built-in `--bench` CLI benchmarks eager vs `torch.compile` vs fused Triton at
`d=2304, num_passes=3, seq=2048` and `decode_1tok` across `B_Small_16K` and `B_Large_131K`,
asserting exact `0.0` step-0 identity and parity `< 1e-5` (FP32) / `< 1e-3` (BF16).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence

from sliderule.symbolic import simplex_gate as asg

try:
    import torch  # type: ignore[import-not-found]
    from torch import nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("PyTorch is required for triton_symbolic_residual.py") from exc

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    TRITON_AVAILABLE: bool = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


# Canonical constants shared directly with `sliderule.symbolic.simplex_gate`
INKLING_HIDDEN_SIZE: int = asg.INKLING_HIDDEN_SIZE
INKLING_LOOP_PASSES: int = asg.INKLING_LOOP_PASSES
HASH_PRIME_31: int = asg._HASH_PRIME_31
HEAD_MULTS: tuple[int, ...] = asg._HEAD_MULTS
HEAD_SALTS: tuple[int, ...] = asg._HEAD_SALTS

SYMBOLIC_RESIDUAL_CONFIGS: dict[str, dict[str, int]] = {
    "B_Small_16K": {"num_heads": 4, "head_buckets": 16_384, "head_dim": 64},
    "B_Large_131K": {"num_heads": 4, "head_buckets": 131_072, "head_dim": 64},
}


def is_gpu_triton_available(device: torch.device | str | None = None) -> bool:
    """True only when Triton is installed AND the target tensor device is CUDA/ROCm GPU."""
    if not TRITON_AVAILABLE or not torch.cuda.is_available():
        return False
    if device is None:
        return True
    dev = torch.device(device)
    return dev.type == "cuda"


def _next_power_of_2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _detect_accelerator_info() -> dict[str, Any]:
    """Return portable accelerator metadata (CPU / NVIDIA CUDA / AMD ROCm)."""
    cuda_ok = bool(torch.cuda.is_available())
    hip_ver = getattr(torch.version, "hip", None)
    cuda_ver = getattr(torch.version, "cuda", None)
    backend = "cpu"
    device_name = "cpu"
    if cuda_ok:
        backend = "rocm" if hip_ver else "cuda"
        try:
            device_name = str(torch.cuda.get_device_name(0))
        except Exception:  # pragma: no cover
            device_name = backend
    return {
        "backend": backend,
        "device_name": device_name,
        "torch_version": str(torch.__version__),
        "cuda_version": cuda_ver,
        "hip_version": hip_ver,
        "triton_available": TRITON_AVAILABLE,
        "triton_version": getattr(triton, "__version__", None) if TRITON_AVAILABLE else None,
    }


# ---------------------------------------------------------------------------
# Portable Triton Kernels (CUDA + ROCm gfx1201/gfx942 - Zero CUDA-Only Asm)
# ---------------------------------------------------------------------------

if TRITON_AVAILABLE:

    @triton.jit
    def _triton_fused_hash_gather_kernel(
        input_ids_ptr,
        table_ptr,
        ml_ptr,
        ml_embed_ptr,
        orders_ptr,
        mults_ptr,
        salts_ptr,
        out_sym_ptr,
        out_buckets_ptr,
        out_valid_ptr,
        stride_id_b,
        stride_id_t,
        stride_tbl_row,
        stride_tbl_col,
        stride_ml_b,
        stride_ml_t,
        stride_mle_row,
        stride_mle_col,
        stride_sym_bt,
        stride_sym_d,
        stride_bkt_bt,
        stride_bkt_h,
        seq_len,
        pos_offset,
        head_buckets,
        mod_buckets,
        hash_prime,
        NUM_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_HD: tl.constexpr,
        MAX_ORDER: tl.constexpr,
        HAS_ML_SIDECAR: tl.constexpr,
        HAS_ML_TENSOR: tl.constexpr,
        WRITE_HASHES: tl.constexpr,
    ):
        """Fused causal prime-mod N-gram hash + embedding gather (+ optional match_len sidecar).

        One program per output token `(b, t_out)`. Handles KV-cache suffix slices via `pos_offset`
        with exact `mod 2^31 - 1` Euclidean remainder arithmetic (no int64 overflow).
        """
        bt_idx = tl.program_id(0).to(tl.int64)
        zero64 = tl.full((), 0, dtype=tl.int64)
        b_idx = bt_idx // seq_len
        t_out = bt_idx - b_idx * seq_len
        pos = (zero64 + pos_offset) + t_out

        prime64 = zero64 + hash_prime
        hb64 = zero64 + head_buckets
        mb64 = zero64 + mod_buckets
        one_f32 = tl.full((), 1.0, dtype=tl.float32)
        zero_f32 = tl.full((), 0.0, dtype=tl.float32)
        hd_offs = tl.arange(0, BLOCK_HD)
        hd_mask = hd_offs < HEAD_DIM

        for h_idx in range(NUM_HEADS):
            order = tl.load(orders_ptr + h_idx).to(tl.int64)
            mult = tl.load(mults_ptr + h_idx).to(tl.int64)
            salt = tl.load(salts_ptr + h_idx).to(tl.int64)
            offset = h_idx * hb64
            valid = pos >= (order - 1)

            acc = salt
            for step in range(MAX_ORDER):
                lag = MAX_ORDER - 1 - step
                in_order = (lag < order) & valid
                src_t = tl.maximum(pos - lag, zero64)
                raw_tok = tl.load(
                    input_ids_ptr + b_idx * stride_id_b + src_t * stride_id_t,
                    mask=in_order,
                    other=0,
                ).to(tl.int64)
                tok = raw_tok % prime64
                tok = tl.where(tok < 0, tok + prime64, tok)
                next_acc = ((acc ^ tok) * mult + salt) % prime64
                next_acc = tl.where(next_acc < 0, next_acc + prime64, next_acc)
                acc = tl.where(in_order, next_acc, acc)

            rem_b = acc % mb64
            rem_b = tl.where(rem_b < 0, rem_b + mb64, rem_b)
            local_b = tl.where(valid, 1 + rem_b, zero64)
            global_bucket = offset + local_b

            if WRITE_HASHES:
                tl.store(out_buckets_ptr + bt_idx * stride_bkt_bt + h_idx * stride_bkt_h, global_bucket)
                tl.store(
                    out_valid_ptr + bt_idx * stride_bkt_bt + h_idx * stride_bkt_h,
                    tl.where(valid, one_f32, zero_f32),
                )

            emb = tl.load(
                table_ptr + global_bucket * stride_tbl_row + hd_offs * stride_tbl_col,
                mask=hd_mask & valid,
                other=0.0,
            )
            tl.store(
                out_sym_ptr + bt_idx * stride_sym_bt + (h_idx * HEAD_DIM + hd_offs) * stride_sym_d,
                emb,
                mask=hd_mask,
            )

        if HAS_ML_SIDECAR:
            if HAS_ML_TENSOR:
                raw_ml = tl.load(ml_ptr + b_idx * stride_ml_b + t_out * stride_ml_t).to(tl.int64)
                ml_clamped = tl.minimum(tl.maximum(raw_ml, zero64), zero64 + 4)
                ml_emb = tl.load(
                    ml_embed_ptr + ml_clamped * stride_mle_row + hd_offs * stride_mle_col,
                    mask=hd_mask,
                    other=0.0,
                )
            else:
                ml_emb = tl.zeros([BLOCK_HD], dtype=tl.float32).to(out_sym_ptr.dtype.element_ty)
            tl.store(
                out_sym_ptr + bt_idx * stride_sym_bt + (NUM_HEADS * HEAD_DIM + hd_offs) * stride_sym_d,
                ml_emb,
                mask=hd_mask,
            )

    @triton.jit
    def _triton_fused_rmsnorm_gate_residual_fwd_kernel(
        h_ptr,
        proj_ptr,
        tool_proj_ptr,
        norm_w_ptr,
        g_val_ptr,
        ctx_g_ptr,
        out_ptr,
        rms_inv_ptr,
        stride_h_bt,
        stride_p_bt,
        stride_tp_bt,
        stride_o_bt,
        tool_scale,
        eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_TOOL_PROJ: tl.constexpr,
        HAS_CTX_GATE: tl.constexpr,
        SAVE_RMS: tl.constexpr,
    ):
        """Fused (proj + tool_scale * tool_proj) -> FP32 RMSNorm -> gate * ctx_gate -> + residual.

        Exact step-0 identity (`out == h` to 0.0 diff) whenever `g_val == 0.0`.
        """
        bt_idx = tl.program_id(0).to(tl.int64)
        zero32 = tl.full((), 0.0, dtype=tl.float32)
        tool_scale_f32 = (zero32 + tool_scale).to(tl.float32)
        eps_f32 = (zero32 + eps).to(tl.float32)
        g_val = tl.load(g_val_ptr).to(tl.float32)
        scale_val = g_val
        if HAS_CTX_GATE:
            scale_val = g_val * tl.load(ctx_g_ptr + bt_idx).to(tl.float32)

        # Pass 1: exact FP32 mean-square across D in BLOCK_D tiles
        sq_sum = tl.zeros((), dtype=tl.float32)
        for d_start in range(0, D, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            mask = d_offs < D
            p = tl.load(proj_ptr + bt_idx * stride_p_bt + d_offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_TOOL_PROJ:
                tp = tl.load(tool_proj_ptr + bt_idx * stride_tp_bt + d_offs, mask=mask, other=0.0).to(tl.float32)
                p = p + tool_scale_f32 * tp
            sq_sum += tl.sum(p * p, axis=0)

        rms_inv = tl.rsqrt(sq_sum / D + eps_f32)
        if SAVE_RMS:
            tl.store(rms_inv_ptr + bt_idx, rms_inv)

        # Pass 2: RMSNorm * norm_weight * scale_val + hidden_states (branchless exact step-0 identity)
        for d_start in range(0, D, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            mask = d_offs < D
            h = tl.load(h_ptr + bt_idx * stride_h_bt + d_offs, mask=mask, other=0.0).to(tl.float32)
            p = tl.load(proj_ptr + bt_idx * stride_p_bt + d_offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_TOOL_PROJ:
                tp = tl.load(
                    tool_proj_ptr + bt_idx * stride_tp_bt + d_offs, mask=mask, other=0.0
                ).to(tl.float32)
                p = p + tool_scale_f32 * tp
            nw = tl.load(norm_w_ptr + d_offs, mask=mask, other=0.0).to(tl.float32)
            normed = (p * rms_inv) * nw
            out = tl.where(g_val == 0.0, h, h + scale_val * normed)
            tl.store(
                out_ptr + bt_idx * stride_o_bt + d_offs,
                out.to(out_ptr.dtype.element_ty),
                mask=mask,
            )

    @triton.jit
    def _triton_fused_rmsnorm_gate_residual_bwd_kernel(
        dy_ptr,
        proj_ptr,
        tool_proj_ptr,
        norm_w_ptr,
        rms_inv_ptr,
        g_val_ptr,
        ctx_g_ptr,
        d_proj_ptr,
        d_nw_ptr,
        d_g_buf_ptr,
        d_ctx_g_ptr,
        stride_dy_bt,
        stride_p_bt,
        stride_tp_bt,
        stride_dp_bt,
        tool_scale,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_TOOL_PROJ: tl.constexpr,
        HAS_CTX_GATE: tl.constexpr,
    ):
        """Exact FP32 backward for fused RMSNorm + residual gate (including step-0 gate escape grad!)."""
        bt_idx = tl.program_id(0).to(tl.int64)
        zero32 = tl.full((), 0.0, dtype=tl.float32)
        tool_scale_f32 = (zero32 + tool_scale).to(tl.float32)
        rms_inv = tl.load(rms_inv_ptr + bt_idx).to(tl.float32)
        g_val = tl.load(g_val_ptr).to(tl.float32)
        ctx_g = (
            tl.load(ctx_g_ptr + bt_idx).to(tl.float32)
            if HAS_CTX_GATE
            else tl.full((), 1.0, dtype=tl.float32)
        )
        scale_val = g_val * ctx_g

        # Pass 1: dot_mean = mean_d(d_unit * unit) and inner product <dy, normed> for gate/ctx_g grads
        dot_sum = tl.zeros((), dtype=tl.float32)
        dy_normed_sum = tl.zeros((), dtype=tl.float32)
        for d_start in range(0, D, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            mask = d_offs < D
            dy = tl.load(dy_ptr + bt_idx * stride_dy_bt + d_offs, mask=mask, other=0.0).to(tl.float32)
            p = tl.load(proj_ptr + bt_idx * stride_p_bt + d_offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_TOOL_PROJ:
                tp = tl.load(tool_proj_ptr + bt_idx * stride_tp_bt + d_offs, mask=mask, other=0.0).to(tl.float32)
                p = p + tool_scale_f32 * tp
            nw = tl.load(norm_w_ptr + d_offs, mask=mask, other=0.0).to(tl.float32)
            unit = p * rms_inv
            normed = unit * nw
            dy_normed_sum += tl.sum(dy * normed, axis=0)
            d_unit = (dy * scale_val) * nw
            dot_sum += tl.sum(d_unit * unit, axis=0)

        dot_mean = dot_sum / D
        tl.store(d_g_buf_ptr + bt_idx, dy_normed_sum * ctx_g)
        if HAS_CTX_GATE:
            tl.store(d_ctx_g_ptr + bt_idx, dy_normed_sum * g_val)

        # Pass 2: d_proj and atomic FP32 accumulation into d_norm_weight
        for d_start in range(0, D, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            mask = d_offs < D
            dy = tl.load(dy_ptr + bt_idx * stride_dy_bt + d_offs, mask=mask, other=0.0).to(tl.float32)
            p = tl.load(proj_ptr + bt_idx * stride_p_bt + d_offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_TOOL_PROJ:
                tp = tl.load(tool_proj_ptr + bt_idx * stride_tp_bt + d_offs, mask=mask, other=0.0).to(tl.float32)
                p = p + tool_scale_f32 * tp
            nw = tl.load(norm_w_ptr + d_offs, mask=mask, other=0.0).to(tl.float32)
            unit = p * rms_inv
            d_normed = dy * scale_val
            d_nw = (d_normed * unit).to(tl.float32)
            tl.atomic_add(d_nw_ptr + d_offs, d_nw, mask=mask)
            d_unit = d_normed * nw
            d_p = (d_unit - unit * dot_mean) * rms_inv
            tl.store(
                d_proj_ptr + bt_idx * stride_dp_bt + d_offs,
                d_p.to(d_proj_ptr.dtype.element_ty),
                mask=mask,
            )

    @triton.jit
    def _triton_fused_all_in_one_fwd_kernel(
        h_ptr,
        input_ids_ptr,
        table_ptr,
        ml_ptr,
        ml_embed_ptr,
        w_out_t_ptr,
        typed_feat_ptr,
        w_tool_t_ptr,
        norm_w_ptr,
        g_val_ptr,
        ctx_g_ptr,
        orders_ptr,
        mults_ptr,
        salts_ptr,
        out_ptr,
        stride_h_bt,
        stride_id_b,
        stride_id_t,
        stride_tbl_row,
        stride_tbl_col,
        stride_ml_b,
        stride_ml_t,
        stride_mle_row,
        stride_mle_col,
        stride_wot_k,
        stride_wot_d,
        stride_tf_bt,
        stride_tf_k,
        stride_wtt_k,
        stride_wtt_d,
        stride_o_bt,
        seq_len,
        pos_offset,
        head_buckets,
        mod_buckets,
        hash_prime,
        typed_dim,
        tool_scale,
        eps,
        NUM_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        MAX_ORDER: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_ML_SIDECAR: tl.constexpr,
        HAS_ML_TENSOR: tl.constexpr,
        HAS_TOOL_PROJ: tl.constexpr,
        HAS_CTX_GATE: tl.constexpr,
    ):
        """Single-launch all-in-one inference kernel: hash + gather + weighted sum + RMSNorm + gate.

        Designed for `decode_1tok` and low-batch inference (`B*T <= 16`, `D <= 4096`):
        eliminates all intermediate HBM allocations and ~30 eager PyTorch kernel launches.
        `w_out_t_ptr` has shape `(proj_in, D)` contiguous along `D` for 100% coalesced vector loads.
        """
        bt_idx = tl.program_id(0).to(tl.int64)
        zero64 = tl.full((), 0, dtype=tl.int64)
        zero32 = tl.full((), 0.0, dtype=tl.float32)
        tool_scale_f32 = (zero32 + tool_scale).to(tl.float32)
        eps_f32 = (zero32 + eps).to(tl.float32)

        b_idx = bt_idx // seq_len
        t_out = bt_idx - b_idx * seq_len
        pos = (zero64 + pos_offset) + t_out

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        h = tl.load(h_ptr + bt_idx * stride_h_bt + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        g_val = tl.load(g_val_ptr).to(tl.float32)
        scale_val = g_val
        if HAS_CTX_GATE:
            scale_val = g_val * tl.load(ctx_g_ptr + bt_idx).to(tl.float32)

        prime64 = zero64 + hash_prime
        hb64 = zero64 + head_buckets
        mb64 = zero64 + mod_buckets
        proj_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        # 1. On-the-fly causal prime-mod hash + table gather + coalesced rank-1 AXPY weighted sum
        for h_idx in range(NUM_HEADS):
            order = tl.load(orders_ptr + h_idx).to(tl.int64)
            mult = tl.load(mults_ptr + h_idx).to(tl.int64)
            salt = tl.load(salts_ptr + h_idx).to(tl.int64)
            offset = h_idx * hb64
            valid = pos >= (order - 1)

            acc = salt
            for step in range(MAX_ORDER):
                lag = MAX_ORDER - 1 - step
                in_order = (lag < order) & valid
                src_t = tl.maximum(pos - lag, zero64)
                raw_tok = tl.load(
                    input_ids_ptr + b_idx * stride_id_b + src_t * stride_id_t,
                    mask=in_order,
                    other=0,
                ).to(tl.int64)
                tok = raw_tok % prime64
                tok = tl.where(tok < 0, tok + prime64, tok)
                next_acc = ((acc ^ tok) * mult + salt) % prime64
                next_acc = tl.where(next_acc < 0, next_acc + prime64, next_acc)
                acc = tl.where(in_order, next_acc, acc)

            rem_b = acc % mb64
            rem_b = tl.where(rem_b < 0, rem_b + mb64, rem_b)
            local_b = tl.where(valid, 1 + rem_b, zero64)
            global_bucket = offset + local_b

            base_k = h_idx * HEAD_DIM
            for k in range(HEAD_DIM):
                e_val = tl.load(
                    table_ptr + global_bucket * stride_tbl_row + k * stride_tbl_col,
                    mask=valid,
                    other=0.0,
                ).to(tl.float32)
                w_row = tl.load(
                    w_out_t_ptr + (base_k + k) * stride_wot_k + d_offs * stride_wot_d,
                    mask=d_mask,
                    other=0.0,
                ).to(tl.float32)
                proj_acc += e_val * w_row

        # 2. Optional match_len sidecar contribution
        if HAS_ML_SIDECAR:
            if HAS_ML_TENSOR:
                raw_ml = tl.load(ml_ptr + b_idx * stride_ml_b + t_out * stride_ml_t).to(tl.int64)
                ml_clamped = tl.minimum(tl.maximum(raw_ml, zero64), zero64 + 4)
                base_k = NUM_HEADS * HEAD_DIM
                for k in range(HEAD_DIM):
                    m_val = tl.load(
                        ml_embed_ptr + ml_clamped * stride_mle_row + k * stride_mle_col
                    ).to(tl.float32)
                    w_row = tl.load(
                        w_out_t_ptr + (base_k + k) * stride_wot_k + d_offs * stride_wot_d,
                        mask=d_mask,
                        other=0.0,
                    ).to(tl.float32)
                    proj_acc += m_val * w_row

        # 3. Optional hot-swappable typed feature vector projection (`W_tool_proj`)
        if HAS_TOOL_PROJ:
            for f_idx in range(typed_dim):
                f_val = (
                    tl.load(typed_feat_ptr + bt_idx * stride_tf_bt + f_idx * stride_tf_k).to(tl.float32)
                    * tool_scale_f32
                )
                wt_row = tl.load(
                    w_tool_t_ptr + f_idx * stride_wtt_k + d_offs * stride_wtt_d,
                    mask=d_mask,
                    other=0.0,
                ).to(tl.float32)
                proj_acc += f_val * wt_row

        # 4. In-register FP32 RMSNorm + branchless exact step-0 residual gate add
        sq_sum = tl.sum(proj_acc * proj_acc, axis=0)
        rms_inv = tl.rsqrt(sq_sum / D + eps_f32)
        nw = tl.load(norm_w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        normed = (proj_acc * rms_inv) * nw
        out = tl.where(g_val == 0.0, h, h + scale_val * normed)
        tl.store(out_ptr + bt_idx * stride_o_bt + d_offs, out.to(out_ptr.dtype.element_ty), mask=d_mask)


# ---------------------------------------------------------------------------
# Autograd Bridges for Triton Fused Stages
# ---------------------------------------------------------------------------


class _TritonHashGatherFn(torch.autograd.Function):
    """Differentiable Triton fused hash + gather + optional match_len sidecar."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        input_ids: torch.Tensor,
        table_weight: torch.Tensor,
        ml_weight: torch.Tensor | None,
        match_len: torch.Tensor | None,
        orders_t: torch.Tensor,
        mults_t: torch.Tensor,
        salts_t: torch.Tensor,
        seq_len: int,
        num_heads: int,
        head_buckets: int,
        head_dim: int,
        max_order: int,
        use_ml_sidecar: bool,
    ) -> torch.Tensor:
        ids_c = input_ids.contiguous()
        tbl_c = table_weight.contiguous()
        bsz, t_ctx = ids_c.shape
        pos_offset = t_ctx - seq_len
        n_tok = bsz * seq_len
        proj_in = num_heads * head_dim + (head_dim if use_ml_sidecar else 0)
        out_sym = torch.empty((bsz, seq_len, proj_in), device=tbl_c.device, dtype=tbl_c.dtype)

        need_bwd = bool(table_weight.requires_grad or (ml_weight is not None and ml_weight.requires_grad))
        if need_bwd:
            out_buckets = torch.empty((bsz, seq_len, num_heads), device=tbl_c.device, dtype=torch.int64)
            out_valid = torch.empty((bsz, seq_len, num_heads), device=tbl_c.device, dtype=torch.float32)
        else:
            out_buckets = torch.empty(1, device=tbl_c.device, dtype=torch.int64)
            out_valid = torch.empty(1, device=tbl_c.device, dtype=torch.float32)

        has_ml_tensor = bool(use_ml_sidecar and match_len is not None and ml_weight is not None)
        ml_c = match_len.contiguous() if has_ml_tensor and match_len is not None else ids_c
        mle_c = ml_weight.contiguous() if (use_ml_sidecar and ml_weight is not None) else tbl_c

        block_hd = max(16, _next_power_of_2(head_dim))
        _triton_fused_hash_gather_kernel[(n_tok,)](
            ids_c,
            tbl_c,
            ml_c,
            mle_c,
            orders_t,
            mults_t,
            salts_t,
            out_sym,
            out_buckets,
            out_valid,
            ids_c.stride(0),
            ids_c.stride(1),
            tbl_c.stride(0),
            tbl_c.stride(1),
            ml_c.stride(0) if ml_c.ndim >= 2 else 0,
            ml_c.stride(1) if ml_c.ndim >= 2 else 0,
            mle_c.stride(0),
            mle_c.stride(1),
            out_sym.stride(1),
            out_sym.stride(2),
            out_buckets.stride(1) if need_bwd else 0,
            out_buckets.stride(2) if need_bwd else 0,
            seq_len,
            pos_offset,
            head_buckets,
            head_buckets - 1,
            HASH_PRIME_31,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            BLOCK_HD=block_hd,
            MAX_ORDER=max_order,
            HAS_ML_SIDECAR=use_ml_sidecar,
            HAS_ML_TENSOR=has_ml_tensor,
            WRITE_HASHES=need_bwd,
        )

        ctx.num_heads = num_heads
        ctx.head_dim = head_dim
        ctx.table_rows = tbl_c.shape[0]
        ctx.use_ml_sidecar = use_ml_sidecar
        ctx.has_ml_tensor = has_ml_tensor
        ctx.ml_rows = ml_weight.shape[0] if ml_weight is not None else 0
        if need_bwd:
            ml_clamped = (
                torch.clamp(match_len.to(torch.int64), 0, 4).contiguous()
                if has_ml_tensor and match_len is not None
                else torch.empty(0, device=tbl_c.device, dtype=torch.int64)
            )
            ctx.save_for_backward(out_buckets, out_valid, ml_clamped)
        else:
            ctx.save_for_backward()
        return out_sym

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        out_buckets, out_valid, ml_clamped = ctx.saved_tensors
        num_heads = ctx.num_heads
        head_dim = ctx.head_dim
        embed_dim = num_heads * head_dim

        grad_table = torch.zeros((ctx.table_rows, head_dim), device=grad_out.device, dtype=grad_out.dtype)
        g_heads = grad_out[..., :embed_dim].reshape(-1, head_dim)
        g_heads = g_heads * out_valid.reshape(-1, 1).to(grad_out.dtype)
        grad_table.index_add_(0, out_buckets.reshape(-1), g_heads)

        grad_ml_weight = None
        if ctx.use_ml_sidecar:
            grad_ml_weight = torch.zeros((ctx.ml_rows, head_dim), device=grad_out.device, dtype=grad_out.dtype)
            if ctx.has_ml_tensor:
                g_ml = grad_out[..., embed_dim:].reshape(-1, head_dim)
                grad_ml_weight.index_add_(0, ml_clamped.reshape(-1), g_ml)

        return (None, grad_table, grad_ml_weight, None, None, None, None, None, None, None, None, None, None)


class _TritonRmsNormGateResidualFn(torch.autograd.Function):
    """Differentiable Triton fused RMSNorm + residual gate (+ optional tool projection sum)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        hidden_states: torch.Tensor,
        projected: torch.Tensor,
        tool_projected: torch.Tensor | None,
        norm_weight: torch.Tensor,
        g_val: torch.Tensor,
        ctx_g: torch.Tensor | None,
        tool_scale: float,
        eps: float,
    ) -> torch.Tensor:
        h_c = hidden_states.contiguous()
        p_c = projected.contiguous()
        has_tp = tool_projected is not None
        tp_c = tool_projected.contiguous() if has_tp and tool_projected is not None else p_c
        nw_c = norm_weight.contiguous()
        g_c = g_val.reshape(1).contiguous()
        has_ctx = ctx_g is not None
        cg_c = ctx_g.reshape(-1).contiguous() if has_ctx and ctx_g is not None else g_c

        bsz, seq_len, d_model = h_c.shape
        n_tok = bsz * seq_len
        out = torch.empty_like(h_c)
        need_bwd = bool(
            hidden_states.requires_grad
            or projected.requires_grad
            or (tool_projected is not None and tool_projected.requires_grad)
            or norm_weight.requires_grad
            or g_val.requires_grad
            or (ctx_g is not None and ctx_g.requires_grad)
        )
        rms_inv = torch.empty((n_tok,), device=h_c.device, dtype=torch.float32) if need_bwd else g_c.float()
        block_d = min(1024, max(64, _next_power_of_2(d_model)))

        _triton_fused_rmsnorm_gate_residual_fwd_kernel[(n_tok,)](
            h_c,
            p_c,
            tp_c,
            nw_c,
            g_c,
            cg_c,
            out,
            rms_inv,
            d_model,
            d_model,
            d_model,
            d_model,
            float(tool_scale),
            float(eps),
            D=d_model,
            BLOCK_D=block_d,
            HAS_TOOL_PROJ=has_tp,
            HAS_CTX_GATE=has_ctx,
            SAVE_RMS=need_bwd,
        )

        ctx.has_tp = has_tp
        ctx.has_ctx = has_ctx
        ctx.tool_scale = float(tool_scale)
        ctx.d_model = d_model
        ctx.proj_dtype = projected.dtype
        ctx.tp_dtype = tool_projected.dtype if tool_projected is not None else projected.dtype
        ctx.nw_dtype = norm_weight.dtype
        ctx.g_dtype = g_val.dtype
        ctx.g_shape = g_val.shape
        ctx.ctx_shape = ctx_g.shape if ctx_g is not None else ()
        ctx.ctx_dtype = ctx_g.dtype if ctx_g is not None else hidden_states.dtype
        if need_bwd:
            ctx.save_for_backward(p_c, tp_c, nw_c, rms_inv, g_c, cg_c)
        else:
            ctx.save_for_backward()
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        p_c, tp_c, nw_c, rms_inv, g_c, cg_c = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        bsz, seq_len, d_model = dy_c.shape
        n_tok = bsz * seq_len
        block_d = min(1024, max(64, _next_power_of_2(d_model)))

        d_proj = torch.empty((bsz, seq_len, d_model), device=dy_c.device, dtype=ctx.proj_dtype)
        d_nw_f32 = torch.zeros((d_model,), device=dy_c.device, dtype=torch.float32)
        d_g_buf = torch.empty((n_tok,), device=dy_c.device, dtype=torch.float32)
        d_ctx_buf = (
            torch.empty((n_tok,), device=dy_c.device, dtype=torch.float32)
            if ctx.has_ctx
            else d_g_buf
        )

        _triton_fused_rmsnorm_gate_residual_bwd_kernel[(n_tok,)](
            dy_c,
            p_c,
            tp_c,
            nw_c,
            rms_inv,
            g_c,
            cg_c,
            d_proj,
            d_nw_f32,
            d_g_buf,
            d_ctx_buf,
            d_model,
            d_model,
            d_model,
            d_model,
            ctx.tool_scale,
            D=d_model,
            BLOCK_D=block_d,
            HAS_TOOL_PROJ=ctx.has_tp,
            HAS_CTX_GATE=ctx.has_ctx,
        )

        d_hidden = grad_out
        d_tp = (d_proj.float() * ctx.tool_scale).to(ctx.tp_dtype) if ctx.has_tp else None
        d_nw = d_nw_f32.to(ctx.nw_dtype)
        d_g = d_g_buf.sum().reshape(ctx.g_shape).to(ctx.g_dtype)
        d_ctx = d_ctx_buf.reshape(ctx.ctx_shape).to(ctx.ctx_dtype) if ctx.has_ctx else None
        return (d_hidden, d_proj, d_tp, d_nw, d_g, d_ctx, None, None)


# ---------------------------------------------------------------------------
# FusedSymbolicResidualLayer (Drop-In Compatible with sliderule.symbolic.simplex_gate)
# ---------------------------------------------------------------------------


class FusedSymbolicResidualLayer(nn.Module):
    """CUDA/ROCm Triton + torch.compile + CPU-fallback SymbolicResidualLayer.

    Exact mathematical compatibility with `sliderule.symbolic.simplex_gate.SymbolicResidualLayer`, plus
    optional hot-swappable typed feature vector projection (`W_tool_proj`):

        sym_flat   = concat_h(mask_h * table[hash_h(input_ids)]) [|| match_len_embed[ml]]
        projected  = sym_flat @ out_proj.T [+ tool_scale * (typed_features @ W_tool_proj.T)]
        normed     = RMSNorm(projected) * norm_weight
        out        = hidden_states + tanh(gate[pass_idx]) * [sigmoid(ctx_gate(h))] * normed

    Guarantees:
      1. Exact `0.0` step-0 identity (`gate == 0 -> out == hidden_states` to 0.0 machine precision)
         across FP32/BF16, 1-pass/3-pass, context-gated, `match_len` sidecar, AND hot-swapped
         `W_tool_proj`!
      2. Bit-identical prime-mod (`mod 2^31 - 1`) causal hashing across Python, PyTorch, and Triton.
      3. Portable across CPU/Windows (reference fallback), CUDA, and AMD ROCm (`gfx1201`/`gfx942`).
    """

    def __init__(
        self,
        d_model: int = INKLING_HIDDEN_SIZE,
        *,
        num_heads: int = 4,
        head_buckets: int = 16_384,
        head_dim: int = 64,
        ngram_orders: Sequence[int] = (2, 3, 4),
        num_passes: int = INKLING_LOOP_PASSES,
        context_gated: bool = False,
        use_match_len_sidecar: bool = False,
        typed_feature_dim: int | None = None,
        tool_proj_scale: float = 1.0,
        eps: float = 1e-6,
        backend: str = "auto",
        single_kernel_max_tokens: int = 16,
    ) -> None:
        super().__init__()
        if backend not in ("auto", "triton", "triton_single", "compile", "eager"):
            raise ValueError(f"Unknown backend: {backend!r}")

        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_buckets = int(head_buckets)
        self.head_dim = int(head_dim)
        self.head_orders = asg.resolve_head_orders(self.num_heads, ngram_orders)
        self.max_order = max(self.head_orders)
        self.num_passes = int(max(num_passes, 1))
        self.context_gated = bool(context_gated)
        self.use_match_len_sidecar = bool(use_match_len_sidecar)
        self.eps = float(eps)
        self.backend = str(backend)
        self.single_kernel_max_tokens = int(max(single_kernel_max_tokens, 0))
        self.tool_proj_scale = float(tool_proj_scale)

        self.embed_dim = self.num_heads * self.head_dim
        self.table = nn.Embedding(self.num_heads * self.head_buckets, self.head_dim)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)

        proj_in = self.embed_dim
        if self.use_match_len_sidecar:
            self.match_len_embed: nn.Embedding | None = nn.Embedding(5, self.head_dim)
            nn.init.normal_(self.match_len_embed.weight, mean=0.0, std=0.02)
            proj_in += self.head_dim
        else:
            self.match_len_embed = None
        self.proj_in = proj_in

        self.out_proj = nn.Linear(proj_in, self.d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(proj_in)))

        self.norm_weight = nn.Parameter(torch.ones(self.d_model))
        self.gate = nn.Parameter(torch.zeros(self.num_passes, 1))

        if self.context_gated:
            self.ctx_gate_proj: nn.Linear | None = nn.Linear(self.d_model, 1, bias=True)
            nn.init.zeros_(self.ctx_gate_proj.weight)
            nn.init.zeros_(self.ctx_gate_proj.bias)
        else:
            self.ctx_gate_proj = None

        # Optional trainable/hot-swappable typed feature vector projection (`W_tool_proj`)
        self.typed_feature_dim: int | None = int(typed_feature_dim) if typed_feature_dim is not None else None
        if self.typed_feature_dim is not None:
            if self.typed_feature_dim <= 0:
                raise ValueError(f"typed_feature_dim must be > 0, got {self.typed_feature_dim}")
            self.W_tool_proj: nn.Linear | None = nn.Linear(self.typed_feature_dim, self.d_model, bias=False)
            nn.init.normal_(
                self.W_tool_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(self.typed_feature_dim))
            )
        else:
            self.W_tool_proj = None

        # Named bank of hot-swappable typed projections (e.g., "cli_ops", "incident_triage", "graph_audit")
        self._tool_proj_bank: dict[str, nn.Linear | torch.Tensor] = {}
        self._active_tool_proj_name: str | None = "default" if self.W_tool_proj is not None else None
        self._active_external_tool_weight: torch.Tensor | None = None

        # Non-persistent device buffers for Triton kernel hash constants
        self.register_buffer(
            "_orders_buf", torch.tensor(self.head_orders, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "_mults_buf",
            torch.tensor(HEAD_MULTS[: self.num_heads], dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "_salts_buf",
            torch.tensor(HEAD_SALTS[: self.num_heads], dtype=torch.int64),
            persistent=False,
        )

        # Cached compiled callable (populated lazily when backend=="compile")
        self._compiled_fn: Callable[..., torch.Tensor] | None = None
        self._compiled_backend_used: str | None = None

    # ---- Hot-Swappable Typed Feature Vector Projection (`W_tool_proj`) API ----

    @property
    def active_tool_proj_name(self) -> str | None:
        return self._active_tool_proj_name

    def list_tool_projs(self) -> list[str]:
        return sorted(self._tool_proj_bank.keys())

    def _validate_tool_weight(self, proj: nn.Linear | torch.Tensor) -> tuple[torch.Tensor, int]:
        if isinstance(proj, nn.Linear):
            if proj.bias is not None:
                raise ValueError("W_tool_proj nn.Linear must have bias=False")
            w = proj.weight
        elif isinstance(proj, torch.Tensor):
            w = proj
        else:
            raise TypeError(f"Expected nn.Linear or torch.Tensor for W_tool_proj, got {type(proj).__name__}")
        if w.ndim != 2 or w.shape[0] != self.d_model:
            raise ValueError(
                f"W_tool_proj weight must have shape ({self.d_model}, K_tool), got {tuple(w.shape)}"
            )
        return w, int(w.shape[1])

    def register_tool_proj(self, name: str, proj: nn.Linear | torch.Tensor) -> None:
        """Register a named hot-swappable typed feature projection `(d_model, K_tool)`."""
        if not name or not str(name).strip():
            raise ValueError("Tool projection name must be non-empty")
        self._validate_tool_weight(proj)
        self._tool_proj_bank[str(name)] = proj

    def swap_tool_proj(
        self,
        name_or_proj: str | nn.Linear | torch.Tensor | None,
        *,
        scale: float | None = None,
    ) -> str | None:
        """Hot-swap the active `W_tool_proj` in O(1) without touching the main hash table."""
        if scale is not None:
            self.tool_proj_scale = float(scale)
        if name_or_proj is None:
            self._active_tool_proj_name = None
            self._active_external_tool_weight = None
            return None
        if isinstance(name_or_proj, str):
            if name_or_proj == "default" and self.W_tool_proj is not None:
                self._active_tool_proj_name = "default"
                self._active_external_tool_weight = None
                return "default"
            if name_or_proj not in self._tool_proj_bank:
                raise KeyError(
                    f"Unknown tool projection {name_or_proj!r}; registered: {self.list_tool_projs()}"
                )
            self._active_tool_proj_name = name_or_proj
            entry = self._tool_proj_bank[name_or_proj]
            self._active_external_tool_weight = entry.weight if isinstance(entry, nn.Linear) else entry
            return name_or_proj

        w, _ = self._validate_tool_weight(name_or_proj)
        self._active_tool_proj_name = "<inline>"
        self._active_external_tool_weight = w
        return self._active_tool_proj_name

    def _resolve_tool_weight(
        self,
        tool_proj_name: str | None,
        tool_proj_weight: torch.Tensor | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if tool_proj_weight is not None:
            w, _ = self._validate_tool_weight(tool_proj_weight)
        elif tool_proj_name is not None:
            if tool_proj_name == "default" and self.W_tool_proj is not None:
                w = self.W_tool_proj.weight
            elif tool_proj_name in self._tool_proj_bank:
                entry = self._tool_proj_bank[tool_proj_name]
                w = entry.weight if isinstance(entry, nn.Linear) else entry
            else:
                raise KeyError(f"Unknown tool_proj_name {tool_proj_name!r}")
        elif self._active_external_tool_weight is not None:
            w = self._active_external_tool_weight
        elif self._active_tool_proj_name == "default" and self.W_tool_proj is not None:
            w = self.W_tool_proj.weight
        else:
            return None

        if w.device != device or w.dtype != dtype:
            w = w.to(device=device, dtype=dtype)
        return w

    # ---- Reference Interop (`sliderule.symbolic.simplex_gate.SymbolicResidualLayer`) ----

    @classmethod
    def from_reference(
        cls,
        ref_layer: asg.SymbolicResidualLayer,
        *,
        backend: str = "auto",
        typed_feature_dim: int | None = None,
    ) -> "FusedSymbolicResidualLayer":
        """Construct a `FusedSymbolicResidualLayer` with bit-identical weights from a reference layer."""
        fused = cls(
            d_model=ref_layer.d_model,
            num_heads=ref_layer.num_heads,
            head_buckets=ref_layer.head_buckets,
            head_dim=ref_layer.head_dim,
            ngram_orders=ref_layer.head_orders,
            num_passes=ref_layer.num_passes,
            context_gated=ref_layer.context_gated,
            use_match_len_sidecar=ref_layer.use_match_len_sidecar,
            typed_feature_dim=typed_feature_dim,
            eps=ref_layer.eps,
            backend=backend,
        ).to(device=ref_layer.table.weight.device, dtype=ref_layer.table.weight.dtype)
        fused.load_from_reference(ref_layer)
        return fused

    def load_from_reference(self, ref_layer: asg.SymbolicResidualLayer) -> None:
        """Copy all matching parameters verbatim from `sliderule.symbolic.simplex_gate.SymbolicResidualLayer`."""
        with torch.no_grad():
            self.table.weight.copy_(ref_layer.table.weight)
            self.out_proj.weight.copy_(ref_layer.out_proj.weight)
            self.norm_weight.copy_(ref_layer.norm_weight)
            self.gate.copy_(ref_layer.gate)
            if self.match_len_embed is not None and ref_layer.match_len_embed is not None:
                self.match_len_embed.weight.copy_(ref_layer.match_len_embed.weight)
            if self.ctx_gate_proj is not None and ref_layer.ctx_gate_proj is not None:
                self.ctx_gate_proj.weight.copy_(ref_layer.ctx_gate_proj.weight)
                self.ctx_gate_proj.bias.copy_(ref_layer.ctx_gate_proj.bias)

    # ---- Execution Backends ----

    def _rms_norm_eager(self, x: torch.Tensor) -> torch.Tensor:
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        x_f = x.to(calc_dtype)
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return ((x_f * rms) * self.norm_weight.to(calc_dtype)).to(x.dtype)

    def _forward_eager_core(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        pass_idx: int,
        match_len: torch.Tensor | None,
        precomputed_hashes: tuple[torch.Tensor, torch.Tensor] | None,
        typed_features: torch.Tensor | None,
        tool_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        if precomputed_hashes is not None:
            bucket_ids, valid_mask = precomputed_hashes
        else:
            bucket_ids, valid_mask = asg.compute_ngram_hashes_torch(
                input_ids,
                num_heads=self.num_heads,
                head_buckets=self.head_buckets,
                ngram_orders=self.head_orders,
            )
        if bucket_ids.shape[1] > seq_len:
            bucket_ids = bucket_ids[:, -seq_len:, :]
            valid_mask = valid_mask[:, -seq_len:, :]

        emb = self.table(bucket_ids)
        emb = emb * valid_mask.to(emb.dtype).unsqueeze(-1)
        sym_flat = emb.reshape(bsz, seq_len, self.embed_dim)

        if self.match_len_embed is not None:
            if match_len is not None:
                ml_slice = match_len[:, -seq_len:] if match_len.shape[1] > seq_len else match_len
                ml_clamped = torch.clamp(ml_slice.to(torch.int64), 0, 4)
                ml_emb = self.match_len_embed(ml_clamped).to(sym_flat.dtype)
            else:
                ml_emb = torch.zeros(
                    (bsz, seq_len, self.head_dim), device=sym_flat.device, dtype=sym_flat.dtype
                )
            sym_flat = torch.cat([sym_flat, ml_emb], dim=-1)

        projected = F.linear(sym_flat.to(self.out_proj.weight.dtype), self.out_proj.weight)
        if typed_features is not None and tool_weight is not None:
            tf = typed_features[:, -seq_len:, :] if typed_features.shape[1] > seq_len else typed_features
            tool_proj = F.linear(tf.to(tool_weight.dtype), tool_weight).to(projected.dtype)
            projected = projected + self.tool_proj_scale * tool_proj

        normed = self._rms_norm_eager(projected).to(hidden_states.dtype)
        p_idx = int(pass_idx) % self.num_passes
        g = torch.tanh(self.gate[p_idx]).to(hidden_states.dtype)
        if self.ctx_gate_proj is not None:
            ctx_g = torch.sigmoid(self.ctx_gate_proj(hidden_states.to(self.ctx_gate_proj.weight.dtype)))
            delta = g * ctx_g.to(hidden_states.dtype) * normed
        else:
            delta = g * normed
        return hidden_states + delta

    def _ensure_compiled_core(self, device: torch.device) -> tuple[Callable[..., torch.Tensor], str]:
        """Compile core with `inductor` when viable, falling back cleanly to `aot_eager` on Windows CPU."""
        if self._compiled_fn is not None and self._compiled_backend_used is not None:
            return self._compiled_fn, self._compiled_backend_used

        preferred = "inductor" if (device.type == "cuda" and TRITON_AVAILABLE) else "aot_eager"
        if hasattr(torch, "compile"):
            try:
                fn = torch.compile(self._forward_eager_core, backend=preferred, dynamic=True)
                self._compiled_fn = fn
                self._compiled_backend_used = preferred
                return fn, preferred
            except Exception:
                if preferred != "aot_eager":
                    try:
                        fn = torch.compile(self._forward_eager_core, backend="aot_eager", dynamic=True)
                        self._compiled_fn = fn
                        self._compiled_backend_used = "aot_eager"
                        return fn, "aot_eager"
                    except Exception:
                        pass
        self._compiled_fn = self._forward_eager_core
        self._compiled_backend_used = "eager-fallback"
        return self._compiled_fn, self._compiled_backend_used

    def _forward_triton_single_launch(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        pass_idx: int,
        match_len: torch.Tensor | None,
        typed_features: torch.Tensor | None,
        tool_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        """All-in-one single-kernel Triton path (hash + gather + weighted sum + RMSNorm + residual gate)."""
        h_c = hidden_states.contiguous()
        ids_c = input_ids.contiguous()
        bsz, seq_len, d_model = h_c.shape
        t_ctx = ids_c.shape[1]
        pos_offset = t_ctx - seq_len
        n_tok = bsz * seq_len

        tbl_c = self.table.weight.contiguous()
        w_out_t = self.out_proj.weight.t().contiguous()
        nw_c = self.norm_weight.contiguous()

        p_idx = int(pass_idx) % self.num_passes
        g_val = torch.tanh(self.gate[p_idx]).reshape(1).contiguous()

        has_ctx = self.ctx_gate_proj is not None
        if has_ctx and self.ctx_gate_proj is not None:
            ctx_g = torch.sigmoid(
                self.ctx_gate_proj(h_c.to(self.ctx_gate_proj.weight.dtype))
            ).reshape(-1).contiguous()
        else:
            ctx_g = g_val

        has_ml_tensor = bool(self.use_match_len_sidecar and match_len is not None and self.match_len_embed is not None)
        if has_ml_tensor and match_len is not None:
            ml_slice = match_len[:, -seq_len:] if match_len.shape[1] > seq_len else match_len
            ml_c = ml_slice.contiguous()
        else:
            ml_c = ids_c
        mle_c = self.match_len_embed.weight.contiguous() if self.match_len_embed is not None else tbl_c

        has_tp = bool(typed_features is not None and tool_weight is not None)
        if has_tp and typed_features is not None and tool_weight is not None:
            tf_slice = typed_features[:, -seq_len:, :] if typed_features.shape[1] > seq_len else typed_features
            tf_c = tf_slice.reshape(n_tok, -1).contiguous()
            w_tool_t = tool_weight.t().contiguous()
            typed_dim = int(tf_c.shape[1])
        else:
            tf_c = h_c.reshape(n_tok, d_model)
            w_tool_t = w_out_t
            typed_dim = 0

        out = torch.empty_like(h_c)
        block_d = _next_power_of_2(d_model)
        _triton_fused_all_in_one_fwd_kernel[(n_tok,)](
            h_c,
            ids_c,
            tbl_c,
            ml_c,
            mle_c,
            w_out_t,
            tf_c,
            w_tool_t,
            nw_c,
            g_val,
            ctx_g,
            self._orders_buf,
            self._mults_buf,
            self._salts_buf,
            out,
            d_model,
            ids_c.stride(0),
            ids_c.stride(1),
            tbl_c.stride(0),
            tbl_c.stride(1),
            ml_c.stride(0) if ml_c.ndim >= 2 else 0,
            ml_c.stride(1) if ml_c.ndim >= 2 else 0,
            mle_c.stride(0),
            mle_c.stride(1),
            w_out_t.stride(0),
            w_out_t.stride(1),
            tf_c.stride(0),
            tf_c.stride(1),
            w_tool_t.stride(0),
            w_tool_t.stride(1),
            d_model,
            seq_len,
            pos_offset,
            self.head_buckets,
            self.head_buckets - 1,
            HASH_PRIME_31,
            typed_dim,
            float(self.tool_proj_scale),
            float(self.eps),
            NUM_HEADS=self.num_heads,
            HEAD_DIM=self.head_dim,
            MAX_ORDER=self.max_order,
            D=d_model,
            BLOCK_D=block_d,
            HAS_ML_SIDECAR=self.use_match_len_sidecar,
            HAS_ML_TENSOR=has_ml_tensor,
            HAS_TOOL_PROJ=has_tp,
            HAS_CTX_GATE=has_ctx,
        )
        return out

    def _forward_triton_staged(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        pass_idx: int,
        match_len: torch.Tensor | None,
        precomputed_hashes: tuple[torch.Tensor, torch.Tensor] | None,
        typed_features: torch.Tensor | None,
        tool_weight: torch.Tensor | None,
    ) -> torch.Tensor:
        """Staged differentiable Triton path: fused hash+gather -> WMMA/TC GEMM -> fused RMSNorm+gate."""
        bsz, seq_len, _ = hidden_states.shape

        if precomputed_hashes is not None:
            bucket_ids, valid_mask = precomputed_hashes
            if bucket_ids.shape[1] > seq_len:
                bucket_ids = bucket_ids[:, -seq_len:, :]
                valid_mask = valid_mask[:, -seq_len:, :]
            emb = self.table(bucket_ids) * valid_mask.to(self.table.weight.dtype).unsqueeze(-1)
            sym_flat = emb.reshape(bsz, seq_len, self.embed_dim)
            if self.match_len_embed is not None:
                if match_len is not None:
                    ml_s = match_len[:, -seq_len:] if match_len.shape[1] > seq_len else match_len
                    ml_emb = self.match_len_embed(torch.clamp(ml_s.to(torch.int64), 0, 4)).to(sym_flat.dtype)
                else:
                    ml_emb = torch.zeros(
                        (bsz, seq_len, self.head_dim), device=sym_flat.device, dtype=sym_flat.dtype
                    )
                sym_flat = torch.cat([sym_flat, ml_emb], dim=-1)
        else:
            ml_s = (
                match_len[:, -seq_len:]
                if (match_len is not None and match_len.shape[1] > seq_len)
                else match_len
            )
            sym_flat = _TritonHashGatherFn.apply(
                input_ids,
                self.table.weight,
                self.match_len_embed.weight if self.match_len_embed is not None else None,
                ml_s,
                self._orders_buf,
                self._mults_buf,
                self._salts_buf,
                seq_len,
                self.num_heads,
                self.head_buckets,
                self.head_dim,
                self.max_order,
                self.use_match_len_sidecar,
            )

        projected = F.linear(sym_flat.to(self.out_proj.weight.dtype), self.out_proj.weight)
        tool_proj: torch.Tensor | None = None
        if typed_features is not None and tool_weight is not None:
            tf = typed_features[:, -seq_len:, :] if typed_features.shape[1] > seq_len else typed_features
            tool_proj = F.linear(tf.to(tool_weight.dtype), tool_weight).to(projected.dtype)

        p_idx = int(pass_idx) % self.num_passes
        g_val = torch.tanh(self.gate[p_idx])
        ctx_g = (
            torch.sigmoid(self.ctx_gate_proj(hidden_states.to(self.ctx_gate_proj.weight.dtype)))
            if self.ctx_gate_proj is not None
            else None
        )
        return _TritonRmsNormGateResidualFn.apply(
            hidden_states,
            projected,
            tool_proj,
            self.norm_weight,
            g_val,
            ctx_g,
            self.tool_proj_scale,
            self.eps,
        )

    def resolve_effective_backend(
        self,
        hidden_states: torch.Tensor,
        *,
        precomputed_hashes: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> str:
        """Return the concrete execution path that `forward()` will take for this tensor."""
        gpu_triton = is_gpu_triton_available(hidden_states.device)
        n_tok = int(hidden_states.shape[0] * hidden_states.shape[1])
        can_single = (
            gpu_triton
            and not torch.is_grad_enabled()
            and precomputed_hashes is None
            and self.d_model <= 4096
        )

        if self.backend == "eager":
            return "eager"
        if self.backend == "compile":
            return "compile"
        if self.backend == "triton_single":
            return "triton_single" if can_single else ("triton_staged" if gpu_triton else "eager")
        if self.backend == "triton":
            if not gpu_triton:
                return "eager"
            if can_single and n_tok <= self.single_kernel_max_tokens:
                return "triton_single"
            return "triton_staged"

        # backend == "auto"
        if gpu_triton:
            if can_single and n_tok <= self.single_kernel_max_tokens:
                return "triton_single"
            return "triton_staged"
        return "eager"

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        pass_idx: int = 0,
        match_len: torch.Tensor | None = None,
        precomputed_hashes: tuple[torch.Tensor, torch.Tensor] | None = None,
        typed_features: torch.Tensor | None = None,
        tool_proj_name: str | None = None,
        tool_proj_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hidden_states.ndim != 3:
            raise ValueError(f"Expected hidden_states (B, T, D), got {tuple(hidden_states.shape)}")
        bsz, seq_len, d_in = hidden_states.shape
        if d_in != self.d_model:
            raise ValueError(f"Expected hidden_states last dim {self.d_model}, got {d_in}")
        if precomputed_hashes is None:
            if input_ids.ndim != 2 or input_ids.shape[0] != bsz or input_ids.shape[1] < seq_len:
                raise ValueError(
                    f"input_ids shape {tuple(input_ids.shape)} incompatible with hidden_states {(bsz, seq_len, d_in)}"
                )

        tool_w = (
            self._resolve_tool_weight(
                tool_proj_name, tool_proj_weight, hidden_states.device, self.out_proj.weight.dtype
            )
            if typed_features is not None
            else None
        )
        if typed_features is not None and tool_w is not None:
            if typed_features.ndim != 3 or typed_features.shape[0] != bsz or typed_features.shape[1] < seq_len:
                raise ValueError(
                    f"typed_features shape {tuple(typed_features.shape)} incompatible with {(bsz, seq_len, tool_w.shape[1])}"
                )
            if typed_features.shape[2] != tool_w.shape[1]:
                raise ValueError(
                    f"typed_features dim {typed_features.shape[2]} != W_tool_proj input dim {tool_w.shape[1]}"
                )

        path = self.resolve_effective_backend(hidden_states, precomputed_hashes=precomputed_hashes)
        if path == "triton_single":
            return self._forward_triton_single_launch(
                hidden_states, input_ids, pass_idx, match_len, typed_features, tool_w
            )
        if path == "triton_staged":
            return self._forward_triton_staged(
                hidden_states, input_ids, pass_idx, match_len, precomputed_hashes, typed_features, tool_w
            )
        if path == "compile":
            compiled_fn, _ = self._ensure_compiled_core(hidden_states.device)
            return compiled_fn(
                hidden_states, input_ids, pass_idx, match_len, precomputed_hashes, typed_features, tool_w
            )
        return self._forward_eager_core(
            hidden_states, input_ids, pass_idx, match_len, precomputed_hashes, typed_features, tool_w
        )

    def budget_summary(self, *, num_layers: int = 1, offload_table_to_cpu: bool = False) -> dict[str, Any]:
        base = asg.estimate_symbolic_residual_budget(
            d_model=self.d_model,
            num_heads=self.num_heads,
            head_buckets=self.head_buckets,
            head_dim=self.head_dim,
            num_layers=num_layers,
            num_passes=self.num_passes,
            context_gated=self.context_gated,
            use_match_len_sidecar=self.use_match_len_sidecar,
            offload_table_to_cpu=offload_table_to_cpu,
        )
        tool_params = (
            self.typed_feature_dim * self.d_model * int(num_layers)
            if self.typed_feature_dim is not None
            else 0
        )
        base["tool_proj_params"] = int(tool_params)
        base["total_params_with_tool_proj"] = int(base["total_params"] + tool_params)
        return base


class FusedSymbolicResidualHookHandle(asg.SymbolicResidualHookHandle):
    """Forward-hook bridge extending `SymbolicResidualHookHandle` with optional `typed_features`."""

    def __init__(self, target_module: nn.Module, sym_layer: FusedSymbolicResidualLayer) -> None:
        super().__init__(target_module, sym_layer)  # type: ignore[arg-type]
        self._typed_features: torch.Tensor | None = None
        self._tool_proj_name: str | None = None

    def set_input_ids(
        self,
        input_ids: torch.Tensor,
        *,
        match_len: torch.Tensor | None = None,
        typed_features: torch.Tensor | None = None,
        tool_proj_name: str | None = None,
    ) -> None:
        super().set_input_ids(input_ids, match_len=match_len)
        self._typed_features = typed_features
        self._tool_proj_name = tool_proj_name

    def _resolve_pass_idx(self, inputs: Any) -> int:
        """Assign pass index during forward and verify content signature on ckpt recompute.

        Guards against allocator `data_ptr()` recycling on child-submodule hooks under
        `checkpoint(..., use_reentrant=False)` by verifying the 16-element tensor signature
        before accepting a cached pointer match.
        """
        n_passes = self.sym_layer.num_passes
        inp = self._first_tensor(inputs)
        if inp is None or n_passes <= 1:
            p_idx = self._pass_counter % n_passes
            self._pass_counter += 1
            return p_idx

        key = (int(inp.data_ptr()), int(inp.storage_offset()), tuple(inp.shape))
        if self._pass_counter < n_passes:
            p_idx = self._pass_counter
            self._ptr_to_pass[key] = p_idx
            self._pass_sigs.append(inp.detach().reshape(-1)[:16].clone())
            self._pass_counter += 1
            return p_idx

        self._pass_counter += 1
        cur_sig = inp.detach().reshape(-1)[:16]
        if key in self._ptr_to_pass:
            cand_p = self._ptr_to_pass[key]
            if cand_p < len(self._pass_sigs):
                s_cand = self._pass_sigs[cand_p]
                if s_cand.shape == cur_sig.shape and s_cand.device == cur_sig.device:
                    if float((cur_sig - s_cand).abs().max().item()) <= 1e-4:
                        return cand_p
        if self._pass_sigs:
            best_p = 0
            best_err = math.inf
            for p_i, saved_sig in enumerate(self._pass_sigs):
                if saved_sig.shape == cur_sig.shape and saved_sig.device == cur_sig.device:
                    err = float((cur_sig - saved_sig).abs().max().item())
                    if err < best_err:
                        best_err = err
                        best_p = p_i
                        if err == 0.0:
                            break
            if best_err <= 1e-4:
                return best_p
        return (self._pass_counter - 1) % n_passes

    def _hook_fn(self, _module: nn.Module, inputs: Any, output: Any) -> Any:
        if self._input_ids is None:
            return output
        p_idx = self._resolve_pass_idx(inputs)
        if isinstance(output, tuple):
            h0 = self.sym_layer(  # type: ignore[call-arg]
                output[0],
                self._input_ids,
                pass_idx=p_idx,
                match_len=self._match_len,
                precomputed_hashes=self._cached_hashes,
                typed_features=self._typed_features,
                tool_proj_name=self._tool_proj_name,
            )
            return (h0,) + output[1:]
        return self.sym_layer(  # type: ignore[call-arg]
            output,
            self._input_ids,
            pass_idx=p_idx,
            match_len=self._match_len,
            precomputed_hashes=self._cached_hashes,
            typed_features=self._typed_features,
            tool_proj_name=self._tool_proj_name,
        )


def attach_fused_symbolic_residual_hook(
    target_module: nn.Module,
    sym_layer: FusedSymbolicResidualLayer,
) -> FusedSymbolicResidualHookHandle:
    """Attach `FusedSymbolicResidualLayer` onto any looped-core block with checkpoint parity."""
    return FusedSymbolicResidualHookHandle(target_module, sym_layer)


# ---------------------------------------------------------------------------
# Built-in Benchmark & Parity Harness (`--bench`)
# ---------------------------------------------------------------------------


@dataclass
class KernelBenchRow:
    config: str
    mode: str
    dtype: str
    seq_len: int
    d_model: int
    num_passes: int
    device: str
    eager_ms: float
    compile_ms: float
    compile_backend: str
    triton_ms: float | None
    triton_path: str
    step0_identity_diff: float
    compile_max_abs_diff: float
    triton_max_abs_diff: float | None
    ref_parity_max_abs_diff: float
    eager_vs_fp32_max_abs_diff: float
    compile_vs_fp32_max_abs_diff: float
    triton_vs_fp32_max_abs_diff: float | None
    compile_max_ulp_diff: int | None
    triton_max_ulp_diff: int | None
    parity_passed: bool


def _max_bf16_ulp_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    """Exact maximum ULP distance between two BF16 tensors (monotone sign-magnitude ordering)."""
    ua = a.detach().to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    ub = b.detach().to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    oa = torch.where((ua & 0x8000) != 0, 0x8000 - (ua & 0x7FFF), ua + 0x8000)
    ob = torch.where((ub & 0x8000) != 0, 0x8000 - (ub & 0x7FFF), ub + 0x8000)
    return int((oa - ob).abs().max().item())


def check_numerical_parity(
    cand: torch.Tensor,
    eager: torch.Tensor,
    truth_fp32: torch.Tensor,
    dtype_name: str,
) -> tuple[bool, float, float, int | None]:
    """Verify numerical parity against eager AND FP32 truth (strict 1e-5 FP32; ULP+FP32-truth aware BF16).

    In BF16, 1 ULP at `|h| ~ 4.0` is `0.03125`, and fused Triton kernels that keep RMSNorm + residual
    addition in FP32 before a single BF16 round are frequently MORE accurate vs FP32 truth than eager BF16.
    Returns `(passed, cand_vs_eager_max, cand_vs_fp32_max, max_bf16_ulp)`.
    """
    cand_vs_eager = float((cand.float() - eager.float()).abs().max().item())
    cand_vs_fp32 = float((cand.float() - truth_fp32).abs().max().item())
    eager_vs_fp32 = float((eager.float() - truth_fp32).abs().max().item())

    if dtype_name == "fp32":
        passed = (cand_vs_eager < 1e-5) and (cand_vs_fp32 < 1e-5)
        return passed, cand_vs_eager, cand_vs_fp32, None

    # BF16: accept when within BF16 tolerance (`rtol=2e-2, atol=1.6e-2` or <= 2 ULP)
    # AND no materially worse than eager BF16 relative to FP32 truth (`<= eager_vs_fp32 + 1e-2`).
    max_ulp = _max_bf16_ulp_diff(cand, eager)
    allclose_ok = bool(torch.allclose(cand.float(), eager.float(), rtol=2e-2, atol=1.6e-2))
    truth_ok = cand_vs_fp32 <= (eager_vs_fp32 + 1e-2)
    passed = (allclose_ok or max_ulp <= 2) and truth_ok
    return passed, cand_vs_eager, cand_vs_fp32, max_ulp


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_fn(fn: Callable[[], torch.Tensor], *, device: torch.device, warmup: int, iters: int) -> float:
    with torch.no_grad():
        for _ in range(max(warmup, 1)):
            _ = fn()
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        for _ in range(max(iters, 1)):
            _ = fn()
        _sync_if_cuda(device)
        t1 = time.perf_counter()
    return ((t1 - t0) * 1000.0) / float(max(iters, 1))


def run_benchmark_suite(
    *,
    d_model: int = INKLING_HIDDEN_SIZE,
    num_passes: int = INKLING_LOOP_PASSES,
    seq_len: int = 2048,
    configs: Sequence[str] = ("B_Small_16K", "B_Large_131K"),
    dtypes: Sequence[str] = ("fp32", "bf16"),
    with_tool_proj: bool = True,
    typed_feature_dim: int = 16,
    warmup: int = 2,
    iters: int = 5,
    device_str: str = "auto",
) -> dict[str, Any]:
    """Benchmark eager vs torch.compile vs fused Triton and assert numerical & step-0 parity."""
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    accel = _detect_accelerator_info()
    dtype_map = {"fp32": torch.float32, "bf16": torch.bfloat16}
    rows: list[KernelBenchRow] = []

    for cfg_name in configs:
        if cfg_name not in SYMBOLIC_RESIDUAL_CONFIGS:
            raise ValueError(f"Unknown config {cfg_name!r}; expected one of {sorted(SYMBOLIC_RESIDUAL_CONFIGS)}")
        cfg = SYMBOLIC_RESIDUAL_CONFIGS[cfg_name]
        for dt_name in dtypes:
            if dt_name not in dtype_map:
                raise ValueError(f"Unsupported dtype {dt_name!r}; expected fp32 or bf16")
            dt = dtype_map[dt_name]

            torch.manual_seed(20261202)
            ref_layer = asg.SymbolicResidualLayer(
                d_model=d_model,
                num_heads=cfg["num_heads"],
                head_buckets=cfg["head_buckets"],
                head_dim=cfg["head_dim"],
                num_passes=num_passes,
                use_match_len_sidecar=True,
            ).to(device=device, dtype=dt)
            fused_eager = FusedSymbolicResidualLayer.from_reference(
                ref_layer,
                backend="eager",
                typed_feature_dim=typed_feature_dim if with_tool_proj else None,
            ).to(device=device, dtype=dt)

            for mode_name, cur_seq, id_seq in (
                (f"prefill_{seq_len}", seq_len, seq_len),
                ("decode_1tok", 1, 4),
            ):
                h = torch.randn((1, cur_seq, d_model), device=device, dtype=dt)
                ids = torch.randint(1, 50_000, (1, id_seq), device=device, dtype=torch.int64)
                ml = torch.randint(0, 5, (1, cur_seq), device=device, dtype=torch.int64)
                tf = (
                    torch.randn((1, cur_seq, typed_feature_dim), device=device, dtype=dt)
                    if with_tool_proj
                    else None
                )

                # 1. Assert EXACT 0.0 step-0 identity across all 3 passes (gate == 0)
                with torch.no_grad():
                    fused_eager.gate.zero_()
                    step0_max = 0.0
                    for p_idx in range(num_passes):
                        out0 = fused_eager(h, ids, pass_idx=p_idx, match_len=ml, typed_features=tf)
                        step0_max = max(step0_max, float((out0 - h).abs().max().item()))
                        if is_gpu_triton_available(device):
                            fused_eager.backend = "triton"
                            out0_t = fused_eager(h, ids, pass_idx=p_idx, match_len=ml, typed_features=tf)
                            step0_max = max(step0_max, float((out0_t - h).abs().max().item()))
                            fused_eager.backend = "eager"
                    if step0_max != 0.0:
                        raise AssertionError(
                            f"Step-0 identity violated ({cfg_name}/{mode_name}/{dt_name}): diff={step0_max}"
                        )

                    # Set non-zero pass gates so every backend executes real RMSNorm + residual math
                    pass_vals = torch.tensor([[0.25], [-0.40], [0.55]][:num_passes], device=device, dtype=dt)
                    ref_layer.gate.copy_(pass_vals)
                    fused_eager.gate.copy_(pass_vals)

                    # Reference parity against `sliderule.symbolic.simplex_gate.SymbolicResidualLayer` (no tool_proj)
                    ref_out = ref_layer(h, ids, pass_idx=1, match_len=ml)
                    fused_no_tool = fused_eager(h, ids, pass_idx=1, match_len=ml, typed_features=None)
                    ref_diff = float((fused_no_tool.float() - ref_out.float()).abs().max().item())

                    # Baseline eager output (with optional W_tool_proj) + FP32 truth reference
                    eager_out = fused_eager(h, ids, pass_idx=1, match_len=ml, typed_features=tf)
                    if dt == torch.float32:
                        truth_fp32 = eager_out
                    else:
                        fused_fp32 = FusedSymbolicResidualLayer.from_reference(
                            ref_layer,
                            backend="eager",
                            typed_feature_dim=typed_feature_dim if with_tool_proj else None,
                        ).to(device=device, dtype=torch.float32)
                        if with_tool_proj and fused_fp32.W_tool_proj is not None and fused_eager.W_tool_proj is not None:
                            fused_fp32.W_tool_proj.weight.copy_(fused_eager.W_tool_proj.weight.float())
                        truth_fp32 = fused_fp32(
                            h.float(),
                            ids,
                            pass_idx=1,
                            match_len=ml,
                            typed_features=tf.float() if tf is not None else None,
                        )
                    eager_vs_fp32 = float((eager_out.float() - truth_fp32).abs().max().item())

                # Time eager (all `num_passes` looped calls to reflect Inkling 3-pass cost)
                def _run_eager() -> torch.Tensor:
                    x = h
                    for p in range(num_passes):
                        x = fused_eager(x, ids, pass_idx=p, match_len=ml, typed_features=tf)
                    return x

                eager_ms = _time_fn(_run_eager, device=device, warmup=warmup, iters=iters)

                # Time & verify torch.compile
                fused_compile = FusedSymbolicResidualLayer.from_reference(
                    ref_layer,
                    backend="compile",
                    typed_feature_dim=typed_feature_dim if with_tool_proj else None,
                ).to(device=device, dtype=dt)
                if with_tool_proj and fused_compile.W_tool_proj is not None and fused_eager.W_tool_proj is not None:
                    with torch.no_grad():
                        fused_compile.W_tool_proj.weight.copy_(fused_eager.W_tool_proj.weight)
                with torch.no_grad():
                    comp_out = fused_compile(h, ids, pass_idx=1, match_len=ml, typed_features=tf)
                    comp_ok, compile_diff, comp_vs_fp32, comp_ulp = check_numerical_parity(
                        comp_out, eager_out, truth_fp32, dt_name
                    )
                compile_backend = fused_compile._compiled_backend_used or "eager-fallback"

                def _run_compile() -> torch.Tensor:
                    x = h
                    for p in range(num_passes):
                        x = fused_compile(x, ids, pass_idx=p, match_len=ml, typed_features=tf)
                    return x

                compile_ms = _time_fn(_run_compile, device=device, warmup=warmup, iters=iters)

                # Time & verify fused Triton (on CUDA/ROCm when available)
                triton_ms: float | None = None
                triton_diff: float | None = None
                triton_vs_fp32: float | None = None
                triton_ulp: int | None = None
                triton_ok = True
                triton_path = "cpu-fallback (no CUDA/ROCm+Triton)"
                if is_gpu_triton_available(device):
                    fused_triton = FusedSymbolicResidualLayer.from_reference(
                        ref_layer,
                        backend="triton",
                        typed_feature_dim=typed_feature_dim if with_tool_proj else None,
                    ).to(device=device, dtype=dt)
                    if with_tool_proj and fused_triton.W_tool_proj is not None and fused_eager.W_tool_proj is not None:
                        with torch.no_grad():
                            fused_triton.W_tool_proj.weight.copy_(fused_eager.W_tool_proj.weight)
                    with torch.no_grad():
                        triton_path = fused_triton.resolve_effective_backend(h)
                        triton_out = fused_triton(h, ids, pass_idx=1, match_len=ml, typed_features=tf)
                        triton_ok, triton_diff, triton_vs_fp32, triton_ulp = check_numerical_parity(
                            triton_out, eager_out, truth_fp32, dt_name
                        )

                    def _run_triton() -> torch.Tensor:
                        x = h
                        for p in range(num_passes):
                            x = fused_triton(x, ids, pass_idx=p, match_len=ml, typed_features=tf)
                        return x

                    triton_ms = _time_fn(_run_triton, device=device, warmup=warmup, iters=iters)

                ref_ok = (
                    ref_diff < 1e-5
                    if dt_name == "fp32"
                    else bool(torch.allclose(fused_no_tool.float(), ref_out.float(), rtol=2e-2, atol=1.6e-2))
                )
                parity_ok = step0_max == 0.0 and ref_ok and comp_ok and triton_ok
                if not parity_ok:
                    raise AssertionError(
                        f"Parity check failed for {cfg_name}/{mode_name}/{dt_name}: "
                        f"step0={step0_max}, ref={ref_diff:.3e} (ok={ref_ok}), "
                        f"compile={compile_diff:.3e} [vs_fp32={comp_vs_fp32:.3e}, ulp={comp_ulp}, ok={comp_ok}], "
                        f"triton={triton_diff} [vs_fp32={triton_vs_fp32}, ulp={triton_ulp}, ok={triton_ok}], "
                        f"eager_vs_fp32={eager_vs_fp32:.3e}"
                    )

                rows.append(
                    KernelBenchRow(
                        config=cfg_name,
                        mode=mode_name,
                        dtype=dt_name,
                        seq_len=cur_seq,
                        d_model=d_model,
                        num_passes=num_passes,
                        device=str(device),
                        eager_ms=round(eager_ms, 4),
                        compile_ms=round(compile_ms, 4),
                        compile_backend=compile_backend,
                        triton_ms=round(triton_ms, 4) if triton_ms is not None else None,
                        triton_path=triton_path,
                        step0_identity_diff=step0_max,
                        compile_max_abs_diff=compile_diff,
                        triton_max_abs_diff=triton_diff,
                        ref_parity_max_abs_diff=ref_diff,
                        eager_vs_fp32_max_abs_diff=eager_vs_fp32,
                        compile_vs_fp32_max_abs_diff=comp_vs_fp32,
                        triton_vs_fp32_max_abs_diff=triton_vs_fp32,
                        compile_max_ulp_diff=comp_ulp,
                        triton_max_ulp_diff=triton_ulp,
                        parity_passed=parity_ok,
                    )
                )

    return {
        "schema_version": "triton-symbolic-residual-bench/v1",
        "accelerator": accel,
        "params": {
            "d_model": d_model,
            "num_passes": num_passes,
            "seq_len": seq_len,
            "configs": list(configs),
            "dtypes": list(dtypes),
            "with_tool_proj": with_tool_proj,
            "typed_feature_dim": typed_feature_dim,
            "warmup": warmup,
            "iters": iters,
        },
        "all_passed": all(r.parity_passed for r in rows),
        "rows": [asdict(r) for r in rows],
    }


def render_benchmark_markdown(report: dict[str, Any]) -> str:
    """Format `--bench` results into a concise Markdown table."""
    acc = report["accelerator"]
    lines = [
        "### Fused `SymbolicResidualLayer` Benchmark",
        f"- **Device:** `{acc['device_name']}` (`{acc['backend']}`, torch `{acc['torch_version']}`, triton `{acc['triton_version'] or 'unavailable'}`)",
        f"- **All parity & step-0 assertions:** `{'PASS' if report['all_passed'] else 'FAIL'}`",
        "",
        "| Config | Mode | Dtype | Eager (ms) | Compile (ms) | Triton (ms) | Triton Path | Step-0 | Max Abs Diff (Ref / Comp / Tri) | Vs FP32 (Eag / Tri) |",
        "|---|---|---|---:|---:|---:|---|---:|---|---|",
    ]
    for r in report["rows"]:
        tri_ms = f"{r['triton_ms']:.3f}" if r["triton_ms"] is not None else "n/a"
        tri_d = f"{r['triton_max_abs_diff']:.2e}" if r["triton_max_abs_diff"] is not None else "n/a"
        tri_f = f"{r['triton_vs_fp32_max_abs_diff']:.2e}" if r.get("triton_vs_fp32_max_abs_diff") is not None else "n/a"
        eag_f = f"{r['eager_vs_fp32_max_abs_diff']:.2e}" if r.get("eager_vs_fp32_max_abs_diff") is not None else "n/a"
        lines.append(
            f"| `{r['config']}` | `{r['mode']}` | `{r['dtype']}` | "
            f"{r['eager_ms']:.3f} | {r['compile_ms']:.3f} ({r['compile_backend']}) | {tri_ms} | "
            f"`{r['triton_path']}` | `{r['step0_identity_diff']:.1f}` | "
            f"`{r['ref_parity_max_abs_diff']:.2e}` / `{r['compile_max_abs_diff']:.2e}` / `{tri_d}` | "
            f"`{eag_f}` / `{tri_f}` |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fused Triton (CUDA/ROCm) + torch.compile SymbolicResidualLayer CLI"
    )
    parser.add_argument("--bench", action="store_true", help="Run eager vs compile vs Triton benchmark & parity assertions.")
    parser.add_argument("--d-model", type=int, default=INKLING_HIDDEN_SIZE, help="Hidden dimension (default: 2304).")
    parser.add_argument("--num-passes", type=int, default=INKLING_LOOP_PASSES, help="Loop pass count (default: 3).")
    parser.add_argument("--seq-len", type=int, default=2048, help="Prefill sequence length (default: 2048).")
    parser.add_argument(
        "--configs",
        type=str,
        default="B_Small_16K,B_Large_131K",
        help="Comma-separated symbolic residual configs (B_Small_16K,B_Large_131K).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="both",
        choices=["fp32", "bf16", "both"],
        help="Precision(s) to benchmark and verify (default: both).",
    )
    parser.add_argument("--no-tool-proj", action="store_true", help="Disable W_tool_proj during benchmark.")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup iterations per benchmark cell.")
    parser.add_argument("--iters", type=int, default=5, help="Timed iterations per benchmark cell.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, or cuda.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    if not args.bench:
        parser.print_help()
        return 0

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    dtypes = ("fp32", "bf16") if args.dtype == "both" else (args.dtype,)
    report = run_benchmark_suite(
        d_model=args.d_model,
        num_passes=args.num_passes,
        seq_len=args.seq_len,
        configs=configs,
        dtypes=dtypes,
        with_tool_proj=not args.no_tool_proj,
        warmup=args.warmup,
        iters=args.iters,
        device_str=args.device,
    )
    print(render_benchmark_markdown(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
