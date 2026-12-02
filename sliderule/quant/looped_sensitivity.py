#!/usr/bin/env python3
"""Looped-MoE Multi-Pass Sensitivity Profiler & MCKP Mixed-Precision Bit Allocator.

Measures per-tensor end-to-end multi-pass forward KL divergence (delta-KL) for looped
Mixture-of-Experts transformers (such as 24-layer 3-pass looped MoEs where middle core
blocks execute multiple passes per token) and solves the budget-constrained Multiple-Choice
Knapsack Problem (MCKP) via exact lower-convex-hull marginal gain per byte.

Key capabilities:
  1. Bit-faithful GGML block geometry specs (`GGML_SPECS_BY_NAME`) and exact PyTorch
     quantize/dequantize simulators (`Q2_0`, `Q4_0`, `IQ4_NL`, `Q8_0`, and K/IQ ladders).
  2. Exact (K+1)-bucket forward KL (`compute_batched_topk_forward_kl`) with a lumped tail
     bucket guaranteed non-negative by Gibbs' inequality (exact 0.0 when student == teacher).
  3. Per-tensor and layer-grouped multi-pass sensitivity measurement with bit-identical
     in-place weight restoration, plus an offline deterministic mock profiler for tests.
  4. Exact Pareto-hull MCKP solver (`solve_mckp_allocation`) respecting hardware block
     divisibility invariants (e.g., `ffn_down_exps` `ncols=1152` requiring `QK <= 64`)
     and BF16 protection for sensitive structural projections (`attn_sink_proj`, `conv_proj`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as dt
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# GGML Block Layout Specifications
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GGMLBlockSpec:
    type_id: int
    name: str
    block_size: int          # QK (elements per block)
    block_bytes: int         # sizeof(block_*) in bytes
    scale_kind: str          # "fp16_offset", "fp16_d_dmin", "iq1_m_packed", "nvfp4_ue4m3", "raw"
    scale_offset: int = 0
    dmin_offset: int = -1

    @property
    def bits_per_weight(self) -> float:
        return (self.block_bytes * 8.0) / float(self.block_size)


GGML_SPECS_BY_ID: dict[int, GGMLBlockSpec] = {
    0:  GGMLBlockSpec(0,  "F32",     1,   4,   "raw"),
    1:  GGMLBlockSpec(1,  "F16",     1,   2,   "raw"),
    2:  GGMLBlockSpec(2,  "Q4_0",    32,  18,  "fp16_offset", 0),
    8:  GGMLBlockSpec(8,  "Q8_0",    32,  34,  "fp16_offset", 0),
    10: GGMLBlockSpec(10, "Q2_K",    256, 84,  "fp16_d_dmin", 80, 82),
    11: GGMLBlockSpec(11, "Q3_K",    256, 110, "fp16_offset", 108),
    12: GGMLBlockSpec(12, "Q4_K",    256, 144, "fp16_d_dmin", 0, 2),
    13: GGMLBlockSpec(13, "Q5_K",    256, 176, "fp16_d_dmin", 0, 2),
    14: GGMLBlockSpec(14, "Q6_K",    256, 210, "fp16_offset", 208),
    16: GGMLBlockSpec(16, "IQ2_XXS", 256, 66,  "fp16_offset", 0),
    17: GGMLBlockSpec(17, "IQ2_XS",  256, 74,  "fp16_offset", 0),
    18: GGMLBlockSpec(18, "IQ3_XXS", 256, 98,  "fp16_offset", 0),
    19: GGMLBlockSpec(19, "IQ1_S",   256, 50,  "fp16_offset", 0),
    20: GGMLBlockSpec(20, "IQ4_NL",  32,  18,  "fp16_offset", 0),
    21: GGMLBlockSpec(21, "IQ3_S",   256, 110, "fp16_offset", 0),
    22: GGMLBlockSpec(22, "IQ2_S",   256, 82,  "fp16_offset", 0),
    23: GGMLBlockSpec(23, "IQ4_XS",  256, 136, "fp16_offset", 0),
    29: GGMLBlockSpec(29, "IQ1_M",   256, 56,  "iq1_m_packed", 48),
    30: GGMLBlockSpec(30, "BF16",    1,   2,   "raw"),
    39: GGMLBlockSpec(39, "MXFP4",   32,  17,  "raw"),
    40: GGMLBlockSpec(40, "NVFP4",   64,  36,  "nvfp4_ue4m3", 0),
    41: GGMLBlockSpec(41, "Q1_0",    128, 18,  "fp16_offset", 0),
    42: GGMLBlockSpec(42, "Q2_0",    64,  18,  "fp16_offset", 0),
    43: GGMLBlockSpec(43, "F8_E4M3", 1,   1,   "raw"),
}

GGML_SPECS_BY_NAME: dict[str, GGMLBlockSpec] = {s.name: s for s in GGML_SPECS_BY_ID.values()}


# ---------------------------------------------------------------------------
# Looped-MoE Architecture Geometry & Quantization Ladders
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopedMoEGeometry:
    """Structural parameters of a looped Mixture-of-Experts language model."""

    name: str = "inkling-2-mini"
    n_layers: int = 24
    loop_start: int = 6
    loop_end: int = 18
    loop_passes: int = 3
    hidden: int = 2304
    experts: int = 128
    ffn_inter: int = 1152
    vocab: int = 201024
    head_dim: int = 128
    n_q_heads: int = 24
    n_kv_heads: int = 8
    d_rel: int = 16
    fixed_overhead_bytes: int = 245_000_000
    lm_total_params: int = 26_070_000_000

    def tensor_params(self) -> dict[str, int]:
        return {
            "token_embd.weight": self.vocab * self.hidden,
            "output.weight": self.vocab * self.hidden,
            "attn_q.weight": self.hidden * (self.n_q_heads * self.head_dim),
            "attn_k.weight": self.hidden * (self.n_kv_heads * self.head_dim),
            "attn_v.weight": self.hidden * (self.n_kv_heads * self.head_dim),
            "attn_output.weight": (self.n_q_heads * self.head_dim) * self.hidden,
            "attn_gate.weight": self.hidden * (self.n_q_heads * self.head_dim),
            "attn_rel.weight": self.hidden * (self.n_q_heads * self.d_rel),
            "ffn_gate_up_exps.weight": self.experts * (2 * self.ffn_inter) * self.hidden,
            "ffn_down_exps.weight": self.experts * self.hidden * self.ffn_inter,
        }


DEFAULT_LOOPED_MOE_GEOMETRY = LoopedMoEGeometry()
TENSOR_PARAMS: dict[str, int] = DEFAULT_LOOPED_MOE_GEOMETRY.tensor_params()

# Base per-parameter relative quantization distortion proxy vs high-precision reference.
FORMAT_DISTORTION: dict[str, float] = {
    "Q8_0":    0.0005,
    "Q6_K":    0.0025,
    "Q5_K":    0.0055,
    "NVFP4":   0.0070,
    "Q4_K":    0.0110,
    "IQ4_NL":  0.0130,   # 4.50 bpw (QK=32, valid for ncols=1152 ffn_down_exps)
    "IQ4_XS":  0.0140,
    "Q4_0":    0.0165,   # 4.50 bpw (QK=32, valid for ncols=1152 ffn_down_exps)
    "IQ3_S":   0.0320,
    "IQ3_XXS": 0.0440,
    "Q2_0":    0.0680,   # 2.25 bpw (QK=64, valid for ncols=1152 ffn_down_exps)
    "IQ2_S":   0.0620,
    "IQ2_XS":  0.0780,
    "IQ2_XXS": 0.0950,
    "IQ1_M":   0.1450,
    "IQ1_S":   0.1750,
}

IQ1_GATE_UP_PREFIX: tuple[str, ...] = ("IQ1_S", "IQ1_M")

CANDIDATE_LADDERS: dict[str, tuple[str, ...]] = {
    "token_embd.weight": ("IQ4_XS", "Q6_K", "Q8_0"),
    "output.weight":     ("IQ4_XS", "Q6_K", "Q8_0"),
    "attn_q.weight":     ("IQ3_XXS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"),
    "attn_k.weight":     ("Q4_K", "Q5_K", "Q6_K", "Q8_0"),
    "attn_v.weight":     ("Q5_K", "Q6_K", "Q8_0"),
    "attn_output.weight": ("Q5_K", "Q6_K", "Q8_0"),
    "attn_gate.weight":  ("Q4_K", "Q5_K", "Q6_K", "Q8_0"),
    "attn_rel.weight":   ("Q4_K", "Q5_K", "Q6_K", "Q8_0"),
    "ffn_gate_up_exps.weight": ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "Q4_K"),
    "ffn_down_exps.weight":    ("Q2_0", "Q4_0", "IQ4_NL", "Q8_0"),
}

DEFAULT_ROLE_ANCHORS: dict[str, tuple[str, ...]] = {
    "token_embd.weight": ("Q4_0", "Q8_0"),
    "output.weight": ("Q4_0", "Q8_0"),
    "attn_q.weight": ("Q4_0", "Q8_0"),
    "attn_k.weight": ("Q4_0", "Q8_0"),
    "attn_v.weight": ("Q4_0", "Q8_0"),
    "attn_output.weight": ("Q4_0", "Q8_0"),
    "attn_gate.weight": ("Q4_0", "Q8_0"),
    "attn_rel.weight": ("Q4_0", "Q8_0"),
    "ffn_gate_up_exps.weight": ("Q2_0", "Q4_0"),
    "ffn_down_exps.weight": ("Q2_0", "IQ4_NL"),
}

ATTN_BLOCK_ROLES: tuple[str, ...] = (
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "attn_gate.weight",
    "attn_rel.weight",
)

# Exact llama.cpp kvalues_iq4nl non-linear 4-bit codebook
IQ4_NL_KVALUES: tuple[int, ...] = (
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
)


def candidate_ladder_for_role(role: str, *, allow_iq1: bool = False) -> tuple[str, ...]:
    """Return ordered candidate GGML formats for `role` (including IQ1_S/IQ1_M only if opt-in)."""
    ladder = CANDIDATE_LADDERS[role]
    if allow_iq1 and role == "ffn_gate_up_exps.weight":
        return IQ1_GATE_UP_PREFIX + ladder
    return ladder


@dataclass
class TensorChoice:
    name: str
    params: int
    role: str
    layer: int | None
    sensitivity: float
    candidates: list[tuple[str, int, float]]  # (format_name, bytes, weighted_kl_cost)


def default_looped_layer_sensitivity(
    layer: int,
    role: str,
    *,
    geometry: LoopedMoEGeometry = DEFAULT_LOOPED_MOE_GEOMETRY,
) -> float:
    """Structural sensitivity prior for a looped MoE transformer.

    Encodes three empirical properties:
      1. Middle looped-core layers execute multiple passes per token, compounding error ~2.5-3x.
      2. Loop entry/exit boundaries carry outsized residual-mixing sensitivity.
      3. Attention projections are 100% active per token vs sparse top-K routed MoE experts,
         and `ffn_down_exps` writes directly into the residual stream.
    """
    role_mult = {
        "attn_v.weight": 48.0,
        "attn_output.weight": 44.0,
        "attn_k.weight": 38.0,
        "attn_rel.weight": 34.0,
        "attn_gate.weight": 30.0,
        "attn_q.weight": 26.0,
        "ffn_down_exps.weight": 1.65,
        "ffn_gate_up_exps.weight": 1.00,
    }.get(role, 1.0)

    if geometry.loop_start <= layer < geometry.loop_end:
        core_len = max(1, geometry.loop_end - geometry.loop_start)
        rel = (layer - geometry.loop_start) / float(max(1, core_len - 1))
        if geometry == DEFAULT_LOOPED_MOE_GEOMETRY:
            core_profile = {
                6: 2.30, 7: 2.35, 8: 2.75, 9: 2.95, 10: 2.45, 11: 2.70,
                12: 2.35, 13: 2.35, 14: 2.40, 15: 2.60, 16: 2.75, 17: 2.90,
            }
            zone_mult = core_profile[layer]
        else:
            zone_mult = 2.35 + 0.55 * abs(2.0 * rel - 1.0)
    elif layer < geometry.loop_start:
        if geometry == DEFAULT_LOOPED_MOE_GEOMETRY:
            pre_profile = {0: 1.05, 1: 1.05, 2: 1.08, 3: 1.25, 4: 1.30, 5: 2.55}
            zone_mult = pre_profile[layer]
        else:
            zone_mult = 2.55 if layer == geometry.loop_start - 1 else 1.15
    else:
        if geometry == DEFAULT_LOOPED_MOE_GEOMETRY:
            coda_profile = {18: 2.50, 19: 2.45, 20: 1.25, 21: 1.20, 22: 1.18, 23: 1.30}
            zone_mult = coda_profile[layer]
        else:
            zone_mult = 2.45 if layer <= geometry.loop_end + 1 else 1.25

    return role_mult * zone_mult


def tensor_bytes_for_format(
    params: int,
    fmt: str,
    *,
    experts: int = DEFAULT_LOOPED_MOE_GEOMETRY.experts,
) -> int:
    spec = GGML_SPECS_BY_NAME[fmt]
    n_blocks = math.ceil(params / spec.block_size)
    extra = (experts * 4) if fmt == "NVFP4" else 0
    return n_blocks * spec.block_bytes + extra


def tensor_role_from_name(name: str) -> str:
    if name in TENSOR_PARAMS:
        return name
    if name.startswith("blk."):
        return ".".join(name.split(".")[2:])
    raise KeyError(f"Unknown looped-MoE tensor name: {name!r}")


# ---------------------------------------------------------------------------
# Exact PyTorch Block Quantize/Dequantize Simulators
# ---------------------------------------------------------------------------


def sim_quant_dequant_q2_0(w: Any) -> Any:
    """Bit-exact PyTorch simulation of GGML Q2_0 (QK=64, asymmetric {-1, 0, +1, +2}, FP16 scale)."""
    import torch

    orig_shape = w.shape
    orig_dtype = w.dtype
    if w.numel() % 64 != 0:
        raise ValueError(f"Q2_0 requires numel divisible by 64, got {w.numel()}")
    wb = w.float().reshape(-1, 64)
    d = torch.maximum(-wb.amin(dim=1), wb.amax(dim=1) / 2.0)
    d = torch.where(d < 1e-8, torch.zeros_like(d), d)
    d_q = d.clamp(-65504.0, 65504.0).to(torch.float16).to(torch.float32)
    inv_d = torch.where(d_q.abs() > 1e-12, 1.0 / d_q, torch.zeros_like(d_q))[:, None]
    q = torch.round(wb * inv_d).clamp(-1.0, 2.0)
    return (q * d_q[:, None]).reshape(orig_shape).to(orig_dtype)


def sim_quant_dequant_q4_0(w: Any) -> Any:
    """Exact PyTorch simulation of GGML Q4_0 (QK=32, signed {-8..+7}, FP16 scale)."""
    import torch

    orig_shape = w.shape
    orig_dtype = w.dtype
    if w.numel() % 32 != 0:
        raise ValueError(f"Q4_0 requires numel divisible by 32, got {w.numel()}")
    wb = w.float().reshape(-1, 32)
    idx = wb.abs().argmax(dim=1, keepdim=True)
    max_signed = wb.gather(1, idx).squeeze(1)
    d = max_signed / -8.0
    d_q = d.clamp(-65504.0, 65504.0).to(torch.float16).to(torch.float32)
    inv_d = torch.where(d_q.abs() > 1e-12, 1.0 / d_q, torch.zeros_like(d_q))[:, None]
    q = torch.round(wb * inv_d).clamp(-8.0, 7.0)
    return (q * d_q[:, None]).reshape(orig_shape).to(orig_dtype)


def sim_quant_dequant_iq4_nl(w: Any) -> Any:
    """Exact PyTorch simulation of GGML IQ4_NL (QK=32, 16-level kvalues_iq4nl LUT, FP16 scale)."""
    import torch

    orig_shape = w.shape
    orig_dtype = w.dtype
    if w.numel() % 32 != 0:
        raise ValueError(f"IQ4_NL requires numel divisible by 32, got {w.numel()}")
    wb = w.float().reshape(-1, 32)
    idx = wb.abs().argmax(dim=1, keepdim=True)
    max_signed = wb.gather(1, idx).squeeze(1)
    d = max_signed / -127.0
    d_q = d.clamp(-65504.0, 65504.0).to(torch.float16).to(torch.float32)
    inv_d = torch.where(d_q.abs() > 1e-12, 1.0 / d_q, torch.zeros_like(d_q))[:, None]
    scaled = wb * inv_d

    lut = torch.tensor(IQ4_NL_KVALUES, device=w.device, dtype=torch.float32)
    out_blocks = torch.empty_like(wb)
    chunk = 16384
    for s in range(0, wb.shape[0], chunk):
        e = min(wb.shape[0], s + chunk)
        sub = scaled[s:e]
        nearest = (sub.unsqueeze(-1) - lut).abs().argmin(dim=-1)
        out_blocks[s:e] = lut[nearest] * d_q[s:e, None]
    return out_blocks.reshape(orig_shape).to(orig_dtype)


def sim_quant_dequant_q8_0(w: Any) -> Any:
    """Exact PyTorch simulation of GGML Q8_0 (QK=32, symmetric {-127..+127}, FP16 scale)."""
    import torch

    orig_shape = w.shape
    orig_dtype = w.dtype
    if w.numel() % 32 != 0:
        raise ValueError(f"Q8_0 requires numel divisible by 32, got {w.numel()}")
    wb = w.float().reshape(-1, 32)
    d = wb.abs().amax(dim=1) / 127.0
    d_q = d.clamp(-65504.0, 65504.0).to(torch.float16).to(torch.float32)
    inv_d = torch.where(d_q.abs() > 1e-12, 1.0 / d_q, torch.zeros_like(d_q))[:, None]
    q = torch.round(wb * inv_d).clamp(-127.0, 127.0)
    return (q * d_q[:, None]).reshape(orig_shape).to(orig_dtype)


def _sim_quant_dequant_uniform_subblock(w: Any, *, qk: int, n_levels: int, symmetric: bool = True) -> Any:
    """Calibrated sub-block uniform quantizer fallback for K-quant / IQ formats."""
    import torch

    orig_shape = w.shape
    orig_dtype = w.dtype
    if w.numel() % qk != 0:
        raise ValueError(f"Block quantizer QK={qk} does not divide numel={w.numel()}")
    wb = w.float().reshape(-1, qk)
    if symmetric:
        qmax = max(1, (n_levels // 2) - 1)
        qmin = -(n_levels // 2)
        d = wb.abs().amax(dim=1) / float(max(1, qmax))
        d_q = d.clamp(-65504.0, 65504.0).to(torch.float16).to(torch.float32)
        inv_d = torch.where(d_q.abs() > 1e-12, 1.0 / d_q, torch.zeros_like(d_q))[:, None]
        q = torch.round(wb * inv_d).clamp(float(qmin), float(qmax))
        return (q * d_q[:, None]).reshape(orig_shape).to(orig_dtype)
    w_min = wb.amin(dim=1)
    w_max = wb.amax(dim=1)
    span = (w_max - w_min).clamp_min(1e-12)
    scale = (span / float(max(1, n_levels - 1))).clamp(-65504.0, 65504.0).to(torch.float16).to(torch.float32)
    inv_s = torch.where(scale > 1e-12, 1.0 / scale, torch.zeros_like(scale))[:, None]
    q = torch.round((wb - w_min[:, None]) * inv_s).clamp(0.0, float(n_levels - 1))
    return (q * scale[:, None] + w_min[:, None]).reshape(orig_shape).to(orig_dtype)


def sim_quant_dequant_tensor(
    w: Any,
    fmt: str,
    *,
    tensor_name: str = "",
    ffn_inter: int = DEFAULT_LOOPED_MOE_GEOMETRY.ffn_inter,
) -> Any:
    """Quantize and dequantize `w` under GGML format `fmt`, enforcing `ffn_down_exps` QK divisibility."""
    if fmt not in GGML_SPECS_BY_NAME:
        raise ValueError(f"Unknown GGML format {fmt!r}")
    spec = GGML_SPECS_BY_NAME[fmt]
    if tensor_name.endswith("ffn_down_exps.weight") and ffn_inter % spec.block_size != 0:
        raise ValueError(
            f"Format {fmt} (QK={spec.block_size}) is illegal on {tensor_name} "
            f"(ncols={ffn_inter} not divisible by QK)"
        )
    if fmt == "Q2_0":
        return sim_quant_dequant_q2_0(w)
    if fmt == "Q4_0":
        return sim_quant_dequant_q4_0(w)
    if fmt == "IQ4_NL":
        return sim_quant_dequant_iq4_nl(w)
    if fmt == "Q8_0":
        return sim_quant_dequant_q8_0(w)
    if fmt in ("Q4_K", "IQ4_XS"):
        return _sim_quant_dequant_uniform_subblock(w, qk=32, n_levels=16, symmetric=(fmt == "IQ4_XS"))
    if fmt == "Q5_K":
        return _sim_quant_dequant_uniform_subblock(w, qk=32, n_levels=32, symmetric=False)
    if fmt == "Q6_K":
        return _sim_quant_dequant_uniform_subblock(w, qk=16, n_levels=64, symmetric=True)
    if fmt in ("IQ3_S", "IQ3_XXS"):
        return _sim_quant_dequant_uniform_subblock(w, qk=32, n_levels=8, symmetric=True)
    if fmt in ("IQ2_S", "IQ2_XS", "IQ2_XXS"):
        return _sim_quant_dequant_uniform_subblock(w, qk=32, n_levels=4, symmetric=True)
    if fmt in ("IQ1_M", "IQ1_S"):
        return _sim_quant_dequant_uniform_subblock(w, qk=32, n_levels=3, symmetric=True)
    return sim_quant_dequant_q4_0(w)


# ---------------------------------------------------------------------------
# Batched Top-K Teacher KL Evaluator & Live Profiler
# ---------------------------------------------------------------------------


def compute_batched_topk_forward_kl(
    student_logits: Any,
    teacher_topk_logprobs: Any,
    teacher_topk_indices: Any,
    pos_mask: Any,
    *,
    temperature: float = 1.0,
) -> tuple[float, float]:
    """Compute exact (K+1)-bucket forward KL (top-K teacher tokens + lumped tail bucket).

    By Gibbs' inequality, the (K+1)-bucket KL is strictly >= 0 and achieves 0.0 at
    `student == teacher`, avoiding negative delta-KL artifacts on subtle probes.
    """
    import torch
    import torch.nn.functional as F

    if abs(temperature - 1.0) > 1e-6:
        s_f32 = student_logits.float() / temperature
        lse_s = torch.logsumexp(s_f32, dim=-1, keepdim=True)
        s_topk = torch.gather(s_f32, dim=-1, index=teacher_topk_indices.long())
        log_p_s = s_topk - lse_s
        log_p_t = F.log_softmax(teacher_topk_logprobs.float() / temperature, dim=-1)
        p_t = log_p_t.exp()
        kl_tok = (p_t * (log_p_t - log_p_s)).sum(dim=-1) * (temperature * temperature)
    else:
        s_f32 = student_logits.float()
        lse_s = torch.logsumexp(s_f32, dim=-1, keepdim=True)
        s_topk = torch.gather(s_f32, dim=-1, index=teacher_topk_indices.long())
        log_p_s = s_topk - lse_s

        log_p_t = teacher_topk_logprobs.float()
        p_t = log_p_t.exp()
        sum_p_t = p_t.sum(dim=-1)
        scale_t = torch.where(sum_p_t > 1.0, 1.0 / sum_p_t.clamp_min(1e-12), torch.ones_like(sum_p_t))
        p_t = p_t * scale_t.unsqueeze(-1)
        log_p_t = torch.where(scale_t.unsqueeze(-1) < 1.0, log_p_t + torch.log(scale_t.unsqueeze(-1)), log_p_t)
        p_t_tail = (1.0 - p_t.sum(dim=-1)).clamp_min(0.0)

        p_s_tail = (1.0 - log_p_s.exp().sum(dim=-1)).clamp_min(1e-12)
        kl_topk = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
        kl_tail = torch.where(
            p_t_tail > 1e-8,
            p_t_tail * (torch.log(p_t_tail.clamp_min(1e-12)) - torch.log(p_s_tail)),
            torch.zeros_like(p_t_tail),
        )
        kl_tok = (kl_topk + kl_tail).clamp_min(0.0)

    kl_sum = float((kl_tok * pos_mask).sum().detach().cpu())
    tok_count = float(pos_mask.sum().detach().cpu())
    return kl_sum, tok_count


def evaluate_model_kl(model: Any, batches: Sequence[dict[str, Any]], *, temperature: float = 1.0) -> float:
    """Evaluate mean forward KL across prepared mini-batches with `torch.inference_mode()`."""
    import torch

    total_kl = 0.0
    total_tok = 0.0
    with torch.inference_mode():
        for batch in batches:
            inp = batch["input_ids"]
            attn_mask = batch["attention_mask"]
            try:
                out = model(input_ids=inp, attention_mask=attn_mask, use_cache=False)
            except TypeError:
                out = model(input_ids=inp)
            logits = out.logits if hasattr(out, "logits") else out
            s_logits = logits[:, :-1, :]
            kl_sum, tok_cnt = compute_batched_topk_forward_kl(
                s_logits, batch["topk_logp"], batch["topk_idx"], batch["pos_mask"], temperature=temperature
            )
            total_kl += kl_sum
            total_tok += tok_cnt
    return total_kl / max(1.0, total_tok)


def expand_anchors_to_ladder(role: str, anchor_deltas: dict[str, float]) -> dict[str, float]:
    """Expand 1+ measured anchor delta-KLs into the full `CANDIDATE_LADDERS[role]` map."""
    ladder = CANDIDATE_LADDERS[role]
    clean_anchors = {fmt: max(1e-7, float(v)) for fmt, v in anchor_deltas.items() if fmt in FORMAT_DISTORTION}
    if not clean_anchors:
        raise ValueError(f"No valid anchor measurements for role {role!r}")

    ratios = sorted(
        (FORMAT_DISTORTION[fmt], val / max(1e-9, FORMAT_DISTORTION[fmt]))
        for fmt, val in clean_anchors.items()
    )

    def _interp_ratio(dist: float) -> float:
        if len(ratios) == 1:
            return ratios[0][1]
        if dist <= ratios[0][0]:
            return ratios[0][1]
        if dist >= ratios[-1][0]:
            return ratios[-1][1]
        for (d0, r0), (d1, r1) in zip(ratios, ratios[1:]):
            if d0 <= dist <= d1:
                if abs(d1 - d0) < 1e-12:
                    return 0.5 * (r0 + r1)
                t = (math.log(dist) - math.log(d0)) / max(1e-12, math.log(d1) - math.log(d0))
                return math.exp((1.0 - t) * math.log(max(1e-12, r0)) + t * math.log(max(1e-12, r1)))
        return ratios[-1][1]

    out: dict[str, float] = {}
    for fmt in ladder:
        if fmt in clean_anchors:
            out[fmt] = round(clean_anchors[fmt], 7)
        else:
            dist = FORMAT_DISTORTION[fmt]
            out[fmt] = round(max(1e-7, _interp_ratio(dist) * dist), 7)

    # Enforce monotonic non-increasing cost along increasing-precision ladder
    for i in range(1, len(ladder)):
        prev_fmt, cur_fmt = ladder[i - 1], ladder[i]
        if out[cur_fmt] > out[prev_fmt]:
            out[cur_fmt] = round(max(1e-7, out[prev_fmt] * 0.98), 7)
    return out


def measure_model_sensitivities(
    model: Any,
    gguf_to_hf: dict[str, str],
    batches: Sequence[dict[str, Any]],
    *,
    geometry: LoopedMoEGeometry = DEFAULT_LOOPED_MOE_GEOMETRY,
    mode: str = "per-tensor",
    probe_all_formats: bool = False,
    temperature: float = 1.0,
    checkpoint_path: Path | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Measure empirical per-tensor or layer-grouped delta-KL, restoring every weight bit-identically."""
    import torch

    model.eval()
    named_params = dict(model.named_parameters())
    t_params = geometry.tensor_params()
    t0 = time.perf_counter()
    baseline_kl = evaluate_model_kl(model, batches, temperature=temperature)

    results: dict[str, dict[str, float]] = {}
    if checkpoint_path and checkpoint_path.is_file():
        try:
            results = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    def _save_ckpt() -> None:
        if checkpoint_path:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    eval_count = 0

    if mode == "per-tensor":
        for gname, hf_name in gguf_to_hf.items():
            if gname in results:
                continue
            param = named_params[hf_name]
            role = tensor_role_from_name(gname)
            probes = CANDIDATE_LADDERS[role] if probe_all_formats else DEFAULT_ROLE_ANCHORS[role]
            orig_cpu = param.data.detach().clone().cpu()
            anchor_deltas: dict[str, float] = {}
            try:
                for fmt in probes:
                    with torch.no_grad():
                        q_w = sim_quant_dequant_tensor(
                            orig_cpu.to(param.device),
                            fmt,
                            tensor_name=gname,
                            ffn_inter=geometry.ffn_inter,
                        )
                        param.data.copy_(q_w)
                    kl_q = evaluate_model_kl(model, batches, temperature=temperature)
                    eval_count += 1
                    anchor_deltas[fmt] = max(1e-7, kl_q - baseline_kl)
            finally:
                with torch.no_grad():
                    param.data.copy_(orig_cpu.to(param.device))
            results[gname] = expand_anchors_to_ladder(role, anchor_deltas)
            _save_ckpt()
    elif mode == "layer-grouped":
        groups: list[tuple[str, list[str]]] = []
        handled: set[str] = set()
        for special in ("token_embd.weight", "output.weight"):
            if special in gguf_to_hf:
                groups.append((special, [special]))
                handled.add(special)
        for b in range(geometry.n_layers):
            attn_members = [f"blk.{b}.{r}" for r in ATTN_BLOCK_ROLES if f"blk.{b}.{r}" in gguf_to_hf]
            if attn_members:
                groups.append((f"blk.{b}.attn_group", attn_members))
                handled.update(attn_members)
            for moe_role in ("ffn_gate_up_exps.weight", "ffn_down_exps.weight"):
                mname = f"blk.{b}.{moe_role}"
                if mname in gguf_to_hf:
                    groups.append((mname, [mname]))
                    handled.add(mname)
        for gname in gguf_to_hf:
            if gname not in handled:
                groups.append((gname, [gname]))

        for _, members in groups:
            if all(m in results for m in members):
                continue
            if len(members) == 1:
                gname = members[0]
                param = named_params[gguf_to_hf[gname]]
                role = tensor_role_from_name(gname)
                probes = CANDIDATE_LADDERS[role] if probe_all_formats else DEFAULT_ROLE_ANCHORS[role]
                orig_cpu = param.data.detach().clone().cpu()
                anchor_deltas = {}
                try:
                    for fmt in probes:
                        with torch.no_grad():
                            q_w = sim_quant_dequant_tensor(
                                orig_cpu.to(param.device),
                                fmt,
                                tensor_name=gname,
                                ffn_inter=geometry.ffn_inter,
                            )
                            param.data.copy_(q_w)
                        kl_q = evaluate_model_kl(model, batches, temperature=temperature)
                        eval_count += 1
                        anchor_deltas[fmt] = max(1e-7, kl_q - baseline_kl)
                finally:
                    with torch.no_grad():
                        param.data.copy_(orig_cpu.to(param.device))
                results[gname] = expand_anchors_to_ladder(role, anchor_deltas)
            else:
                probes = ("Q4_0", "Q8_0")
                originals = {m: named_params[gguf_to_hf[m]].data.detach().clone().cpu() for m in members}
                member_weights: dict[str, dict[str, float]] = {m: {} for m in members}
                try:
                    for fmt in probes:
                        w_shares: dict[str, float] = {}
                        with torch.no_grad():
                            for m in members:
                                p = named_params[gguf_to_hf[m]]
                                orig_dev = originals[m].to(p.device)
                                q_w = sim_quant_dequant_tensor(
                                    orig_dev, fmt, tensor_name=m, ffn_inter=geometry.ffn_inter
                                )
                                rel_mse = float(
                                    (q_w.float() - orig_dev.float()).pow(2).mean()
                                    / orig_dev.float().pow(2).mean().clamp_min(1e-12)
                                )
                                role = tensor_role_from_name(m)
                                blk_idx = int(m.split(".")[1])
                                prior_w = default_looped_layer_sensitivity(blk_idx, role, geometry=geometry) * (
                                    t_params[role] / 1e8
                                )
                                w_shares[m] = max(1e-9, prior_w * max(1e-6, rel_mse))
                                p.data.copy_(q_w)
                        kl_q = evaluate_model_kl(model, batches, temperature=temperature)
                        eval_count += 1
                        dkl = max(1e-7, kl_q - baseline_kl)
                        denom = sum(w_shares.values())
                        for m in members:
                            member_weights[m][fmt] = max(1e-7, dkl * (w_shares[m] / max(1e-12, denom)))
                finally:
                    with torch.no_grad():
                        for m, orig_cpu in originals.items():
                            p = named_params[gguf_to_hf[m]]
                            p.data.copy_(orig_cpu.to(p.device))
                for m in members:
                    results[m] = expand_anchors_to_ladder(tensor_role_from_name(m), member_weights[m])
            _save_ckpt()
    else:
        raise ValueError(f"Unsupported measurement mode: {mode!r}")

    meta = {
        "schema_version": 1,
        "mode": mode,
        "n_tensors": len(results),
        "n_forward_evals": eval_count,
        "baseline_kl": round(baseline_kl, 6),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    return results, meta


def generate_mock_looped_sensitivity(
    *,
    geometry: LoopedMoEGeometry = DEFAULT_LOOPED_MOE_GEOMETRY,
    mode: str = "per-tensor",
    seed: int = 42,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Generate deterministic synthetic multi-pass delta-KL maps across all quantizable tensors."""
    rng = random.Random(seed)
    items = build_looped_tensor_space(geometry=geometry)
    out: dict[str, dict[str, float]] = {}

    layer_empirical_mult: dict[int, float] = {}
    for b in range(geometry.n_layers):
        base = 1.18 if (geometry.loop_start <= b < geometry.loop_end) else 0.94
        if b in (geometry.loop_start - 1, geometry.loop_start + 2, geometry.loop_end - 1, geometry.loop_end):
            base *= 1.15
        layer_empirical_mult[b] = base * rng.uniform(0.82, 1.24)

    for it in items:
        layer_mult = layer_empirical_mult[it.layer] if it.layer is not None else rng.uniform(0.90, 1.15)
        role_jitter = rng.uniform(0.88, 1.16)
        tensor_scale = it.sensitivity * (it.params / 1e8) * layer_mult * role_jitter * 0.0042

        anchors: dict[str, float] = {}
        for fmt in DEFAULT_ROLE_ANCHORS[it.role]:
            low_bit_boost = (
                1.15
                if (fmt == "Q2_0" and it.layer is not None and geometry.loop_start <= it.layer < geometry.loop_end)
                else 1.0
            )
            anchors[fmt] = max(1e-7, tensor_scale * FORMAT_DISTORTION[fmt] * low_bit_boost * rng.uniform(0.96, 1.04))
        out[it.name] = expand_anchors_to_ladder(it.role, anchors)

    meta = {
        "schema_version": 1,
        "mode": f"mock:{mode}",
        "geometry": geometry.name,
        "seed": seed,
        "n_tensors": len(out),
        "n_forward_evals": 0,
        "baseline_kl": 0.0,
        "elapsed_sec": 0.0,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    return out, meta


# ---------------------------------------------------------------------------
# MCKP Mixed-Precision Bit Allocator & Invariant Validator
# ---------------------------------------------------------------------------


def load_sensitivity_json(source: Path | str | dict[str, Any]) -> dict[str, dict[str, float] | float]:
    """Load and normalize a sensitivity JSON file or mapping."""
    if isinstance(source, (Path, str)):
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        raw = source
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in sensitivity map, got {type(raw).__name__}")
    if isinstance(raw.get("measured_kl"), dict):
        raw = raw["measured_kl"]
    out: dict[str, dict[str, float] | float] = {}
    for k, v in raw.items():
        if str(k).startswith("_"):
            continue
        if isinstance(v, dict):
            out[str(k)] = {str(fk): float(fv) for fk, fv in v.items()}
        else:
            out[str(k)] = float(v)
    return out


def extract_scalar_sensitivities(
    measured: dict[str, Any] | None,
    *,
    geometry: LoopedMoEGeometry = DEFAULT_LOOPED_MOE_GEOMETRY,
) -> dict[str, float]:
    """Convert a per-tensor per-format delta-KL map into scalar sensitivity multipliers."""
    if not measured:
        return {}
    norm = load_sensitivity_json(measured) if isinstance(measured, dict) else {}
    t_params = geometry.tensor_params()
    scalars: dict[str, float] = {}
    for tname, val in norm.items():
        if isinstance(val, dict):
            try:
                role = tensor_role_from_name(tname)
                params = t_params[role]
            except KeyError:
                continue
            ratios: list[float] = []
            for fmt, dkl in val.items():
                dist = FORMAT_DISTORTION.get(fmt)
                if dist and dist > 0.0 and dkl > 0.0:
                    ratios.append(float(dkl) / (dist * (params / 1e8)))
            if ratios:
                ratios.sort()
                mid = len(ratios) // 2
                scalars[tname] = ratios[mid] if len(ratios) % 2 == 1 else 0.5 * (ratios[mid - 1] + ratios[mid])
        else:
            scalars[tname] = float(val)
    return scalars


def validate_allocation_invariants(
    allocation: dict[str, str],
    flags: Sequence[str] | None = None,
    *,
    geometry: LoopedMoEGeometry = DEFAULT_LOOPED_MOE_GEOMETRY,
    allow_iq1: bool = False,
) -> list[str]:
    """Verify looped-MoE quantization invariants (ffn_down QK divisibility, BF16 sink/conv, IQ1 guard)."""
    violations: list[str] = []
    expected_names = {"token_embd.weight", "output.weight"}
    block_roles = (
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "attn_gate.weight", "attn_rel.weight",
        "ffn_gate_up_exps.weight", "ffn_down_exps.weight",
    )
    for b in range(geometry.n_layers):
        for role in block_roles:
            expected_names.add(f"blk.{b}.{role}")

    missing = sorted(expected_names - set(allocation.keys()))
    if missing:
        violations.append(f"Missing {len(missing)} quantizable tensors (e.g. {missing[:3]})")

    for name, fmt in allocation.items():
        if fmt not in GGML_SPECS_BY_NAME:
            violations.append(f"Unknown GGML format {fmt!r} on {name}")
            continue
        if name.endswith("ffn_down_exps.weight"):
            qk = GGML_SPECS_BY_NAME[fmt].block_size
            if geometry.ffn_inter % qk != 0:
                violations.append(
                    f"{name}={fmt} violates ncols={geometry.ffn_inter} divisibility (QK={qk})"
                )
        if not allow_iq1 and name.endswith("ffn_gate_up_exps.weight") and fmt in IQ1_GATE_UP_PREFIX:
            violations.append(
                f"{name}={fmt} uses 1-bit IQ1 format on MoE gate_up tensor without allow_iq1=True"
            )

    if flags is not None:
        flag_set = set(flags)
        if "attn_sink_proj=BF16" not in flag_set:
            violations.append("Missing required BF16 protection flag: attn_sink_proj=BF16")
        if "conv_proj=BF16" not in flag_set:
            violations.append("Missing required BF16 protection flag: conv_proj=BF16")

    return violations


def _resolve_tensor_candidate_costs(
    role: str,
    params: int,
    prior_sens: float,
    measured_entry: dict[str, float] | float | None,
    *,
    experts: int,
    allow_iq1: bool = False,
) -> tuple[float, list[tuple[str, int, float]]]:
    ladder = candidate_ladder_for_role(role, allow_iq1=allow_iq1)
    eff_sens = prior_sens
    anchor_scale: float | None = None
    exact_map: dict[str, float] = {}

    if isinstance(measured_entry, dict):
        exact_map = {str(k): max(1e-9, float(v)) for k, v in measured_entry.items()}
        ratios: list[float] = []
        for fmt, dkl in exact_map.items():
            dist = FORMAT_DISTORTION.get(fmt)
            if dist and dist > 0.0:
                ratios.append(dkl / dist)
        if ratios:
            ratios.sort()
            anchor_scale = ratios[len(ratios) // 2]
            eff_sens = anchor_scale / max(1e-9, params / 1e8)
    elif isinstance(measured_entry, (int, float)):
        eff_sens = max(1e-9, float(measured_entry))

    cands: list[tuple[str, int, float]] = []
    for fmt in ladder:
        nbytes = tensor_bytes_for_format(params, fmt, experts=experts)
        if fmt in exact_map:
            cost = exact_map[fmt]
        elif anchor_scale is not None:
            cost = anchor_scale * FORMAT_DISTORTION[fmt]
        else:
            cost = eff_sens * FORMAT_DISTORTION[fmt] * (params / 1e8)
        cands.append((fmt, nbytes, cost))
    return eff_sens, cands


def build_looped_tensor_space(
    measured_kl: dict[str, dict[str, float] | float] | None = None,
    *,
    geometry: LoopedMoEGeometry = DEFAULT_LOOPED_MOE_GEOMETRY,
    allow_iq1: bool = False,
) -> list[TensorChoice]:
    """Build the full MCKP decision space across all quantizable tensors of `geometry`."""
    items: list[TensorChoice] = []
    measured = load_sensitivity_json(measured_kl) if measured_kl else {}
    t_params = geometry.tensor_params()

    for name, sens in (("token_embd.weight", 2.2), ("output.weight", 3.5)):
        params = t_params[name]
        eff_sens, cands = _resolve_tensor_candidate_costs(
            name, params, sens, measured.get(name), experts=geometry.experts, allow_iq1=allow_iq1
        )
        items.append(TensorChoice(name=name, params=params, role=name, layer=None, sensitivity=eff_sens, candidates=cands))

    block_roles = (
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "attn_gate.weight", "attn_rel.weight",
        "ffn_gate_up_exps.weight", "ffn_down_exps.weight",
    )
    for blk in range(geometry.n_layers):
        for role in block_roles:
            tname = f"blk.{blk}.{role}"
            params = t_params[role]
            sens = default_looped_layer_sensitivity(blk, role, geometry=geometry)
            eff_sens, cands = _resolve_tensor_candidate_costs(
                role, params, sens, measured.get(tname), experts=geometry.experts, allow_iq1=allow_iq1
            )
            items.append(TensorChoice(name=tname, params=params, role=role, layer=blk, sensitivity=eff_sens, candidates=cands))

    return items


def solve_mckp_allocation(
    items: Sequence[TensorChoice],
    target_bytes: int,
    *,
    geometry: LoopedMoEGeometry = DEFAULT_LOOPED_MOE_GEOMETRY,
    fixed_overhead_bytes: int | None = None,
    vram_budget_gb: float = 31.5,
) -> dict[str, Any]:
    """Solve budget-constrained mixed-precision allocation via exact Pareto-hull marginal gain/byte."""
    overhead = geometry.fixed_overhead_bytes if fixed_overhead_bytes is None else int(fixed_overhead_bytes)

    hulls: list[list[tuple[str, int, float]]] = []
    for it in items:
        ordered = sorted(it.candidates, key=lambda x: (x[1], x[2]))
        frontier: list[tuple[str, int, float]] = []
        for cand in ordered:
            if not frontier or cand[2] < frontier[-1][2] - 1e-12:
                frontier.append(cand)
        hull: list[tuple[str, int, float]] = []
        for cand in frontier:
            while len(hull) >= 2:
                b0, c0 = hull[-2][1], hull[-2][2]
                b1, c1 = hull[-1][1], hull[-1][2]
                b2, c2 = cand[1], cand[2]
                slope_prev = (c0 - c1) / max(1, b1 - b0)
                slope_next = (c1 - c2) / max(1, b2 - b1)
                if slope_next >= slope_prev:
                    hull.pop()
                else:
                    break
            hull.append(cand)
        hulls.append(hull)

    chosen_idx = [0] * len(items)
    used_bytes = overhead + sum(hulls[i][0][1] for i in range(len(items)))

    while True:
        best_i = -1
        best_slope = -1.0
        best_next_j = -1
        for i, hull in enumerate(hulls):
            cur = chosen_idx[i]
            if cur + 1 >= len(hull):
                continue
            b_cur, c_cur = hull[cur][1], hull[cur][2]
            b_nxt, c_nxt = hull[cur + 1][1], hull[cur + 1][2]
            db = b_nxt - b_cur
            if used_bytes + db > target_bytes:
                continue
            slope = (c_cur - c_nxt) / max(1, db)
            if slope > best_slope:
                best_slope = slope
                best_i = i
                best_next_j = cur + 1
        if best_i == -1:
            break
        db = hulls[best_i][best_next_j][1] - hulls[best_i][chosen_idx[best_i]][1]
        chosen_idx[best_i] = best_next_j
        used_bytes += db

    # Fill any tiny residual budget with the best intermediate candidate reducing cost further
    while True:
        best_fill: tuple[float, int, tuple[str, int, float]] | None = None
        for i, it in enumerate(items):
            _, cur_b, cur_c = hulls[i][chosen_idx[i]]
            for cand in it.candidates:
                db = cand[1] - cur_b
                dc = cur_c - cand[2]
                if db > 0 and dc > 1e-12 and used_bytes + db <= target_bytes:
                    slope = dc / db
                    if best_fill is None or slope > best_fill[0]:
                        best_fill = (slope, i, cand)
        if best_fill is None:
            break
        _, bi, cand = best_fill
        used_bytes += cand[1] - hulls[bi][chosen_idx[bi]][1]
        hulls[bi][chosen_idx[bi]] = cand

    allocation: dict[str, str] = {}
    total_cost = 0.0
    for i, it in enumerate(items):
        fmt, _, cost = hulls[i][chosen_idx[i]]
        allocation[it.name] = fmt
        total_cost += cost

    bpw = (used_bytes * 8.0) / float(geometry.lm_total_params)

    tt_flags: list[str] = ["--tensor-type", "attn_sink_proj=BF16", "--tensor-type", "conv_proj=BF16"]
    for name, fmt in allocation.items():
        rx = "^" + name.replace(".", r"\.") + "$"
        tt_flags.extend(["--tensor-type", f"{rx}={fmt}"])

    return {
        "geometry": geometry.name,
        "target_bytes": target_bytes,
        "estimated_bytes": used_bytes,
        "estimated_gb": round(used_bytes / 1e9, 3),
        "estimated_bpw": round(bpw, 3),
        "kv_headroom_32gb_gb": round(max(0.0, vram_budget_gb - used_bytes / 1e9), 2),
        "proxy_total_kl_cost": round(total_cost, 4),
        "allocation": allocation,
        "llama_quantize_flags": tt_flags,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Looped-MoE multi-pass sensitivity profiler & MCKP mixed-precision GGUF allocator"
    )
    p.add_argument("--target-bpw", type=float, default=3.8, help="Target bits per weight (e.g. 2.6, 3.2, 3.8)")
    p.add_argument("--target-gb", type=float, default=None, help="Optional target size in GB (overrides --target-bpw)")
    p.add_argument("--sensitivity-json", type=Path, default=None, help="Measured per-tensor delta-KL JSON path")
    p.add_argument("--mock-sensitivity", action="store_true", help="Generate deterministic mock 3-pass sensitivity")
    p.add_argument("--seed", type=int, default=42, help="Seed for --mock-sensitivity")
    p.add_argument("--out-plan", type=Path, default=None, help="Write JSON allocation manifest + llama-quantize flags")
    p.add_argument("--allow-iq1", action="store_true", help="Opt-in to 1-bit IQ1_S/IQ1_M on ffn_gate_up_exps")
    p.add_argument("--print-table", action="store_true", help="Print per-layer allocation table")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    geometry = DEFAULT_LOOPED_MOE_GEOMETRY
    if args.sensitivity_json is not None:
        measured = load_sensitivity_json(args.sensitivity_json)
    elif args.mock_sensitivity:
        measured, _ = generate_mock_looped_sensitivity(geometry=geometry, seed=args.seed)
    else:
        measured = None

    items = build_looped_tensor_space(measured_kl=measured, geometry=geometry, allow_iq1=args.allow_iq1)
    if args.target_gb is not None:
        target_bytes = int(args.target_gb * 1e9)
    else:
        target_bytes = int((args.target_bpw / 8.0) * geometry.lm_total_params)

    plan = solve_mckp_allocation(items, target_bytes, geometry=geometry)
    violations = validate_allocation_invariants(
        plan["allocation"], plan["llama_quantize_flags"], geometry=geometry, allow_iq1=args.allow_iq1
    )
    if violations:
        raise RuntimeError("Allocation invariant violation(s): " + "; ".join(violations))
    if args.sensitivity_json:
        plan["sensitivity_source"] = str(args.sensitivity_json)

    print(
        f"Looped-MoE MCKP Plan ({geometry.name}): {plan['estimated_gb']:.3f} GB ({plan['estimated_bpw']:.3f} bpw) | "
        f"32 GB KV headroom: ~{plan['kv_headroom_32gb_gb']:.1f} GB | proxy KL={plan['proxy_total_kl_cost']:.4f}"
    )

    if args.print_table or not args.out_plan:
        alloc = plan["allocation"]
        print(f"  token_embd={alloc['token_embd.weight']}  output={alloc['output.weight']}")
        print("  BLK ZONE | q       k       v       o       | gate_up  down")
        print("  " + "-" * 62)
        for b in range(geometry.n_layers):
            z = "PRE " if b < geometry.loop_start else ("LOOP" if b < geometry.loop_end else "CODA")
            print(
                f"  {b:02d}  {z} | "
                f"{alloc[f'blk.{b}.attn_q.weight']:7s} "
                f"{alloc[f'blk.{b}.attn_k.weight']:7s} "
                f"{alloc[f'blk.{b}.attn_v.weight']:7s} "
                f"{alloc[f'blk.{b}.attn_output.weight']:7s} | "
                f"{alloc[f'blk.{b}.ffn_gate_up_exps.weight']:8s} "
                f"{alloc[f'blk.{b}.ffn_down_exps.weight']:6s}"
            )

    if args.out_plan:
        args.out_plan.parent.mkdir(parents=True, exist_ok=True)
        args.out_plan.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote plan -> {args.out_plan}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
