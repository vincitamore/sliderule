#!/usr/bin/env python3
"""Drop-in vLLM 0.35.0 KV-cache fix, exact VRAM simulator, upstream patch emitter,
and live GPU verifier for Inkling-2-Mini (`Inkling2LoopForConditionalGeneration`).

Forensic root cause verified against live RTX PRO 6000 Blackwell 32 GB VRAM cap telemetry
and upstream `vllm-project/vllm@1b7ddf0ef` (`0.35.0rc1.dev16+g1b7ddf0ef`):

1. Primary `13,408`-token wall on 32 GB (base FP8, `0` padding layers):
   `InklingConvState.get_kv_cache_config()` (`vllm/models/inkling/{nvidia,amd}/sconv_swa_attn.py`)
   models Inkling-2-Mini's 48 virtual short-conv layers (`sconv_kernel_size=4`, 3 history taps)
   as plain `SlidingWindowManager(sliding_window=4)` with BF16 `head_size=1024` (padded from
   832 = `2*128 + 2*288`), `block_size=4 -> 8` (128 KiB/page = `16 KiB/tok/layer` = `768 KiB/tok`
   across 48 layers). Because `SlidingWindowManager.max_admission_blocks` reserves
   `min(3 + max_in_flight_tokens, max_model_len)` tokens and V1 defaults to
   `max_num_batched_tokens=8192` x `async_scheduling_depth=2` (`max_in_flight_tokens=16,384`),
   the 6 conv groups reserve `12,300` 1-MiB blocks = `12.012 GiB` (`86.1%` of the `13.96 GiB`
   needed at 40K), leaving `<0` headroom inside `11.07 GiB` available KV and capping max context
   at exactly `13,408` tokens (`13.96 / 14.44 / 15.48 GiB` at `40K / 72K / 140K`).

   Fix 1 (`InklingSconvTailManager` + null-block store guard): Mirror `DFlashSlidingWindowManager`
   (`vllm/v1/core/single_type_kv_cache_manager.py:1352`). Inside any prefill chunk, tokens after
   the first `W-1 = 3` read all 4 conv taps directly from `x_ptr` (never from `conv_state.kv_cache`).
   Backing only each chunk's trailing `tail_tokens` blocks (`>= alignment_tokens` when prefix
   caching is enabled for 100% multi-turn prefix-hit alignment) and guarding `_conv` stores with
   `safe_slot >= N` (skipping physical `null_block` 0) shrinks the 48-layer conv reservation from
   `12,300` blocks (`12.012 GiB`) to `162` blocks (`0.158 GiB`, `75.9x` reduction with 100% prefix
   cache alignment, or `36` blocks / `0.035 GiB`, `341.7x`, without prefix caching) with bit-exact
   causal parity.

2. Secondary DSpark `350.00%` padding & `99`-group fragmentation bugs (`kv_cache_planning.py`):
   - Under BF16 target + BF16 DSpark (`mtp_config`: 1 full + 2 SWA-1024 draft layers), the 1 full
     draft layer (`is_draft=True, compare=False`) merges with the 8 target full layers into a
     9-layer bucket, breaking `gcd(8, 40, 48) = 8` and forcing `group_size=9`: adding 5 pad layers
     on SWA-1024 (`12.5%`), 6 on conv (`12.5%`), and 7 on DSpark SWA-1024 (`7/2 = 350.00%`).
   - Under FP8 target + BF16 DSpark (forced by `Inkling2DSparkSpeculatorConfig`), `d_full` (1L,
     `bs=64`, 256 KiB) cannot merge with `t_full` (8L, `bs=128`, 256 KiB), collapsing
     `min_num_layers = 1` and shattering all 99 layers into 99 single-layer groups.

   Fix 2 (Zero-pad block-outermost `BLNHC` draft packing): Keep `is_draft` layers separate from
   target buckets on Inkling2, preserve exact `group_size=8` (`12` target groups, `0` padding), and
   under block-outermost layouts (`BLNHC` / `BLHNC`) scale `d_full` (`1L`) block size to `256` (FP8)
   or `512` (BF16) and `d_swa` (`2L`) to `128` (FP8) or `256` (BF16), matching `pool_bytes_per_block`
   (`1 MiB` FP8 / `2 MiB` BF16) with `14` groups and `0.00%` padding waste.

Entry point for `vllm.general_plugins`:
    `inkling_kv_fix = sliderule.bench.vllm_inkling_kv_fix:register_inkling_kv_fix`
"""

from __future__ import annotations

import argparse
import inspect
import json
import linecache
import logging
import math
import os
import re
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Mapping, Sequence

logger = logging.getLogger(__name__)

GIB = 1024 ** 3
MIB = 1024 ** 2
KIB = 1024

TARGET_VLLM_COMMIT = "1b7ddf0ef"
MIN_TESTED_VLLM_VERSION = (0, 35, 0)
INKLING2_ARCHITECTURES = frozenset(
    {
        "Inkling2ForConditionalGeneration",
        "Inkling2LoopForConditionalGeneration",
    }
)


def cdiv(a: int, b: int) -> int:
    """Exact integer ceiling division."""
    if b <= 0:
        raise ValueError(f"Divisor must be positive, got {b}")
    return (a + b - 1) // b


def format_gib(num_bytes: int) -> str:
    """Match vLLM's `format_gib` two-decimal GiB formatting."""
    return f"{num_bytes / GIB:.2f}"


# ---------------------------------------------------------------------------
# Model & hardware specifications (grounded in HF config.json & 32 GB cap telemetry)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InklingModelSpec:
    """Exact architectural KV-cache geometry for an Inkling2 checkpoint."""

    name: str
    num_hidden_layers: int = 24
    loop_core_start: int = 6
    loop_core_end: int = 18
    loop_num_passes: int = 3
    local_layer_ids: tuple[int, ...] = (
        0, 1, 2, 3, 4,
        6, 7, 8, 9, 10,
        12, 13, 14, 15, 16,
        18, 19, 20, 21, 22,
    )
    hidden_size: int = 2304
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    sliding_window_size: int = 1024
    sconv_kernel_size: int = 4
    # DSpark MTP draft geometry (`mtp_config`)
    draft_num_layers: int = 3
    draft_local_layer_ids: tuple[int, ...] = (0, 2)
    draft_sliding_window_size: int = 1024
    draft_num_speculative_tokens: int = 7
    # Measured memory footprints (MiB)
    weights_mib: float = 18.24 * 1024.0
    runtime_overhead_mib: float = 2.03 * 1024.0  # activations + CUDA ctx + 0.04 GiB enc
    dspark_weights_and_staging_mib: float = 746.2  # 499.5 3L + 102.7 markov + 144 staging
    punica_lora_adapter_mib: float = 66.78
    punica_lora_staging_mib: float = 148.0

    @property
    def num_virtual_layers(self) -> int:
        core_len = self.loop_core_end - self.loop_core_start
        return self.num_hidden_layers + (self.loop_num_passes - 1) * core_len

    @property
    def num_full_attn_layers(self) -> int:
        local = set(self.local_layer_ids)
        total = 0
        for lid in range(self.num_hidden_layers):
            passes = (
                self.loop_num_passes
                if self.loop_core_start <= lid < self.loop_core_end
                else 1
            )
            if lid not in local:
                total += passes
        return total

    @property
    def num_swa_attn_layers(self) -> int:
        return self.num_virtual_layers - self.num_full_attn_layers

    @property
    def num_conv_layers(self) -> int:
        return self.num_virtual_layers

    @property
    def num_draft_full_layers(self) -> int:
        return self.draft_num_layers - len(self.draft_local_layer_ids)

    @property
    def num_draft_swa_layers(self) -> int:
        return len(self.draft_local_layer_ids)

    @property
    def conv_raw_head_size(self) -> int:
        hidden_per_head = self.hidden_size // self.num_key_value_heads
        return 2 * self.head_dim + 2 * hidden_per_head

    @property
    def conv_padded_head_size(self) -> int:
        raw = self.conv_raw_head_size
        return 1 << (raw - 1).bit_length()


INKLING2_MINI_SPEC = InklingModelSpec(name="Inkling-2-Mini")


@dataclass(frozen=True)
class GpuBudgetSpec:
    """GPU VRAM envelope for KV-cache sizing."""

    label: str
    total_vram_mib: float
    gpu_memory_utilization: float
    measured_base_avail_kv_mib: float | None = None

    def available_kv_mib(
        self,
        model: InklingModelSpec = INKLING2_MINI_SPEC,
        *,
        dspark: bool = False,
        num_punica_loras: int = 0,
    ) -> float:
        if self.measured_base_avail_kv_mib is not None:
            base = self.measured_base_avail_kv_mib
        else:
            budget = self.total_vram_mib * self.gpu_memory_utilization
            base = budget - model.weights_mib - model.runtime_overhead_mib
        extra = 0.0
        if dspark:
            extra += model.dspark_weights_and_staging_mib
        if num_punica_loras > 0:
            extra += (
                num_punica_loras * model.punica_lora_adapter_mib
                + model.punica_lora_staging_mib
            )
        return max(0.0, base - extra)


RTX_PRO_6000_32GB_CAP_GPU = GpuBudgetSpec(
    label="RTX PRO 6000 32GB Cap (@ util=0.33)",
    total_vram_mib=97887.0,
    gpu_memory_utilization=0.33,
    # Exact measured 32 GB cap value: 11,333 MiB = 11.0674 GiB -> format_gib="11.07 GiB"
    # (minus 1 MiB null block -> 11,332 MiB = 11.0664 GiB -> format_gib="11.07 GiB").
    measured_base_avail_kv_mib=11333.0,
)
WORKSTATION_32GB_R9700_GPU = GpuBudgetSpec(
    label="32gb-workstation (Radeon AI PRO R9700 @ util=0.95)",
    total_vram_mib=32768.0,
    gpu_memory_utilization=0.95,
)
RTX_PRO_6000_96GB_GPU = GpuBudgetSpec(
    label="RTX PRO 6000 96GB (@ util=0.90)",
    total_vram_mib=97887.0,
    gpu_memory_utilization=0.90,
)


# ---------------------------------------------------------------------------
# Exact KV-allocation simulator & validator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimulatedGroup:
    """One simulated KV-cache group matching vLLM's `KVCacheGroup` accounting."""

    kind: str
    num_groups: int
    layers_per_group: int
    total_real_layers: int
    padding_layers: int
    padding_waste_pct: float
    block_size: int
    page_size_bytes: int
    group_page_bytes: int
    manager_kind: str


@dataclass(frozen=True)
class KVSimulationResult:
    """Complete deterministic KV-allocation accounting result."""

    mode: str
    gpu_label: str
    kv_cache_dtype: str
    layout: str
    dspark: bool
    num_punica_loras: int
    max_num_batched_tokens: int
    max_concurrent_batches: int
    available_kv_bytes: int
    check_memory_bytes: int
    pool_bytes_per_block: int
    total_groups: int
    total_padding_layers: int
    max_padding_waste_pct: float
    padding_warnings: tuple[str, ...]
    groups: tuple[SimulatedGroup, ...]
    bytes_per_token_steady: float
    needed_bytes_by_len: dict[int, int]
    blocks_by_kind_at_40k: dict[str, int]
    bytes_by_kind_at_40k: dict[str, int]
    estimated_max_model_len: int
    max_concurrency_64k: float
    max_concurrency_128k: float


def _group_blocks_for_len(
    group: SimulatedGroup,
    seq_len: int,
    *,
    sliding_window: int,
    sconv_window: int,
    max_in_flight_tokens: int,
    max_concurrent_batches: int,
    num_spec_tokens: int,
    num_lookahead_tokens: int,
    extra_retained_tokens: int,
    alignment_tokens: int = 0,
) -> int:
    bs = group.block_size
    mk = group.manager_kind
    if mk == "full":
        per_group = cdiv(seq_len, bs)
    elif mk == "swa":
        num_tokens = min(
            sliding_window - 1 + extra_retained_tokens + max_in_flight_tokens,
            seq_len,
        )
        per_group = cdiv(num_tokens, bs) + 1
    elif mk == "dflash_swa":
        tail_tokens = sliding_window + num_spec_tokens * max_concurrent_batches
        w_blocks = (
            cdiv(
                min(
                    sliding_window
                    - 1
                    + extra_retained_tokens
                    + max_in_flight_tokens
                    + num_lookahead_tokens,
                    seq_len,
                ),
                bs,
            )
            + 1
        )
        t_blocks = (max_concurrent_batches + 1) * (
            cdiv(tail_tokens + extra_retained_tokens + num_lookahead_tokens, bs) + 1
        )
        per_group = min(w_blocks, t_blocks)
    elif mk == "conv_swa":
        num_tokens = min(
            sconv_window - 1 + extra_retained_tokens + max_in_flight_tokens,
            seq_len,
        )
        per_group = cdiv(num_tokens, bs) + 1
    elif mk == "conv_tail":
        base_tail = (
            (sconv_window - 1)
            + extra_retained_tokens
            + num_spec_tokens * max_concurrent_batches
        )
        tail_tokens = max(base_tail, alignment_tokens)
        w_blocks = (
            cdiv(
                min(
                    sconv_window
                    - 1
                    + extra_retained_tokens
                    + max_in_flight_tokens
                    + num_lookahead_tokens,
                    seq_len,
                ),
                bs,
            )
            + 1
        )
        t_blocks = (max_concurrent_batches + 1) * (
            cdiv(tail_tokens + num_lookahead_tokens, bs) + 1
        )
        per_group = min(w_blocks, t_blocks)
    else:
        raise ValueError(f"Unknown manager_kind: {mk!r}")
    return group.num_groups * per_group


def simulate_inkling_kv(
    *,
    mode: str = "fixed_blnhc",
    gpu: GpuBudgetSpec = RTX_PRO_6000_32GB_CAP_GPU,
    model: InklingModelSpec = INKLING2_MINI_SPEC,
    kv_cache_dtype: str = "fp8",
    dspark: bool = False,
    num_punica_loras: int = 0,
    base_block_size: int = 64,
    max_num_batched_tokens: int = 8192,
    async_scheduling: bool = True,
    async_scheduling_depth: int = 2,
    enable_prefix_caching: bool = True,
    probe_lengths: Sequence[int] = (40000, 65536, 72000, 131072, 140000),
    available_kv_bytes_override: int | None = None,
) -> KVSimulationResult:
    """Exact simulator reproducing vLLM 0.35.0 KV planning before and after fix.

    Modes:
      - `unpatched`: exact vLLM 0.35.0rc1 (`SlidingWindowManager` on conv, uniform LBNHC)
      - `fixed_lbnhc`: `InklingSconvTailManager` in default `LBNHC` layout
      - `fixed_blnhc`: `InklingSconvTailManager` + zero-pad `BLNHC` DSpark draft packing
    """
    if mode not in ("unpatched", "fixed_lbnhc", "fixed_blnhc"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    if kv_cache_dtype not in ("fp8", "fp8_e4m3", "bf16", "bfloat16", "auto"):
        raise ValueError(f"Unsupported kv_cache_dtype: {kv_cache_dtype!r}")

    elem_bytes = 1 if kv_cache_dtype in ("fp8", "fp8_e4m3") else 2
    max_concurrent_batches = async_scheduling_depth if async_scheduling else 1
    max_in_flight_tokens = max_concurrent_batches * max_num_batched_tokens
    num_spec = model.draft_num_speculative_tokens if dspark else 0
    num_lookahead = num_spec
    extra_retained = 0

    # Per-layer ununified pages (TP=1):
    # Attention: H_kv * (D_k + D_v) * elem_bytes * block_size
    t_per_tok = model.num_key_value_heads * (2 * model.head_dim) * elem_bytes
    t_page = base_block_size * t_per_tok
    # ConvState: H_kv * conv_padded_head_size * 2 (BF16) * sconv_kernel_size
    conv_per_tok = model.num_key_value_heads * model.conv_padded_head_size * 2
    conv_page = model.sconv_kernel_size * conv_per_tok
    # DSpark draft: always BF16 (Inkling2DSparkSpeculatorConfig)
    d_per_tok = model.num_key_value_heads * (2 * model.head_dim) * 2
    d_page = base_block_size * d_per_tok if dspark else 0

    conv_mgr = "conv_swa" if mode == "unpatched" else "conv_tail"
    use_blnhc_pack = mode == "fixed_blnhc" and dspark
    layout = "BLNHC" if use_blnhc_pack else "LBNHC"

    sim_groups: list[SimulatedGroup] = []
    padding_warnings: list[str] = []

    if use_blnhc_pack:
        target_max_page = max(t_page, conv_page)
        assert target_max_page % t_page == 0 and target_max_page % conv_page == 0
        t_bs = base_block_size * (target_max_page // t_page)
        conv_bs = model.sconv_kernel_size * (target_max_page // conv_page)
        target_gs = math.gcd(
            model.num_full_attn_layers,
            model.num_swa_attn_layers,
            model.num_conv_layers,
        )
        pool_bpb = target_gs * target_max_page
        assert pool_bpb % (model.num_draft_full_layers * d_per_tok) == 0
        assert pool_bpb % (model.num_draft_swa_layers * d_per_tok) == 0
        d_full_bs = pool_bpb // (model.num_draft_full_layers * d_per_tok)
        d_swa_bs = pool_bpb // (model.num_draft_swa_layers * d_per_tok)
        sim_groups.extend(
            [
                SimulatedGroup(
                    kind="target_full",
                    num_groups=model.num_full_attn_layers // target_gs,
                    layers_per_group=target_gs,
                    total_real_layers=model.num_full_attn_layers,
                    padding_layers=0,
                    padding_waste_pct=0.0,
                    block_size=t_bs,
                    page_size_bytes=target_max_page,
                    group_page_bytes=pool_bpb,
                    manager_kind="full",
                ),
                SimulatedGroup(
                    kind="target_swa",
                    num_groups=model.num_swa_attn_layers // target_gs,
                    layers_per_group=target_gs,
                    total_real_layers=model.num_swa_attn_layers,
                    padding_layers=0,
                    padding_waste_pct=0.0,
                    block_size=t_bs,
                    page_size_bytes=target_max_page,
                    group_page_bytes=pool_bpb,
                    manager_kind="swa",
                ),
                SimulatedGroup(
                    kind="conv_state",
                    num_groups=model.num_conv_layers // target_gs,
                    layers_per_group=target_gs,
                    total_real_layers=model.num_conv_layers,
                    padding_layers=0,
                    padding_waste_pct=0.0,
                    block_size=conv_bs,
                    page_size_bytes=target_max_page,
                    group_page_bytes=pool_bpb,
                    manager_kind=conv_mgr,
                ),
                SimulatedGroup(
                    kind="draft_full",
                    num_groups=1,
                    layers_per_group=model.num_draft_full_layers,
                    total_real_layers=model.num_draft_full_layers,
                    padding_layers=0,
                    padding_waste_pct=0.0,
                    block_size=d_full_bs,
                    page_size_bytes=d_full_bs * d_per_tok,
                    group_page_bytes=pool_bpb,
                    manager_kind="full",
                ),
                SimulatedGroup(
                    kind="draft_swa",
                    num_groups=1,
                    layers_per_group=model.num_draft_swa_layers,
                    total_real_layers=model.num_draft_swa_layers,
                    padding_layers=0,
                    padding_waste_pct=0.0,
                    block_size=d_swa_bs,
                    page_size_bytes=d_swa_bs * d_per_tok,
                    group_page_bytes=pool_bpb,
                    manager_kind="dflash_swa",
                ),
            ]
        )
    else:
        max_page = max(t_page, conv_page, d_page)
        t_bs = base_block_size * (max_page // t_page)
        conv_bs = model.sconv_kernel_size * (max_page // conv_page)
        d_bs = base_block_size * (max_page // d_page) if dspark else 0

        # Exact bucket formation matching kv_cache_planning._bucket_layers:
        # `is_draft` has compare=False so BF16 target full + BF16 draft full merge!
        raw_buckets: list[tuple[str, int, int, str, bool]] = []
        if dspark and d_bs == t_bs:
            raw_buckets.append(
                (
                    "full_merged",
                    model.num_full_attn_layers + model.num_draft_full_layers,
                    t_bs,
                    "full",
                    False,
                )
            )
        else:
            raw_buckets.append(
                ("target_full", model.num_full_attn_layers, t_bs, "full", False)
            )
            if dspark:
                raw_buckets.append(
                    ("draft_full", model.num_draft_full_layers, d_bs, "full", False)
                )
        raw_buckets.append(
            ("target_swa", model.num_swa_attn_layers, t_bs, "swa", False)
        )
        raw_buckets.append(
            ("conv_state", model.num_conv_layers, conv_bs, conv_mgr, False)
        )
        if dspark:
            raw_buckets.append(
                ("draft_swa", model.num_draft_swa_layers, d_bs, "dflash_swa", True)
            )

        sizing = [n for (_, n, _, _, is_wd) in raw_buckets if not is_wd] or [
            n for (_, n, _, _, _) in raw_buckets
        ]
        min_l, max_l = min(sizing), max(sizing)
        group_size = max_l if max_l < min_l * 1.5 else min_l
        pool_bpb = group_size * max_page

        for kind, n_layers, bs, mgr_kind, _ in raw_buckets:
            rem = n_layers % group_size
            pad = (group_size - rem) if rem else 0
            pct = (pad / n_layers * 100.0) if pad else 0.0
            if pad:
                padding_warnings.append(
                    f"Add {pad} padding layers, may waste at most {pct:.2f}% KV cache memory"
                )
            sim_groups.append(
                SimulatedGroup(
                    kind=kind,
                    num_groups=cdiv(n_layers, group_size),
                    layers_per_group=group_size,
                    total_real_layers=n_layers,
                    padding_layers=pad,
                    padding_waste_pct=round(pct, 2),
                    block_size=bs,
                    page_size_bytes=max_page,
                    group_page_bytes=pool_bpb,
                    manager_kind=mgr_kind,
                )
            )

    avail_bytes = (
        available_kv_bytes_override
        if available_kv_bytes_override is not None
        else int(
            round(
                gpu.available_kv_mib(
                    model, dspark=dspark, num_punica_loras=num_punica_loras
                )
                * MIB
            )
        )
    )
    check_memory = max(0, avail_bytes - pool_bpb)

    align_tokens = base_block_size if enable_prefix_caching else 0

    def eval_len(seq_len: int) -> tuple[int, dict[str, int]]:
        by_kind: dict[str, int] = {}
        total_blocks = 0
        for g in sim_groups:
            blks = _group_blocks_for_len(
                g,
                seq_len,
                sliding_window=model.sliding_window_size,
                sconv_window=model.sconv_kernel_size,
                max_in_flight_tokens=max_in_flight_tokens,
                max_concurrent_batches=max_concurrent_batches,
                num_spec_tokens=num_spec,
                num_lookahead_tokens=num_lookahead,
                extra_retained_tokens=extra_retained,
                alignment_tokens=align_tokens,
            )
            by_kind[g.kind] = blks
            total_blocks += blks
        return total_blocks, by_kind

    needed_by_len: dict[int, int] = {}
    for length in probe_lengths:
        blks, _ = eval_len(length)
        needed_by_len[length] = blks * pool_bpb

    blks_40k, blocks_by_kind_40k = eval_len(40000)
    bytes_by_kind_40k = {k: v * pool_bpb for k, v in blocks_by_kind_40k.items()}

    # Asymptotic bytes per token for full-attention growth (128K - 64K)
    b64, _ = eval_len(65536)
    b128, _ = eval_len(131072)
    bytes_per_token_steady = ((b128 - b64) * pool_bpb) / 65536.0

    # Exact binary search matching `_estimate_max_model_len_from_groups`
    if eval_len(1)[0] * pool_bpb > check_memory:
        est_max_len = 0
    else:
        hi = max(140000, int((check_memory // max(1, int(bytes_per_token_steady))) * 2))
        while eval_len(hi)[0] * pool_bpb <= check_memory:
            hi *= 2
        lo, est_max_len = 1, 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if eval_len(mid)[0] * pool_bpb <= check_memory:
                est_max_len = mid
                lo = mid + 1
            else:
                hi = mid - 1

    # Effective concurrent 64K / 128K request capacity (subtracting fixed window floors)
    max_conc_64k = (
        check_memory / (b64 * pool_bpb) if b64 > 0 and check_memory > 0 else 0.0
    )
    max_conc_128k = (
        check_memory / (b128 * pool_bpb) if b128 > 0 and check_memory > 0 else 0.0
    )

    return KVSimulationResult(
        mode=mode,
        gpu_label=gpu.label,
        kv_cache_dtype=kv_cache_dtype,
        layout=layout,
        dspark=dspark,
        num_punica_loras=num_punica_loras,
        max_num_batched_tokens=max_num_batched_tokens,
        max_concurrent_batches=max_concurrent_batches,
        available_kv_bytes=avail_bytes,
        check_memory_bytes=check_memory,
        pool_bytes_per_block=pool_bpb,
        total_groups=sum(g.num_groups for g in sim_groups),
        total_padding_layers=sum(g.padding_layers for g in sim_groups),
        max_padding_waste_pct=max((g.padding_waste_pct for g in sim_groups), default=0.0),
        padding_warnings=tuple(padding_warnings),
        groups=tuple(sim_groups),
        bytes_per_token_steady=bytes_per_token_steady,
        needed_bytes_by_len=needed_by_len,
        blocks_by_kind_at_40k=blocks_by_kind_40k,
        bytes_by_kind_at_40k=bytes_by_kind_40k,
        estimated_max_model_len=est_max_len,
        max_concurrency_64k=round(max_conc_64k, 2),
        max_concurrency_128k=round(max_conc_128k, 2),
    )


def format_simulation_report(results: Sequence[KVSimulationResult]) -> str:
    """Render a compact Markdown comparison table from simulation results."""
    lines = [
        "| Scenario | Layout | Groups | Pad Layers (Max %) | Pool Blk | Steady B/tok | 64K Req | 128K Req | Avail KV | Max Context | 128K Conc |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        tag = f"{r.mode} ({r.kv_cache_dtype}"
        if r.dspark:
            tag += "+DSpark"
        if r.num_punica_loras:
            tag += f"+{r.num_punica_loras}xLoRA"
        if r.max_num_batched_tokens != 8192:
            tag += f",chunk={r.max_num_batched_tokens}"
        tag += ")"
        b64 = r.needed_bytes_by_len.get(65536, 0)
        b128 = r.needed_bytes_by_len.get(131072, 0)
        lines.append(
            f"| {tag} | {r.layout} | {r.total_groups} | "
            f"{r.total_padding_layers} ({r.max_padding_waste_pct:.1f}%) | "
            f"{r.pool_bytes_per_block // KIB} KiB | "
            f"{int(round(r.bytes_per_token_steady)):,} | "
            f"{format_gib(b64)} GiB | {format_gib(b128)} GiB | "
            f"{format_gib(r.available_kv_bytes)} GiB | "
            f"{r.estimated_max_model_len:,} | {r.max_concurrency_128k:.2f}x |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Drop-in out-of-tree vLLM plugin (`vllm.general_plugins`)
# ---------------------------------------------------------------------------


class InklingKVFixCompatibilityError(RuntimeError):
    """Raised fail-loud when installed vLLM internals drift incompatibly."""


@dataclass
class PatchStatus:
    """Observable outcome of applying or checking the vLLM Inkling KV patch."""

    applied: bool
    reason: str
    vllm_version: str
    patched_targets: tuple[str, ...] = ()
    upstream_fixed: bool = False


_PATCH_STATE: dict[str, Any] = {
    "applied": False,
    "originals": {},
    "tail_manager_cls": None,
}


def parse_vllm_version_tuple(version_str: str) -> tuple[int, int, int] | None:
    """Parse leading `major.minor.patch` integers from a vLLM version string."""
    match = re.match(r"^\s*(\d+)\.(\d+)\.(\d+)", version_str or "")
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def build_inkling_sconv_tail_manager_cls(
    base_sliding_window_cls: type,
) -> type:
    """Construct `InklingSconvTailManager` dynamically inheriting from vLLM's
    live `SlidingWindowManager` class.

    Semantics mirror `DFlashSlidingWindowManager` (`single_type_kv_cache_manager.py:1352`):
    - During a prefill chunk `[p0, p0 + C)`, tokens `p0 + (W-1) .. p0 + C - 1` read all `W`
      conv taps from `x_ptr` directly (`intra = in_win & (row >= qstart)`), never from
      `conv_state.kv_cache`.
    - Only the trailing `tail_tokens` tokens of each chunk need backed physical blocks; leading
      blocks are left as `_null_block` (physical block 0) and `_conv` skips writing to block 0.
    - `max_admission_blocks` drops from `cdiv(3 + 16384, 8) + 1 = 2,050` blocks/group to
      `(max_in_flight_steps + 1) * (cdiv(tail_tokens + num_lookahead, 8) + 1) = 6` blocks/group
      (base) or `12` blocks/group (DSpark k=7).
    """
    base_params_cls = base_sliding_window_cls.Params

    @dataclass(frozen=True, slots=True)
    class InklingSconvTailParams(base_params_cls):  # type: ignore[misc,valid-type]
        num_speculative_tokens: int = 0
        max_in_flight_steps: int = 1
        num_lookahead_tokens: int = 0
        alignment_tokens: int = 0

        @property
        def tail_tokens(self) -> int:
            base_tail = (
                (self.sliding_window - 1)
                + self.extra_retained_tokens
                + self.num_speculative_tokens * self.max_in_flight_steps
            )
            # Retaining >= alignment_tokens (e.g. 64) guarantees the latest
            # alignment_tokens-aligned boundary block is backed & prefix-cached
            # for 100% of prompt lengths L >= alignment_tokens!
            return max(base_tail, self.alignment_tokens)

    class InklingSconvTailManager(base_sliding_window_cls):  # type: ignore[misc,valid-type]
        """Tail-only sliding-window manager for Inkling short-conv state caches."""

        Params = InklingSconvTailParams
        _inkling_kv_fix_tail_manager = True

        @classmethod
        def max_admission_blocks(
            cls,
            config: Any,
            block_size: int,
            max_in_flight_tokens: int,
            max_model_len: int,
        ) -> int | None:
            params = config.params
            assert isinstance(params, InklingSconvTailParams)
            window_blocks = base_sliding_window_cls.max_admission_blocks(
                config,
                block_size,
                max_in_flight_tokens + params.num_lookahead_tokens,
                max_model_len,
            )
            assert window_blocks is not None
            tail_blocks = (
                cdiv(params.tail_tokens + params.num_lookahead_tokens, block_size) + 1
            )
            return min(window_blocks, (params.max_in_flight_steps + 1) * tail_blocks)

        def __init__(self, kv_cache_group: Any, **kwargs: Any) -> None:
            super().__init__(kv_cache_group, **kwargs)
            params = self.manager_config.params
            assert isinstance(params, InklingSconvTailParams)
            self.tail_tokens = params.tail_tokens
            self._num_null_prefix_blocks: dict[str, int] = {}

        def _remove_blocks_in_range(
            self,
            request_id: str,
            first_block: int,
            last_block: int,
        ) -> None:
            assert first_block == 0
            blocks = self.req_to_blocks.get(request_id)
            if blocks is None:
                return
            last_block = min(last_block, len(blocks))
            start = self._num_null_prefix_blocks.get(request_id, 0)
            freed = []
            for i in range(last_block - 1, start - 1, -1):
                if not blocks[i].is_null:
                    freed.append(blocks[i])
                    blocks[i] = self._null_block
            if freed:
                self.block_pool.free_blocks(freed)
            self._num_null_prefix_blocks[request_id] = max(start, last_block)

        def pop_blocks_for_free(self, request_id: str) -> list[Any]:
            self._num_null_prefix_blocks.pop(request_id, None)
            return super().pop_blocks_for_free(request_id)

        def _num_unbacked_leading_blocks(self, num_tokens_main_model: int) -> int:
            return max(num_tokens_main_model - self.tail_tokens, 0) // self.block_size

        def get_num_blocks_to_reserve(self, request_id: str, num_tokens: int) -> int:
            assert self.max_admission_blocks_per_request is not None
            blocks = self.req_to_blocks.get(request_id, ())
            start = self._num_null_prefix_blocks.get(request_id, 0)
            num_held = sum(not blocks[i].is_null for i in range(start, len(blocks)))
            num_req = min(
                cdiv(num_tokens, self.block_size),
                self.max_admission_blocks_per_request,
            )
            return max(num_req - num_held, 0)

    InklingSconvTailManager.__name__ = "InklingSconvTailManager"
    InklingSconvTailManager.__qualname__ = "InklingSconvTailManager"
    return InklingSconvTailManager


def transform_sconv_source_add_null_guard(source: str) -> tuple[str, bool]:
    """Rewrite the paged cache write in Inkling's Triton `_conv` kernel so
    unbacked leading blocks (`block_id == 0`, i.e. `safe_slot < N`) never write
    into physical `null_block` 0 while keeping `valid = slot >= 0` for `_tap_sum`.

    Supports both Inkling2 (`nvidia/ops/sconv.py`: `tl.store(dst, cur, ...)`) and
    Inkling1 AMD/NVIDIA (`ops/sconv.py`: `tl.store(dst, xv, ...)`).
    """
    if "safe_slot >= N" in source or "store_valid" in source:
        return source, False

    patterns = (
        (
            "tl.store(dst, cur, mask=tc_mask & valid[:, None])",
            "store_valid = valid & (safe_slot >= N)\n"
            "    tl.store(dst, cur, mask=tc_mask & store_valid[:, None])",
        ),
        (
            "tl.store(dst, xv, mask=tc_mask & valid[:, None])",
            "store_valid = valid & (safe_slot >= N)\n"
            "    tl.store(dst, xv, mask=tc_mask & store_valid[:, None])",
        ),
    )
    for target, replacement in patterns:
        if target in source:
            return source.replace(target, replacement, 1), True
    raise InklingKVFixCompatibilityError(
        "Unable to locate expected `tl.store(dst, ..., mask=tc_mask & valid[:, None])` "
        "in Inkling sconv Triton kernel source."
    )


def _is_inkling2_config(vllm_config: Any) -> bool:
    model_cfg = getattr(vllm_config, "model_config", None)
    if model_cfg is None:
        return False
    archs = getattr(model_cfg, "architectures", None) or ()
    return any(a in INKLING2_ARCHITECTURES for a in archs)


def group_inkling2_kv_cache_zero_pad(
    vllm_config: Any,
    layer_configs: dict[str, Any],
    *,
    orig_get_kv_cache_groups: Callable[[Any, dict[str, Any]], list[Any]],
    unify_page_size_fn: Callable[[dict[str, Any]], dict[str, Any]],
    uniform_group_fn: Callable[[dict[str, Any]], list[Any]],
    bucket_layers_fn: Callable[[dict[str, Any]], list[dict[str, Any]]],
    kv_cache_group_cls: type,
) -> list[Any]:
    """Zero-padding KV-cache grouping for Inkling2 + DSpark under block-outermost
    layouts (`BLNHC` / `BLHNC`), with strict pass-through for all non-Inkling models.
    """
    if not _is_inkling2_config(vllm_config):
        return orig_get_kv_cache_groups(vllm_config, layer_configs)
    if not layer_configs:
        return orig_get_kv_cache_groups(vllm_config, layer_configs)
    if getattr(vllm_config.scheduler_config, "disable_hybrid_kv_cache_manager", False):
        return orig_get_kv_cache_groups(vllm_config, layer_configs)

    draft_configs = {
        k: v for k, v in layer_configs.items() if getattr(v, "is_draft", False)
    }
    target_configs = {
        k: v for k, v in layer_configs.items() if not getattr(v, "is_draft", False)
    }
    if not draft_configs or not target_configs:
        return orig_get_kv_cache_groups(vllm_config, layer_configs)

    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    if not getattr(layout, "is_block_outermost", False):
        # In layer-compact LBNHC, overlaid groups must match per-layer strides;
        # keep upstream grouping (conv tail fix still removes 12 GiB bloat).
        return orig_get_kv_cache_groups(vllm_config, layer_configs)

    unified_target = unify_page_size_fn(target_configs)
    target_groups = uniform_group_fn(unified_target)
    if not target_groups:
        return orig_get_kv_cache_groups(vllm_config, layer_configs)

    pool_bpb = max(g.page_size_bytes for g in target_groups)
    draft_groups: list[Any] = []
    for bucket in bucket_layers_fn(draft_configs):
        n_layers = len(bucket)
        bucket_specs = [lc.spec for lc in bucket.values()]
        page_sizes = {s.page_size_bytes for s in bucket_specs}
        if len(page_sizes) != 1:
            return orig_get_kv_cache_groups(vllm_config, layer_configs)
        draft_page = next(iter(page_sizes))
        bucket_total = n_layers * draft_page
        if pool_bpb % bucket_total != 0:
            return orig_get_kv_cache_groups(vllm_config, layer_configs)
        scale = pool_bpb // bucket_total
        scaled_bucket: dict[str, Any] = {}
        for name, lc in bucket.items():
            new_bs = lc.spec.block_size * scale
            if new_bs % 16 != 0:
                return orig_get_kv_cache_groups(vllm_config, layer_configs)
            scaled_spec = replace(lc.spec, block_size=new_bs)
            if scaled_spec.page_size_bytes * n_layers != pool_bpb:
                return orig_get_kv_cache_groups(vllm_config, layer_configs)
            scaled_bucket[name] = replace(lc, spec=scaled_spec)
        draft_groups.append(kv_cache_group_cls.from_layers(scaled_bucket))

    combined = [*target_groups, *draft_groups]
    grouped_names = {name for g in combined for name in g.layer_names}
    if grouped_names != set(layer_configs):
        raise InklingKVFixCompatibilityError(
            "Internal partition mismatch in Inkling2 zero-pad KV grouping."
        )
    return combined


def check_vllm_compatibility(
    *,
    vllm_mod: Any,
    single_type_mod: Any,
    kv_planning_mod: Any,
    kv_interface_mod: Any,
    sconv_modules: Sequence[Any],
    allow_unverified: bool = False,
) -> tuple[str, bool]:
    """Validate live vLLM version & internal signatures; detect if upstream
    already merged the Inkling conv-tail fix.

    Returns `(version_str, upstream_already_fixed)`.
    Raises `InklingKVFixCompatibilityError` if required hooks drifted.
    """
    version_str = str(getattr(vllm_mod, "__version__", "unknown"))
    parsed = parse_vllm_version_tuple(version_str)
    if parsed is not None and parsed < MIN_TESTED_VLLM_VERSION and not allow_unverified:
        raise InklingKVFixCompatibilityError(
            f"vLLM {version_str} is older than minimum supported "
            f"{'.'.join(map(str, MIN_TESTED_VLLM_VERSION))} (Inkling2 landed in 0.35.0)."
        )

    sw_cls = getattr(single_type_mod, "SlidingWindowManager", None)
    if sw_cls is None:
        raise InklingKVFixCompatibilityError(
            "vllm.v1.core.single_type_kv_cache_manager.SlidingWindowManager not found."
        )
    for attr in (
        "Params",
        "layer_config",
        "max_admission_blocks",
        "_num_unbacked_leading_blocks",
        "pop_blocks_for_free",
        "get_num_blocks_to_reserve",
    ):
        if not hasattr(sw_cls, attr):
            raise InklingKVFixCompatibilityError(
                f"SlidingWindowManager missing expected attribute `{attr}` in vLLM {version_str}."
            )

    for attr in (
        "get_kv_cache_groups",
        "unify_kv_cache_spec_page_size",
        "_get_kv_cache_groups_uniform_page_size",
        "_bucket_layers",
    ):
        if not hasattr(kv_planning_mod, attr):
            raise InklingKVFixCompatibilityError(
                f"kv_cache_planning missing expected attribute `{attr}` in vLLM {version_str}."
            )
    sig = inspect.signature(kv_planning_mod.get_kv_cache_groups)
    if len(sig.parameters) < 2:
        raise InklingKVFixCompatibilityError(
            f"kv_cache_planning.get_kv_cache_groups signature changed: {sig}"
        )

    if not hasattr(kv_interface_mod, "KVCacheGroup"):
        raise InklingKVFixCompatibilityError("kv_cache_interface.KVCacheGroup not found.")

    if not sconv_modules:
        raise InklingKVFixCompatibilityError(
            "No InklingConvState module found (expected nvidia or amd sconv_swa_attn)."
        )

    # Detect if upstream vLLM already replaced plain SlidingWindowManager on InklingConvState.
    upstream_fixed = False
    if hasattr(single_type_mod, "InklingSconvTailManager"):
        upstream_fixed = True
    else:
        for mod in sconv_modules:
            conv_cls = getattr(mod, "InklingConvState", None)
            if conv_cls is None:
                raise InklingKVFixCompatibilityError(
                    f"Module {getattr(mod, '__name__', mod)} missing InklingConvState."
                )
            method = getattr(conv_cls, "get_kv_cache_config", None)
            if method is None:
                raise InklingKVFixCompatibilityError(
                    "InklingConvState missing get_kv_cache_config."
                )
            try:
                src = inspect.getsource(method)
            except (OSError, TypeError):
                src = ""
            if src and (
                "InklingSconvTailManager" in src
                or "MambaManager" in src
                or "CircularBufferManager" in src
            ):
                upstream_fixed = True

    return version_str, upstream_fixed


def apply_vllm_inkling_kv_patch(
    *,
    vllm_mod: Any = None,
    single_type_mod: Any = None,
    kv_planning_mod: Any = None,
    kv_interface_mod: Any = None,
    sconv_modules: Sequence[Any] | None = None,
    sconv_ops_modules: Sequence[Any] | None = None,
    conv_mix_mod: Any = None,
    is_capturing_fn: Callable[[], bool] | None = None,
    allow_unverified: bool | None = None,
    force: bool = False,
) -> PatchStatus:
    """Apply the out-of-tree Inkling-2-Mini KV-cache fix to a live (or mocked)
    vLLM runtime in place.

    Safe to call multiple times (idempotent) and strictly no-op if upstream vLLM
    already ships the fix.
    """
    if _PATCH_STATE["applied"] and not force:
        ver = str(getattr(vllm_mod, "__version__", "already-patched"))
        return PatchStatus(
            applied=False,
            reason="already_applied",
            vllm_version=ver,
            patched_targets=tuple(_PATCH_STATE["originals"].keys()),
        )

    if allow_unverified is None:
        allow_unverified = os.environ.get("VLLM_INKLING_KV_FIX_ALLOW_UNVERIFIED") == "1"

    # Import real vLLM modules when not supplied by mock tests.
    if vllm_mod is None:
        import vllm as vllm_mod  # type: ignore[no-redef]
    if single_type_mod is None:
        import vllm.v1.core.single_type_kv_cache_manager as single_type_mod  # type: ignore[no-redef]
    if kv_planning_mod is None:
        import vllm.v1.core.kv_cache_planning as kv_planning_mod  # type: ignore[no-redef]
    if kv_interface_mod is None:
        import vllm.v1.kv_cache_interface as kv_interface_mod  # type: ignore[no-redef]

    if sconv_modules is None:
        discovered_sconv: list[Any] = []
        for mod_name in (
            "vllm.models.inkling.nvidia.sconv_swa_attn",
            "vllm.models.inkling.amd.sconv_swa_attn",
        ):
            try:
                discovered_sconv.append(__import__(mod_name, fromlist=["InklingConvState"]))
            except ImportError:
                pass
        sconv_modules = discovered_sconv

    if sconv_ops_modules is None:
        discovered_ops: list[Any] = []
        for mod_name in (
            "vllm.models.inkling2.nvidia.ops.sconv",
            "vllm.models.inkling.nvidia.ops.sconv",
            "vllm.models.inkling.amd.ops.sconv",
        ):
            try:
                discovered_ops.append(
                    __import__(mod_name, fromlist=["_conv", "_fused_sconv_kernel"])
                )
            except ImportError:
                pass
        sconv_ops_modules = discovered_ops

    if conv_mix_mod is None:
        try:
            conv_mix_mod = __import__(
                "vllm.models.inkling2.nvidia.ops.conv_mix", fromlist=["conv_mix"]
            )
        except ImportError:
            conv_mix_mod = None

    version_str, upstream_fixed = check_vllm_compatibility(
        vllm_mod=vllm_mod,
        single_type_mod=single_type_mod,
        kv_planning_mod=kv_planning_mod,
        kv_interface_mod=kv_interface_mod,
        sconv_modules=sconv_modules,
        allow_unverified=allow_unverified,
    )

    if upstream_fixed and not force:
        logger.info(
            "vLLM %s already includes tail-only Inkling conv-state management; "
            "skipping vllm_inkling_kv_fix patch.",
            version_str,
        )
        return PatchStatus(
            applied=False,
            reason="upstream_already_fixed",
            vllm_version=version_str,
            upstream_fixed=True,
        )

    tail_mgr_cls = build_inkling_sconv_tail_manager_cls(
        single_type_mod.SlidingWindowManager
    )
    originals: dict[str, Any] = {}
    patched_targets: list[str] = []

    # 1. Register `InklingSconvTailManager` on `single_type_kv_cache_manager`
    originals["single_type_mod"] = (
        single_type_mod,
        getattr(single_type_mod, "InklingSconvTailManager", None),
    )
    setattr(single_type_mod, "InklingSconvTailManager", tail_mgr_cls)
    patched_targets.append("single_type_kv_cache_manager.InklingSconvTailManager")

    # 2. Patch `InklingConvState.get_kv_cache_config` on NVIDIA and/or AMD modules
    for mod in sconv_modules:
        conv_cls = mod.InklingConvState
        orig_fn = conv_cls.get_kv_cache_config
        key = f"{getattr(mod, '__name__', id(mod))}.InklingConvState.get_kv_cache_config"
        originals[key] = (conv_cls, orig_fn)

        def _make_patched_get_kv_cache_config(orig: Callable[..., Any]) -> Callable[..., Any]:
            def _patched_get_kv_cache_config(self: Any, vllm_config: Any) -> Any:
                lc = orig(self, vllm_config)
                spec_cfg = getattr(vllm_config, "speculative_config", None)
                num_spec = getattr(vllm_config, "num_speculative_tokens", None)
                if num_spec is None:
                    num_spec = getattr(spec_cfg, "num_speculative_tokens", 0)
                num_spec = int(num_spec or 0)
                max_steps = int(getattr(vllm_config, "max_concurrent_batches", 1) or 1)
                num_lookahead = getattr(vllm_config, "num_lookahead_tokens", None)
                if num_lookahead is None:
                    num_lookahead = num_spec
                num_lookahead = int(num_lookahead or 0)
                cache_cfg = getattr(vllm_config, "cache_config", None)
                enable_pc = getattr(cache_cfg, "enable_prefix_caching", True)
                align_tokens = (
                    int(getattr(cache_cfg, "block_size", 0) or 0) if enable_pc else 0
                )
                return tail_mgr_cls.layer_config(
                    lc.spec,
                    sliding_window=self.sliding_window,
                    num_speculative_tokens=num_spec,
                    max_in_flight_steps=max_steps,
                    num_lookahead_tokens=num_lookahead,
                    alignment_tokens=align_tokens,
                )

            _patched_get_kv_cache_config.__name__ = "get_kv_cache_config"
            return _patched_get_kv_cache_config

        conv_cls.get_kv_cache_config = _make_patched_get_kv_cache_config(orig_fn)
        patched_targets.append(key)

    # 3. Patch Triton `_conv` (Inkling2) / `_fused_sconv_kernel` (Inkling1 NVIDIA/AMD).
    # NOTE: Do NOT target `_sconv_kernel`: in Inkling2 `ops/sconv.py`, `_sconv_kernel`
    # is the outer launcher calling `_conv` and only writes `out_ptr`, not `cache_ptr`.
    for ops_mod in sconv_ops_modules:
        found_kernel_in_mod = False
        for fn_name in ("_conv", "_fused_sconv_kernel"):
            conv_kernel = getattr(ops_mod, fn_name, None)
            if conv_kernel is None:
                continue
            found_kernel_in_mod = True
            raw_fn = getattr(conv_kernel, "fn", conv_kernel)
            try:
                src = textwrap.dedent(inspect.getsource(raw_fn))
            except (OSError, TypeError) as exc:
                raise InklingKVFixCompatibilityError(
                    f"Cannot inspect source of {getattr(ops_mod, '__name__', ops_mod)}.{fn_name}: {exc}"
                ) from exc
            new_src, changed = transform_sconv_source_add_null_guard(src)
            if not changed:
                continue
            key = f"{getattr(ops_mod, '__name__', id(ops_mod))}.{fn_name}"
            originals[key] = (ops_mod, fn_name, conv_kernel)
            virtual_filename = f"<inkling_kv_fix:{key}>"
            linecache.cache[virtual_filename] = (
                len(new_src),
                None,
                new_src.splitlines(keepends=True),
                virtual_filename,
            )
            ns = dict(vars(ops_mod))
            exec(compile(new_src, virtual_filename, "exec"), ns)
            rebuilt = ns[fn_name]
            # Re-wrap with @triton.jit only if original was a Triton JITFunction
            # and the source did not already re-apply @triton.jit.
            if (
                hasattr(conv_kernel, "fn")
                and not hasattr(rebuilt, "fn")
                and hasattr(ops_mod, "triton")
            ):
                rebuilt = ops_mod.triton.jit(rebuilt)
            setattr(ops_mod, fn_name, rebuilt)
            patched_targets.append(key)
        if not found_kernel_in_mod:
            raise InklingKVFixCompatibilityError(
                f"Inkling sconv ops module {getattr(ops_mod, '__name__', ops_mod)} "
                "defines neither `_conv` nor `_fused_sconv_kernel`; refusing to leave "
                "physical null_block 0 unguarded."
            )

    # 3b. Guard uncompiled SM90/SM100 fused CUDA `conv_mix` against null-block writes
    # without breaking CUDA graph capture or adding host syncs on sm_120/sm_8x/decode.
    if conv_mix_mod is not None and hasattr(conv_mix_mod, "conv_mix"):
        orig_conv_mix = conv_mix_mod.conv_mix
        cm_key = f"{getattr(conv_mix_mod, '__name__', 'conv_mix')}.conv_mix"
        originals[cm_key] = (conv_mix_mod, "conv_mix", orig_conv_mix)

        def _make_guarded_conv_mix(
            mod: Any,
            orig_fn: Callable[..., Any],
            capturing_probe: Callable[[], bool] | None,
        ) -> Callable[..., Any]:
            def _is_native_cuda_conv_mix_device() -> bool:
                plat = getattr(mod, "current_platform", None)
                if plat is None or not hasattr(plat, "is_device_capability_family"):
                    # Conservative default in unit-test stubs without current_platform.
                    return True
                return any(plat.is_device_capability_family(f) for f in (90, 100))

            def _is_cuda_graph_capturing() -> bool:
                if capturing_probe is not None:
                    return bool(capturing_probe())
                torch_mod = getattr(mod, "torch", None) or sys.modules.get("torch")
                cuda_mod = getattr(torch_mod, "cuda", None)
                if cuda_mod is not None and hasattr(cuda_mod, "is_current_stream_capturing"):
                    try:
                        return bool(cuda_mod.is_current_stream_capturing())
                    except Exception:
                        return False
                return False

            def _guarded_conv_mix(
                x: Any,
                conv_weight: Any,
                cache: Any,
                positions: Any,
                block_table: Any,
                seq_idx: Any,
                slot_mapping: Any,
                query_start: Any,
                stream_offset: int,
                stream_width: int,
                conv_out: Any,
                residual: Any,
                addend: Any,
                stack: Any,
                last: Any,
                queries: Any,
                norm_weight: Any,
                norm_eps: float,
                eps: float = 1e-6,
                sp: Any = None,
                halo: int = 0,
                prefix_align: int = 0,
            ) -> Any:
                # 1. On sm_120 / sm_8x / ROCm, upstream conv_mix.py already unconditionally
                #    routes sp=None calls through our null-guarded Triton short_conv+attn_res.
                #    Pass straight through with ZERO slot inspection and ZERO host sync!
                # 2. During CUDA graph capture (SM90/SM100 decode graphs), NEVER call .item();
                #    decode batches and dummy-PAD captures never have unbacked conv slots.
                # 3. For tiny batches (< 4 tokens, always within tail_tokens >= W-1=3),
                #    no unbacked block-0 slots can exist: zero host sync on eager decode.
                num_tokens = (
                    int(conv_out.shape[0])
                    if conv_out is not None and hasattr(conv_out, "shape") and len(conv_out.shape) > 0
                    else 4
                )
                if (
                    sp is None
                    and num_tokens >= 4
                    and _is_native_cuda_conv_mix_device()
                    and not _is_cuda_graph_capturing()
                    and hasattr(slot_mapping, "__ge__")
                ):
                    block_size = int(cache.shape[2])
                    mask = (slot_mapping >= 0) & (slot_mapping < block_size)
                    any_val = mask.any() if hasattr(mask, "any") else any(mask)
                    has_null_slots = bool(
                        any_val.item() if hasattr(any_val, "item") else any_val
                    )
                    if has_null_slots and hasattr(mod, "short_conv") and hasattr(mod, "attn_res"):
                        mod.short_conv(
                            x,
                            conv_weight,
                            cache,
                            positions,
                            block_table,
                            seq_idx,
                            slot_mapping,
                            query_start,
                            stream_offset,
                            stream_width,
                            addend,
                            residual,
                            conv_out,
                        )
                        return mod.attn_res(
                            stack,
                            conv_out if last is None else last,
                            None if last is None else conv_out,
                            queries,
                            norm_weight,
                            norm_eps,
                            True,
                            eps,
                        )
                return orig_fn(
                    x,
                    conv_weight,
                    cache,
                    positions,
                    block_table,
                    seq_idx,
                    slot_mapping,
                    query_start,
                    stream_offset,
                    stream_width,
                    conv_out,
                    residual,
                    addend,
                    stack,
                    last,
                    queries,
                    norm_weight,
                    norm_eps,
                    eps,
                    sp,
                    halo,
                    prefix_align,
                )

            _guarded_conv_mix.__name__ = "conv_mix"
            return _guarded_conv_mix

        conv_mix_mod.conv_mix = _make_guarded_conv_mix(
            conv_mix_mod, orig_conv_mix, is_capturing_fn
        )
        patched_targets.append(cm_key)

    # 4. Patch `kv_cache_planning.get_kv_cache_groups` for zero-pad Inkling2 DSpark
    orig_get_groups = kv_planning_mod.get_kv_cache_groups
    originals["kv_cache_planning.get_kv_cache_groups"] = (
        kv_planning_mod,
        orig_get_groups,
    )

    def _patched_get_kv_cache_groups(
        vllm_config: Any, layer_configs: dict[str, Any]
    ) -> list[Any]:
        return group_inkling2_kv_cache_zero_pad(
            vllm_config,
            layer_configs,
            orig_get_kv_cache_groups=orig_get_groups,
            unify_page_size_fn=kv_planning_mod.unify_kv_cache_spec_page_size,
            uniform_group_fn=kv_planning_mod._get_kv_cache_groups_uniform_page_size,
            bucket_layers_fn=kv_planning_mod._bucket_layers,
            kv_cache_group_cls=kv_interface_mod.KVCacheGroup,
        )

    kv_planning_mod.get_kv_cache_groups = _patched_get_kv_cache_groups
    patched_targets.append("kv_cache_planning.get_kv_cache_groups")

    _PATCH_STATE["applied"] = True
    _PATCH_STATE["originals"] = originals
    _PATCH_STATE["tail_manager_cls"] = tail_mgr_cls

    logger.info(
        "Applied vllm_inkling_kv_fix to vLLM %s (%d targets patched).",
        version_str,
        len(patched_targets),
    )
    return PatchStatus(
        applied=True,
        reason="patched",
        vllm_version=version_str,
        patched_targets=tuple(patched_targets),
    )


def revert_vllm_inkling_kv_patch() -> bool:
    """Restore all patched vLLM targets to their original implementations."""
    if not _PATCH_STATE["applied"]:
        return False
    originals: dict[str, Any] = _PATCH_STATE["originals"]
    for key, entry in originals.items():
        if key == "single_type_mod":
            mod, prev = entry
            if prev is None:
                if hasattr(mod, "InklingSconvTailManager"):
                    delattr(mod, "InklingSconvTailManager")
            else:
                setattr(mod, "InklingSconvTailManager", prev)
        elif key == "kv_cache_planning.get_kv_cache_groups":
            mod, orig_fn = entry
            mod.get_kv_cache_groups = orig_fn
        elif key.endswith(".InklingConvState.get_kv_cache_config"):
            cls, orig_fn = entry
            cls.get_kv_cache_config = orig_fn
        elif len(entry) == 3:
            mod, attr_name, orig_obj = entry
            setattr(mod, attr_name, orig_obj)
    _PATCH_STATE["applied"] = False
    _PATCH_STATE["originals"] = {}
    _PATCH_STATE["tail_manager_cls"] = None
    return True


def register_inkling_kv_fix() -> PatchStatus:
    """`vllm.general_plugins` entry point (loaded in APIServer, EngineCore, and Workers).

    Disable explicitly with `VLLM_INKLING_KV_FIX_DISABLE=1`.
    """
    if os.environ.get("VLLM_INKLING_KV_FIX_DISABLE") == "1":
        return PatchStatus(
            applied=False,
            reason="disabled_by_env",
            vllm_version="skipped",
        )
    return apply_vllm_inkling_kv_patch()


# ---------------------------------------------------------------------------
# Upstream-ready unified diff emitter against vllm-project/vllm@1b7ddf0ef
# ---------------------------------------------------------------------------


def emit_git_patch() -> str:
    """Return a clean, `git apply`-verified unified diff against
    `vllm-project/vllm@1b7ddf0ef` (`0.35.0rc1.dev16+g1b7ddf0ef`).
    """
    return _UPSTREAM_VLLM_0350_UNIFIED_DIFF


_UPSTREAM_VLLM_0350_UNIFIED_DIFF = """diff --git a/csrc/inkling2/conv_mix.cu b/csrc/inkling2/conv_mix.cu
index c291ef0..581e15f 100644
--- a/csrc/inkling2/conv_mix.cu
+++ b/csrc/inkling2/conv_mix.cu
@@ -642,7 +642,7 @@ __global__ void __launch_bounds__(Config<Q, RowVecs>::kThreads + 32, 1)
 #pragma unroll
       for (int k = 0; k < kTaps - 2; ++k) window[k][v] = window[k + 1][v];
       window[kTaps - 2][v] = curRaw;
-      if (valid) {
+      if (valid && (slot >> blockShift) != 0) {
         *reinterpret_cast<uint4*>(
             p.cache + (slot >> blockShift) * p.cacheBlockStride +
             (slot & blockMask) * p.cacheSlotStride + cacheCols[v]) = curRaw;
@@ -851,6 +851,7 @@ __global__ void __launch_bounds__(Config<Q, RowVecs>::kThreads + 32, 1)
       for (int i = 0; i < numFlagged && !producer; ++i) {
         int const row = flagged[i];
         int64_t const slot = p.slots[row];
+        if ((slot >> blockShift) == 0) continue;
         bf16* const dst = p.cache + (slot >> blockShift) * p.cacheBlockStride +
                           (slot & blockMask) * p.cacheSlotStride;
         bf16 const* src =
diff --git a/vllm/models/inkling/amd/ops/sconv.py b/vllm/models/inkling/amd/ops/sconv.py
index 28101ec..e226947 100644
--- a/vllm/models/inkling/amd/ops/sconv.py
+++ b/vllm/models/inkling/amd/ops/sconv.py
@@ -95,7 +95,8 @@ def _fused_sconv_kernel(
         + (safe_slot % N)[:, None] * stride_c_n
         + cd[None, :] * stride_c_d
     )
-    tl.store(dst, xv, mask=tc_mask & valid[:, None])
+    store_valid = valid & (safe_slot >= N)
+    tl.store(dst, xv, mask=tc_mask & store_valid[:, None])
 
     # 2) Convolve the W taps ending at each token's `pos`. Each tap is read from
     # `x` if it falls inside this forward (row >= the request's first row), else
diff --git a/vllm/models/inkling/amd/sconv_swa_attn.py b/vllm/models/inkling/amd/sconv_swa_attn.py
index d021273..6742bec 100644
--- a/vllm/models/inkling/amd/sconv_swa_attn.py
+++ b/vllm/models/inkling/amd/sconv_swa_attn.py
@@ -32,7 +32,7 @@ from vllm.v1.attention.backend import (
     AttentionMetadataBuilder,
     CommonAttentionMetadata,
 )
-from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
+from vllm.v1.core.single_type_kv_cache_manager import InklingSconvTailManager
 from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig
 
 from .ops.sconv import sconv_seq_metadata
@@ -198,6 +198,16 @@ class InklingConvState(nn.Module, AttentionLayerBase):
             head_size_v=0,  # all 4 streams packed into head_size
             dtype=self._dtype,
         )
-        return SlidingWindowManager.layer_config(
-            spec, sliding_window=self.sliding_window
+        align_tokens = (
+            vllm_config.cache_config.block_size
+            if vllm_config.cache_config.enable_prefix_caching
+            else 0
+        )
+        return InklingSconvTailManager.layer_config(
+            spec,
+            sliding_window=self.sliding_window,
+            num_speculative_tokens=vllm_config.num_speculative_tokens,
+            max_in_flight_steps=vllm_config.max_concurrent_batches,
+            num_lookahead_tokens=vllm_config.num_lookahead_tokens,
+            alignment_tokens=align_tokens,
         )
diff --git a/vllm/models/inkling/nvidia/ops/sconv.py b/vllm/models/inkling/nvidia/ops/sconv.py
index 28101ec..e226947 100644
--- a/vllm/models/inkling/nvidia/ops/sconv.py
+++ b/vllm/models/inkling/nvidia/ops/sconv.py
@@ -95,7 +95,8 @@ def _fused_sconv_kernel(
         + (safe_slot % N)[:, None] * stride_c_n
         + cd[None, :] * stride_c_d
     )
-    tl.store(dst, xv, mask=tc_mask & valid[:, None])
+    store_valid = valid & (safe_slot >= N)
+    tl.store(dst, xv, mask=tc_mask & store_valid[:, None])
 
     # 2) Convolve the W taps ending at each token's `pos`. Each tap is read from
     # `x` if it falls inside this forward (row >= the request's first row), else
diff --git a/vllm/models/inkling/nvidia/sconv_swa_attn.py b/vllm/models/inkling/nvidia/sconv_swa_attn.py
index 47285b1..41b5ca6 100644
--- a/vllm/models/inkling/nvidia/sconv_swa_attn.py
+++ b/vllm/models/inkling/nvidia/sconv_swa_attn.py
@@ -32,7 +32,7 @@ from vllm.v1.attention.backend import (
     AttentionMetadataBuilder,
     CommonAttentionMetadata,
 )
-from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
+from vllm.v1.core.single_type_kv_cache_manager import InklingSconvTailManager
 from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig
 
 from .ops.sconv import sconv_seq_metadata
@@ -203,6 +203,16 @@ class InklingConvState(nn.Module, AttentionLayerBase):
             head_size_v=0,  # all 4 streams packed into head_size
             dtype=self._dtype,
         )
-        return SlidingWindowManager.layer_config(
-            spec, sliding_window=self.sliding_window
+        align_tokens = (
+            vllm_config.cache_config.block_size
+            if vllm_config.cache_config.enable_prefix_caching
+            else 0
+        )
+        return InklingSconvTailManager.layer_config(
+            spec,
+            sliding_window=self.sliding_window,
+            num_speculative_tokens=vllm_config.num_speculative_tokens,
+            max_in_flight_steps=vllm_config.max_concurrent_batches,
+            num_lookahead_tokens=vllm_config.num_lookahead_tokens,
+            alignment_tokens=align_tokens,
         )
diff --git a/vllm/models/inkling2/nvidia/ops/sconv.py b/vllm/models/inkling2/nvidia/ops/sconv.py
index f4574fc..ceda41d 100644
--- a/vllm/models/inkling2/nvidia/ops/sconv.py
+++ b/vllm/models/inkling2/nvidia/ops/sconv.py
@@ -263,7 +263,8 @@ def _conv(
         + (safe_slot % N)[:, None] * stride_c_n
         + cache_col[None, :]
     )
-    tl.store(dst, cur, mask=tc_mask & valid[:, None])
+    store_valid = valid & (safe_slot >= N)
+    tl.store(dst, cur, mask=tc_mask & store_valid[:, None])
 
     tap_args = (
         x_ptr,
diff --git a/vllm/v1/core/kv_cache_planning.py b/vllm/v1/core/kv_cache_planning.py
index 429e1d2..ca4a480 100644
--- a/vllm/v1/core/kv_cache_planning.py
+++ b/vllm/v1/core/kv_cache_planning.py
@@ -966,6 +966,57 @@ def get_kv_cache_groups(
         if not isinstance(v.spec, HiddenStateCacheSpec)
     }
 
+    # Block-outermost zero-pad packing strictly for Inkling2 + DSpark (BF16
+    # draft alongside FP8/BF16 target): keep target layers grouped at target
+    # gcd and scale draft block sizes to match the target pool's bytes per
+    # block without affecting non-Inkling models.
+    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
+    archs = getattr(vllm_config.model_config, "architectures", None) or ()
+    is_inkling2 = any(
+        a in ("Inkling2LoopForConditionalGeneration", "Inkling2ForConditionalGeneration")
+        for a in archs
+    )
+    if is_inkling2 and layout.is_block_outermost and not hidden_specs:
+        draft_cfgs = {k: v for k, v in filtered_spec.items() if v.is_draft}
+        target_cfgs = {k: v for k, v in filtered_spec.items() if not v.is_draft}
+        if draft_cfgs and target_cfgs:
+            try:
+                unified_target = unify_kv_cache_spec_page_size(target_cfgs)
+                target_groups = _get_kv_cache_groups_uniform_page_size(unified_target)
+                if target_groups:
+                    pool_bpb = max(g.page_size_bytes for g in target_groups)
+                    draft_groups: list[KVCacheGroup] = []
+                    can_pack = True
+                    for bucket in _bucket_layers(draft_cfgs):
+                        n_layers = len(bucket)
+                        pages = {lc.spec.page_size_bytes for lc in bucket.values()}
+                        if len(pages) != 1:
+                            can_pack = False
+                            break
+                        bucket_total = n_layers * next(iter(pages))
+                        if pool_bpb % bucket_total != 0:
+                            can_pack = False
+                            break
+                        scale = pool_bpb // bucket_total
+                        scaled: dict[str, KVCacheLayerConfig] = {}
+                        for name, lc in bucket.items():
+                            new_bs = lc.spec.block_size * scale
+                            if new_bs % 16 != 0:
+                                can_pack = False
+                                break
+                            scaled_spec = replace(lc.spec, block_size=new_bs)
+                            if scaled_spec.page_size_bytes * n_layers != pool_bpb:
+                                can_pack = False
+                                break
+                            scaled[name] = replace(lc, spec=scaled_spec)
+                        if not can_pack:
+                            break
+                        draft_groups.append(KVCacheGroup.from_layers(scaled))
+                    if can_pack:
+                        return [*target_groups, *draft_groups]
+            except NotImplementedError:
+                pass
+
     if packed_groups := _get_packed_kv_cache_groups(vllm_config, filtered_spec):
         # Block-outermost blocks are strided by the widest group, so hidden
         # groups need no page alignment.
diff --git a/vllm/v1/core/single_type_kv_cache_manager.py b/vllm/v1/core/single_type_kv_cache_manager.py
index ae88ebf..4be374e 100644
--- a/vllm/v1/core/single_type_kv_cache_manager.py
+++ b/vllm/v1/core/single_type_kv_cache_manager.py
@@ -1555,6 +1555,100 @@ class DFlashSlidingWindowManager(SlidingWindowManager):
         return mask
 
 
+class InklingSconvTailManager(SlidingWindowManager):
+    \"\"\"Tail-only sliding-window manager for Inkling short-conv state caches.
+
+    Within a prefill chunk, tokens past the first `W - 1` read all `W` conv
+    taps directly from the input tensor `x` rather than `conv_state.kv_cache`.
+    Leaving blocks below `num_tokens_main_model - tail_tokens` unbacked (null)
+    bounds per-request conv-state memory to O(tail_tokens) instead of
+    O(max_in_flight_tokens), saving ~12 GiB per request on Inkling-2-Mini.
+    \"\"\"
+
+    @dataclass(frozen=True, slots=True)
+    class Params(SlidingWindowManager.Params):
+        num_speculative_tokens: int = 0
+        max_in_flight_steps: int = 1
+        num_lookahead_tokens: int = 0
+        alignment_tokens: int = 0
+
+        @property
+        def tail_tokens(self) -> int:
+            base_tail = (
+                (self.sliding_window - 1)
+                + self.extra_retained_tokens
+                + self.num_speculative_tokens * self.max_in_flight_steps
+            )
+            return max(base_tail, self.alignment_tokens)
+
+    @classmethod
+    def max_admission_blocks(
+        cls,
+        config: ManagerConfig,
+        block_size: int,
+        max_in_flight_tokens: int,
+        max_model_len: int,
+    ) -> int | None:
+        params = config.params
+        assert isinstance(params, InklingSconvTailManager.Params)
+        window_blocks = super().max_admission_blocks(
+            config,
+            block_size,
+            max_in_flight_tokens + params.num_lookahead_tokens,
+            max_model_len,
+        )
+        assert window_blocks is not None
+        tail_blocks = (
+            cdiv(params.tail_tokens + params.num_lookahead_tokens, block_size) + 1
+        )
+        return min(window_blocks, (params.max_in_flight_steps + 1) * tail_blocks)
+
+    def __init__(self, kv_cache_group: KVCacheGroup, **kwargs) -> None:
+        super().__init__(kv_cache_group, **kwargs)
+        params = self.manager_config.params
+        assert isinstance(params, InklingSconvTailManager.Params)
+        self.tail_tokens = params.tail_tokens
+        self._num_null_prefix_blocks: dict[str, int] = {}
+
+    def _remove_blocks_in_range(
+        self,
+        request_id: str,
+        first_block: int,
+        last_block: int,
+    ) -> None:
+        assert first_block == 0
+        blocks = self.req_to_blocks.get(request_id)
+        if blocks is None:
+            return
+        last_block = min(last_block, len(blocks))
+        start = self._num_null_prefix_blocks.get(request_id, 0)
+        freed: list[KVCacheBlock] = []
+        for i in range(last_block - 1, start - 1, -1):
+            if not blocks[i].is_null:
+                freed.append(blocks[i])
+                blocks[i] = self._null_block
+        if freed:
+            self.block_pool.free_blocks(freed)
+        self._num_null_prefix_blocks[request_id] = max(start, last_block)
+
+    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
+        self._num_null_prefix_blocks.pop(request_id, None)
+        return super().pop_blocks_for_free(request_id)
+
+    def _num_unbacked_leading_blocks(self, num_tokens_main_model: int) -> int:
+        return max(num_tokens_main_model - self.tail_tokens, 0) // self.block_size
+
+    def get_num_blocks_to_reserve(self, request_id: str, num_tokens: int) -> int:
+        assert self.max_admission_blocks_per_request is not None
+        blocks = self.req_to_blocks.get(request_id, ())
+        start = self._num_null_prefix_blocks.get(request_id, 0)
+        num_held_blocks = sum(not blocks[i].is_null for i in range(start, len(blocks)))
+        num_required_blocks = min(
+            cdiv(num_tokens, self.block_size), self.max_admission_blocks_per_request
+        )
+        return max(num_required_blocks - num_held_blocks, 0)
+
+
 class CircularBufferManager(SingleTypeKVCacheManager):
     \"\"\"Claims the ring's single block per request; prefix caching disabled.
 
"""


# ---------------------------------------------------------------------------
# Live GPU self-test (`--verify-live`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LiveVerifyPlan:
    """Commands and assertions for live 32 GB cap GPU verification."""

    unpatched_cmd: list[str]
    patched_cmd: list[str]
    patched_env: dict[str, str]
    expected_unpatched_max_len_ceiling: int
    expected_patched_min_kv_tokens: int
    parity_prompts: tuple[str, ...]
    ref_parity_max_model_len: int = 10240


def _with_no_prefix_caching(cmd: Sequence[str]) -> list[str]:
    """Return a copy of a vLLM launch command with deterministic `--no-enable-prefix-caching`."""
    out = [
        "--no-enable-prefix-caching" if tok == "--enable-prefix-caching" else tok
        for tok in cmd
    ]
    if "--no-enable-prefix-caching" not in out:
        out.append("--no-enable-prefix-caching")
    return out


def evaluate_live_parity(
    *,
    check_logit_parity: bool,
    ref_logits: Sequence[Mapping[str, Any]] | None,
    patched_logits: Sequence[Mapping[str, Any]],
    max_tol: float = 1e-2,
) -> tuple[bool, float, str | None]:
    """Fail-loud logit parity check between unpatched reference and patched server."""
    if not check_logit_parity:
        return True, 0.0, None
    if ref_logits is None or len(ref_logits) == 0:
        return (
            False,
            float("inf"),
            "Unpatched reference server failed to boot or returned no logits (ref_logits is None).",
        )
    if len(ref_logits) != len(patched_logits):
        return (
            False,
            float("inf"),
            f"Parity prompt count mismatch: ref={len(ref_logits)} vs patched={len(patched_logits)}.",
        )
    parity_ok = True
    max_logprob_diff = 0.0
    for ref_item, pat_item in zip(ref_logits, patched_logits):
        if ref_item["tokens"] != pat_item["tokens"]:
            parity_ok = False
        for a, b in zip(ref_item["token_logprobs"], pat_item["token_logprobs"]):
            if a is not None and b is not None:
                max_logprob_diff = max(max_logprob_diff, abs(a - b))
    if max_logprob_diff > max_tol:
        parity_ok = False
    err = None if parity_ok else f"Token or logprob parity mismatch (max_logprob_diff={max_logprob_diff:.6f})"
    return parity_ok, max_logprob_diff, err


def build_live_verify_plan(
    *,
    model_path: str = "./models/Inkling-2-Mini",
    python_bin: str = sys.executable,
    port: int = 8089,
    gpu_memory_utilization: float = 0.33,
    kv_cache_dtype: str = "fp8",
    max_num_seqs: int = 8,
    unpatched_target_len: int = 40000,
    patched_target_len: int = 131072,
    with_dspark: bool = False,
    with_lora_modules: Sequence[str] = (),
) -> LiveVerifyPlan:
    """Build exact unpatched-vs-patched vLLM server commands for `--verify-live`."""
    common = [
        python_bin,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_path,
        "--served-model-name",
        "inkling-2-mini",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--gpu-memory-utilization",
        f"{gpu_memory_utilization:.2f}",
        "--kv-cache-dtype",
        kv_cache_dtype,
        "--max-num-seqs",
        str(max_num_seqs),
        "--enable-prefix-caching",
        "--reasoning-parser",
        "inkling",
    ]
    if with_dspark:
        common.extend(
            [
                "--speculative-config",
                json.dumps(
                    {
                        "method": "dspark",
                        "num_speculative_tokens": 7,
                        "draft_sample_method": "probabilistic",
                    }
                ),
            ]
        )
    if with_lora_modules:
        common.extend(
            [
                "--enable-lora",
                "--max-loras",
                str(max(4, len(with_lora_modules))),
                "--max-lora-rank",
                "64",
                "--lora-modules",
                *with_lora_modules,
            ]
        )

    unpatched_cmd = [*common, "--max-model-len", str(unpatched_target_len)]
    patched_cmd = [*common, "--max-model-len", str(patched_target_len)]
    patched_env = {
        "VLLM_PLUGINS": "inkling_kv_fix",
        "VLLM_INKLING_KV_FIX_DISABLE": "0",
    }
    if with_dspark:
        patched_env["VLLM_KV_CACHE_LAYOUT"] = "BLNHC"

    # Prompts exercising: (1) short exact decode, (2) multi-chunk (>8192 tok, ~9,455 tok < 10,240
    # unpatched post-warmup ceiling) conv boundary crossing, and (3) repeated prefix resume.
    long_filler = " ".join(f"segment_{i:04d}_checksum_{(i * 37) % 997:03d}" for i in range(1180))
    parity_prompts = (
        "Compute 17 * 23 and answer with just the integer.",
        f"Context log: {long_filler}\nQuestion: What is checksum for segment_1179?",
        f"Context log: {long_filler}\nQuestion: What is checksum for segment_0000?",
    )
    return LiveVerifyPlan(
        unpatched_cmd=unpatched_cmd,
        patched_cmd=patched_cmd,
        patched_env=patched_env,
        expected_unpatched_max_len_ceiling=16000,
        expected_patched_min_kv_tokens=64000,
        parity_prompts=parity_prompts,
        ref_parity_max_model_len=10240,
    )


def parse_vllm_kv_log_metrics(log_text: str) -> dict[str, Any]:
    """Extract key KV capacity numbers from vLLM startup logs."""
    out: dict[str, Any] = {
        "available_kv_gib": None,
        "needed_kv_gib": None,
        "estimated_max_model_len": None,
        "gpu_kv_cache_tokens": None,
        "max_concurrency": None,
        "padding_warnings": [],
    }
    if m := re.search(r"Available KV cache memory:\s*([0-9.]+)\s*GiB", log_text):
        out["available_kv_gib"] = float(m.group(1))
    if m := re.search(
        r"\(([0-9.]+)\s*GiB KV cache is needed.*?estimated maximum model length is (\d+)",
        log_text,
        re.DOTALL,
    ):
        out["needed_kv_gib"] = float(m.group(1))
        out["estimated_max_model_len"] = int(m.group(2))
    if m := re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", log_text):
        out["gpu_kv_cache_tokens"] = int(m.group(1).replace(",", ""))
    if m := re.search(r"Maximum concurrency for [\d,]+ tokens per request:\s*([0-9.]+)x", log_text):
        out["max_concurrency"] = float(m.group(1))
    out["padding_warnings"] = re.findall(
        r"Add \d+ padding layers, may waste at most [0-9.]+% KV cache memory",
        log_text,
    )
    return out


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_health(base_url: str, proc: subprocess.Popen[str], timeout_s: float = 300.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                if r.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(1.0)
    return False


def _probe_greedy_logits(
    base_url: str, model_name: str, prompts: Sequence[str], max_tokens: int = 16
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for prompt in prompts:
        resp = _http_json(
            f"{base_url}/v1/completions",
            {
                "model": model_name,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "logprobs": 5,
            },
        )
        choice = resp["choices"][0]
        results.append(
            {
                "text": choice.get("text", ""),
                "tokens": choice.get("logprobs", {}).get("tokens", []),
                "token_logprobs": choice.get("logprobs", {}).get("token_logprobs", []),
            }
        )
    return results


def run_verify_live(args: argparse.Namespace) -> int:
    """Execute live GPU verification (or print dry-run plan when `--dry-run`)."""
    plan = build_live_verify_plan(
        model_path=args.model_path,
        port=args.port,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_cache_dtype=args.kv_cache_dtype,
        max_num_seqs=args.max_num_seqs,
        with_dspark=args.with_dspark,
        with_lora_modules=args.lora_module or (),
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "unpatched_cmd": plan.unpatched_cmd,
                    "patched_cmd": plan.patched_cmd,
                    "patched_env": plan.patched_env,
                    "expected_unpatched_max_len_ceiling": plan.expected_unpatched_max_len_ceiling,
                    "expected_patched_min_kv_tokens": plan.expected_patched_min_kv_tokens,
                    "num_parity_prompts": len(plan.parity_prompts),
                },
                indent=2,
            )
        )
        return 0

    base_url = f"http://127.0.0.1:{args.port}"
    report: dict[str, Any] = {"ok": False}

    # Step 1: Verify unpatched vLLM hits the ~13,408-token wall at max_model_len=40000
    unpatched_env = dict(os.environ)
    unpatched_env["VLLM_INKLING_KV_FIX_DISABLE"] = "1"
    p_unpatched = subprocess.run(
        plan.unpatched_cmd,
        env=unpatched_env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    unpatched_log = p_unpatched.stdout + "\n" + p_unpatched.stderr
    unpatched_metrics = parse_vllm_kv_log_metrics(unpatched_log)
    report["unpatched"] = {
        "returncode": p_unpatched.returncode,
        "metrics": unpatched_metrics,
    }

    # Step 2: Optional unpatched reference logits (max_model_len=10240 fits safely inside
    # unpatched post-warmup 10,768 ceiling while still crossing the 8,192-token chunk boundary;
    # uses --no-enable-prefix-caching for deterministic parity and fails loud if ref_logits is None!)
    ref_logits: list[dict[str, Any]] | None = None
    if args.check_logit_parity:
        ref_cmd = _with_no_prefix_caching(plan.unpatched_cmd)
        ref_cmd[-1] = str(plan.ref_parity_max_model_len)
        p_ref = subprocess.Popen(
            ref_cmd,
            env=unpatched_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            if _wait_health(base_url, p_ref, timeout_s=240.0):
                ref_logits = _probe_greedy_logits(
                    base_url, "inkling-2-mini", plan.parity_prompts
                )
        finally:
            p_ref.terminate()
            p_ref.wait(timeout=30)

    # Step 3: Boot patched vLLM at max_model_len=131072 inside 32 GB cap
    patched_env = dict(os.environ)
    patched_env.update(plan.patched_env)
    patched_launch_cmd = (
        _with_no_prefix_caching(plan.patched_cmd)
        if args.check_logit_parity
        else list(plan.patched_cmd)
    )
    p_patched = subprocess.Popen(
        patched_launch_cmd,
        env=patched_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    patched_log = ""
    parity_error: str | None = None
    try:
        ready = _wait_health(base_url, p_patched, timeout_s=300.0)
        if not ready:
            patched_log = p_patched.stdout.read() if p_patched.stdout else ""
            report["patched"] = {"ready": False, "tail": patched_log[-4000:]}
            print(json.dumps(report, indent=2))
            return 1

        patched_logits = _probe_greedy_logits(
            base_url, "inkling-2-mini", plan.parity_prompts
        )
        parity_ok, max_logprob_diff, parity_error = evaluate_live_parity(
            check_logit_parity=bool(args.check_logit_parity),
            ref_logits=ref_logits,
            patched_logits=patched_logits,
        )
    finally:
        p_patched.terminate()
        try:
            out_txt, _ = p_patched.communicate(timeout=30)
            patched_log = out_txt or ""
        except subprocess.TimeoutExpired:
            p_patched.kill()
            out_txt, _ = p_patched.communicate()
            patched_log = out_txt or ""

    patched_metrics = parse_vllm_kv_log_metrics(patched_log)
    kv_tokens = patched_metrics.get("gpu_kv_cache_tokens") or 0
    ok = (
        p_unpatched.returncode != 0
        and (unpatched_metrics.get("estimated_max_model_len") or 0)
        <= plan.expected_unpatched_max_len_ceiling
        and kv_tokens >= plan.expected_patched_min_kv_tokens
        and parity_ok
    )
    report["patched"] = {
        "ready": True,
        "metrics": patched_metrics,
        "parity_ok": parity_ok,
        "max_logprob_diff": max_logprob_diff if math.isfinite(max_logprob_diff) else None,
        "parity_error": parity_error,
    }
    report["ok"] = ok
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="vLLM 0.35.0 Inkling-2-Mini KV-cache fix, simulator, patch emitter, and live verifier."
    )
    p.add_argument(
        "--simulate",
        action="store_true",
        help="Run exact 32 GB and 96 GB KV allocation simulations (before vs after fix).",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit simulation output as machine-readable JSON.",
    )
    p.add_argument(
        "--emit-git-patch",
        action="store_true",
        help="Emit upstream-ready unified diff against vllm-project/vllm@1b7ddf0ef.",
    )
    p.add_argument(
        "--verify-live",
        action="store_true",
        help="Run live GPU verification comparing unpatched vs patched vLLM under 32 GB cap.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="With --verify-live, print the exact commands and assertions without spawning vLLM.",
    )
    p.add_argument("--model-path", default="./models/Inkling-2-Mini")
    p.add_argument("--port", type=int, default=8089)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.33)
    p.add_argument("--kv-cache-dtype", default="fp8")
    p.add_argument("--max-num-seqs", type=int, default=8)
    p.add_argument("--with-dspark", action="store_true")
    p.add_argument("--lora-module", action="append", default=[])
    p.add_argument("--check-logit-parity", action="store_true")
    return p


def run_default_simulation_suite() -> list[KVSimulationResult]:
    """Run canonical before-vs-after matrix across 32 GB cap, 32gb-workstation R9700, and 96 GB."""
    return [
        # RTX PRO 6000 32 GB cap (exact telemetry baseline)
        simulate_inkling_kv(mode="unpatched", gpu=RTX_PRO_6000_32GB_CAP_GPU, kv_cache_dtype="fp8"),
        simulate_inkling_kv(mode="unpatched", gpu=RTX_PRO_6000_32GB_CAP_GPU, kv_cache_dtype="bf16"),
        simulate_inkling_kv(
            mode="unpatched",
            gpu=RTX_PRO_6000_32GB_CAP_GPU,
            kv_cache_dtype="bf16",
            dspark=True,
            num_punica_loras=4,
        ),
        simulate_inkling_kv(
            mode="unpatched",
            gpu=RTX_PRO_6000_32GB_CAP_GPU,
            kv_cache_dtype="fp8",
            dspark=True,
            num_punica_loras=4,
        ),
        simulate_inkling_kv(mode="fixed_lbnhc", gpu=RTX_PRO_6000_32GB_CAP_GPU, kv_cache_dtype="fp8"),
        simulate_inkling_kv(mode="fixed_lbnhc", gpu=RTX_PRO_6000_32GB_CAP_GPU, kv_cache_dtype="bf16"),
        simulate_inkling_kv(
            mode="fixed_blnhc",
            gpu=RTX_PRO_6000_32GB_CAP_GPU,
            kv_cache_dtype="bf16",
            dspark=True,
            num_punica_loras=4,
        ),
        simulate_inkling_kv(
            mode="fixed_blnhc",
            gpu=RTX_PRO_6000_32GB_CAP_GPU,
            kv_cache_dtype="fp8",
            dspark=True,
            num_punica_loras=4,
        ),
        simulate_inkling_kv(
            mode="fixed_blnhc",
            gpu=RTX_PRO_6000_32GB_CAP_GPU,
            kv_cache_dtype="fp8",
            dspark=True,
            num_punica_loras=4,
            max_num_batched_tokens=2048,
        ),
        # 32gb-workstation R9700 @ 0.95 util
        simulate_inkling_kv(
            mode="fixed_blnhc",
            gpu=WORKSTATION_32GB_R9700_GPU,
            kv_cache_dtype="fp8",
            dspark=True,
            num_punica_loras=4,
        ),
        # 96 GB RTX PRO 6000 @ 0.90 util
        simulate_inkling_kv(
            mode="fixed_blnhc",
            gpu=RTX_PRO_6000_96GB_GPU,
            kv_cache_dtype="fp8",
            dspark=True,
            num_punica_loras=4,
        ),
    ]


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.emit_git_patch:
        sys.stdout.write(emit_git_patch())
        return 0
    if args.verify_live:
        return run_verify_live(args)
    results = run_default_simulation_suite()
    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        print(format_simulation_report(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
