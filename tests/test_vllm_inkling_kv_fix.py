#!/usr/bin/env python3
"""Comprehensive unit test suite for `sliderule.bench.vllm_inkling_kv_fix`.

Covers:
1. Exact 32 GB VRAM cap telemetry reproduction (`13,408`-token 32 GB wall, `13.96/14.44/15.48 GiB`,
   `86.1%` conv-state bloat, DSpark BF16 `350.00%` / `18`-layer padding, DSpark FP8 `99` groups).
2. Post-fix capacity verification (`>= 64K-128K` context + 4x 66.78 MiB Punica LoRAs + DSpark
   inside `32 GB` VRAM on RTX PRO 6000 32 GB cap and 32gb-workstation R9700, plus `96 GB` RTX PRO 6000).
3. Mock-vLLM end-to-end runtime patching, idempotency, clean revert, SM90/SM100 `conv_mix`
   null-slot fallback, and bit-exact causal 4-tap short-conv parity with poisoned `null_block` 0
   across short prompts, multi-chunk (>8192) prefill, decode, and DSpark k=7 rejection rollback.
4. SWA window preservation and strict non-Inkling model isolation (`Qwen3.6-35B-A3B`,
   `Qwen3.8-27B`, `LlamaForCausalLM`).
5. Fail-loud version/signature guards and upstream-already-fixed auto-detection.
6. Strict unified diff hunk-count validation for `--emit-git-patch` and CLI smoke tests.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import subprocess
import sys
import types
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sliderule.bench import vllm_inkling_kv_fix as kvfix  # noqa: E402


BLACKWELL_32GB_CAP_40K_LOG_FIXTURE = """\
(EngineCore_DP0 pid=100) INFO: Available KV cache memory: 11.07 GiB
(EngineCore_DP0 pid=100) ValueError: To serve at least one request with the models's max seq len (40000), (13.96 GiB KV cache is needed, which is larger than the available KV cache memory (11.07 GiB). Based on the available memory, the estimated maximum model length is 13408.
"""


# ---------------------------------------------------------------------------
# Faithful mock-vLLM runtime builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MockAttentionSpec:
    block_size: int
    num_kv_heads: int
    head_size: int
    head_size_v: int = 128
    dtype_bytes: int = 2
    dtype: str = "bfloat16"

    @property
    def page_size_bytes(self) -> int:
        # Matches vLLM AttentionSpec: (head_size + head_size_v) * H * bs * dtype_bytes
        return self.block_size * self.num_kv_heads * (self.head_size + self.head_size_v) * self.dtype_bytes


@dataclass(frozen=True)
class MockManagerConfig:
    params: Any


@dataclass(frozen=True)
class MockLayerConfig:
    spec: MockAttentionSpec
    manager_cls: type
    manager_config: MockManagerConfig
    is_draft: bool = False


@dataclass(frozen=True)
class MockKVCacheGroup:
    layer_names: tuple[str, ...]
    kv_cache_specs: dict[str, MockAttentionSpec]
    manager_cls: type
    manager_config: MockManagerConfig
    block_size: int

    @property
    def page_size_bytes(self) -> int:
        return sum(s.page_size_bytes for s in self.kv_cache_specs.values())

    @classmethod
    def from_layers(cls, layers: dict[str, MockLayerConfig]) -> "MockKVCacheGroup":
        first = next(iter(layers.values()))
        return cls(
            layer_names=tuple(layers.keys()),
            kv_cache_specs={k: v.spec for k, v in layers.items()},
            manager_cls=first.manager_cls,
            manager_config=first.manager_config,
            block_size=first.spec.block_size,
        )


@dataclass
class MockBlock:
    block_id: int

    @property
    def is_null(self) -> bool:
        return self.block_id == 0


class MockBlockPool:
    def __init__(self, num_blocks: int = 4096) -> None:
        self.null_block = MockBlock(0)
        self._free: list[MockBlock] = [MockBlock(i) for i in range(1, num_blocks)]
        self.peak_allocated: int = 0
        self.currently_allocated: int = 0

    def get_new_blocks(self, n: int) -> list[MockBlock]:
        assert len(self._free) >= n, f"OOM in MockBlockPool: need {n}, have {len(self._free)}"
        out = [self._free.pop(0) for _ in range(n)]
        self.currently_allocated += n
        self.peak_allocated = max(self.peak_allocated, self.currently_allocated)
        return out

    def free_blocks(self, blocks: list[MockBlock]) -> None:
        for b in blocks:
            if not b.is_null:
                self._free.append(b)
                self.currently_allocated -= 1


class MockFullAttentionManager:
    @dataclass(frozen=True, slots=True)
    class Params:
        pass

    @classmethod
    def layer_config(cls, spec: MockAttentionSpec, *, is_draft: bool = False) -> MockLayerConfig:
        return MockLayerConfig(
            spec=spec,
            manager_cls=cls,
            manager_config=MockManagerConfig(params=cls.Params()),
            is_draft=is_draft,
        )


class MockSlidingWindowManager:
    @dataclass(frozen=True, slots=True)
    class Params:
        sliding_window: int
        extra_retained_tokens: int = 0
        bounded_replay: bool = False

    @classmethod
    def layer_config(
        cls,
        spec: MockAttentionSpec,
        *,
        is_draft: bool = False,
        **kwargs: Any,
    ) -> MockLayerConfig:
        return MockLayerConfig(
            spec=spec,
            manager_cls=cls,
            manager_config=MockManagerConfig(params=cls.Params(**kwargs)),
            is_draft=is_draft,
        )

    @classmethod
    def sliding_window_reach(cls, config: MockManagerConfig) -> int:
        return config.params.sliding_window - 1 + config.params.extra_retained_tokens

    @classmethod
    def max_admission_blocks(
        cls,
        config: MockManagerConfig,
        block_size: int,
        max_in_flight_tokens: int,
        max_model_len: int,
    ) -> int:
        params = config.params
        num_tokens = min(
            params.sliding_window - 1 + params.extra_retained_tokens + max_in_flight_tokens,
            max_model_len,
        )
        return kvfix.cdiv(num_tokens, block_size) + 1

    def __init__(
        self,
        kv_cache_group: MockKVCacheGroup,
        *,
        block_pool: MockBlockPool,
        max_admission_blocks_per_request: int | None = None,
    ) -> None:
        self.kv_cache_group = kv_cache_group
        self.manager_config = kv_cache_group.manager_config
        self.block_size = kv_cache_group.block_size
        self.block_pool = block_pool
        self._null_block = block_pool.null_block
        self.num_retained_tokens = self.sliding_window_reach(self.manager_config)
        self.max_admission_blocks_per_request = max_admission_blocks_per_request
        self.req_to_blocks: dict[str, list[MockBlock]] = {}

    def _num_unbacked_leading_blocks(self, num_tokens_main_model: int) -> int:
        return 0

    def _remove_blocks_in_range(self, request_id: str, first_block: int, last_block: int) -> None:
        blocks = self.req_to_blocks.get(request_id)
        if blocks is None:
            return
        last_block = min(last_block, len(blocks))
        freed: list[MockBlock] = []
        for i in range(last_block - 1, first_block - 1, -1):
            if blocks[i].is_null:
                break
            freed.append(blocks[i])
            blocks[i] = self._null_block
        if freed:
            self.block_pool.free_blocks(freed)

    def remove_skipped_blocks(self, request_id: str, num_computed_tokens: int) -> None:
        last_useful = num_computed_tokens - self.num_retained_tokens
        last_block = max(last_useful, 0) // self.block_size
        if last_block > 0:
            self._remove_blocks_in_range(request_id, 0, last_block)

    def allocate_new_blocks(self, request_id: str, num_tokens: int) -> list[MockBlock]:
        blocks = self.req_to_blocks.setdefault(request_id, [])
        num_needed = kvfix.cdiv(num_tokens, self.block_size)
        if num_needed <= len(blocks):
            return []
        unbacked_end = self._num_unbacked_leading_blocks(num_tokens)
        start = len(blocks)
        num_null = max(0, min(num_needed, unbacked_end) - start)
        num_real = (num_needed - start) - num_null
        new_blocks: list[MockBlock] = [self._null_block] * num_null
        if num_real > 0:
            new_blocks.extend(self.block_pool.get_new_blocks(num_real))
        blocks.extend(new_blocks)
        return new_blocks

    def pop_blocks_for_free(self, request_id: str) -> list[MockBlock]:
        blocks = self.req_to_blocks.pop(request_id, [])
        freed = [b for b in blocks if not b.is_null]
        if freed:
            self.block_pool.free_blocks(freed)
        return freed

    def get_num_blocks_to_reserve(self, request_id: str, num_tokens: int) -> int:
        assert self.max_admission_blocks_per_request is not None
        held = sum(not b.is_null for b in self.req_to_blocks.get(request_id, ()))
        req = min(kvfix.cdiv(num_tokens, self.block_size), self.max_admission_blocks_per_request)
        return max(req - held, 0)


def _mock_unify_page_size(layer_configs: dict[str, MockLayerConfig]) -> dict[str, MockLayerConfig]:
    max_page = max(lc.spec.page_size_bytes for lc in layer_configs.values())
    out: dict[str, MockLayerConfig] = {}
    for k, lc in layer_configs.items():
        assert max_page % lc.spec.page_size_bytes == 0
        scale = max_page // lc.spec.page_size_bytes
        out[k] = replace(lc, spec=replace(lc.spec, block_size=lc.spec.block_size * scale))
    return out


def _mock_bucket_layers(layer_configs: dict[str, MockLayerConfig]) -> list[dict[str, MockLayerConfig]]:
    buckets: dict[tuple[Any, ...], dict[str, MockLayerConfig]] = {}
    for name, lc in layer_configs.items():
        key = (lc.manager_cls, lc.manager_config, lc.spec)
        buckets.setdefault(key, {})[name] = lc
    return list(buckets.values())


def _mock_uniform_groups(layer_configs: dict[str, MockLayerConfig]) -> list[MockKVCacheGroup]:
    buckets = _mock_bucket_layers(layer_configs)
    sizing = [
        b
        for b in buckets
        if not (
            all(lc.is_draft for lc in b.values())
            and issubclass(next(iter(b.values())).manager_cls, MockSlidingWindowManager)
        )
    ] or buckets
    group_size = min(len(b) for b in sizing)
    groups: list[MockKVCacheGroup] = []
    for b in buckets:
        names = list(b.keys())
        n_groups = kvfix.cdiv(len(names), group_size)
        for i in range(n_groups):
            sub = {n: b[n] for n in names[i::n_groups]}
            groups.append(MockKVCacheGroup.from_layers(sub))
    return groups


def build_mock_vllm_env(
    *,
    version: str = "0.35.0rc1.dev16+g1b7ddf0ef",
    include_sconv_ops: bool = True,
    include_conv_mix: bool = True,
    upstream_fixed: bool = False,
) -> dict[str, Any]:
    """Assemble an isolated in-memory mock vLLM module graph."""
    vllm_mod = types.SimpleNamespace(__version__=version)

    single_type_mod = types.SimpleNamespace(
        SlidingWindowManager=MockSlidingWindowManager,
        FullAttentionManager=MockFullAttentionManager,
    )
    if upstream_fixed:
        single_type_mod.InklingSconvTailManager = kvfix.build_inkling_sconv_tail_manager_cls(
            MockSlidingWindowManager
        )

    kv_interface_mod = types.SimpleNamespace(
        AttentionSpec=MockAttentionSpec,
        KVCacheLayerConfig=MockLayerConfig,
        KVCacheGroup=MockKVCacheGroup,
    )

    planning_calls: list[str] = []

    def orig_get_kv_cache_groups(vllm_config: Any, layer_configs: dict[str, MockLayerConfig]) -> list[MockKVCacheGroup]:
        planning_calls.append(
            ",".join(getattr(vllm_config.model_config, "architectures", ()))
        )
        unified = _mock_unify_page_size(layer_configs)
        return _mock_uniform_groups(unified)

    kv_planning_mod = types.SimpleNamespace(
        get_kv_cache_groups=orig_get_kv_cache_groups,
        unify_kv_cache_spec_page_size=_mock_unify_page_size,
        _get_kv_cache_groups_uniform_page_size=_mock_uniform_groups,
        _bucket_layers=_mock_bucket_layers,
        _calls=planning_calls,
    )

    class MockInklingConvStateNvidia:
        def __init__(self) -> None:
            self.block_size = 4
            self.num_kv_heads = 8
            self.head_size = 1024
            self.sliding_window = 4

        def get_kv_cache_config(self, vllm_config: Any) -> MockLayerConfig:
            spec = MockAttentionSpec(
                block_size=self.block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_size,
                head_size_v=0,
                dtype_bytes=2,
            )
            return MockSlidingWindowManager.layer_config(spec, sliding_window=self.sliding_window)

    class MockInklingConvStateAmd(MockInklingConvStateNvidia):
        pass

    sconv_nvidia = types.SimpleNamespace(
        __name__="vllm.models.inkling.nvidia.sconv_swa_attn",
        InklingConvState=MockInklingConvStateNvidia,
    )
    sconv_amd = types.SimpleNamespace(
        __name__="vllm.models.inkling.amd.sconv_swa_attn",
        InklingConvState=MockInklingConvStateAmd,
    )

    sconv_ops_modules: list[Any] = []
    if include_sconv_ops:
        # Simulate real Triton @jit: preserves `.fn` AND calls `inspect.getsource(fn)`
        # inside __init__ so any missing `linecache` entry fails loud just like Triton!
        class FakeJIT:
            def __init__(self, fn: Any) -> None:
                self.fn = fn
                self.src = inspect.getsource(fn)

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                return self.fn(*args, **kwargs)

        fake_triton = types.SimpleNamespace(jit=FakeJIT)

        def _conv(dst: Any, cur: Any, tc_mask: Any, valid: Any, safe_slot: int, N: int, tl: Any) -> None:
            tl.store(dst, cur, mask=tc_mask & valid[:, None])

        # Real Inkling2 ops/sconv.py ALSO defines outer `_sconv_kernel` which writes
        # `out_ptr`, NOT `cache_ptr`: plugin must patch `_conv` and NOT touch `_sconv_kernel`.
        def _sconv_kernel(out_ptr: Any, offs: Any, y: Any, mask: Any, tl: Any) -> None:
            tl.store(out_ptr + offs, y, mask=mask)

        def _fused_sconv_kernel(dst: Any, xv: Any, tc_mask: Any, valid: Any, safe_slot: int, N: int, tl: Any) -> None:
            tl.store(dst, xv, mask=tc_mask & valid[:, None])

        ops_v2 = types.SimpleNamespace(
            __name__="vllm.models.inkling2.nvidia.ops.sconv",
            triton=fake_triton,
            _conv=FakeJIT(_conv),
            _sconv_kernel=FakeJIT(_sconv_kernel),
        )
        ops_v1_nv = types.SimpleNamespace(
            __name__="vllm.models.inkling.nvidia.ops.sconv",
            triton=fake_triton,
            _fused_sconv_kernel=FakeJIT(_fused_sconv_kernel),
        )
        ops_amd = types.SimpleNamespace(
            __name__="vllm.models.inkling.amd.ops.sconv",
            triton=fake_triton,
            _fused_sconv_kernel=FakeJIT(_fused_sconv_kernel),
        )
        sconv_ops_modules = [ops_v2, ops_v1_nv, ops_amd]

    conv_mix_mod = None
    if include_conv_mix:
        mix_log: list[str] = []

        def orig_conv_mix(*args: Any, **kwargs: Any) -> str:
            mix_log.append("native_cuda")
            return "native_cuda"

        def mock_short_conv(*args: Any, **kwargs: Any) -> None:
            mix_log.append("triton_short_conv")

        def mock_attn_res(*args: Any, **kwargs: Any) -> str:
            mix_log.append("attn_res")
            return "triton_fallback"

        conv_mix_mod = types.SimpleNamespace(
            __name__="vllm.models.inkling2.nvidia.ops.conv_mix",
            current_platform=types.SimpleNamespace(
                is_device_capability_family=lambda f: f == 90
            ),
            conv_mix=orig_conv_mix,
            short_conv=mock_short_conv,
            attn_res=mock_attn_res,
            _log=mix_log,
        )

    return {
        "vllm_mod": vllm_mod,
        "single_type_mod": single_type_mod,
        "kv_planning_mod": kv_planning_mod,
        "kv_interface_mod": kv_interface_mod,
        "sconv_modules": [sconv_nvidia, sconv_amd],
        "sconv_ops_modules": sconv_ops_modules,
        "conv_mix_mod": conv_mix_mod,
    }


def make_mock_vllm_config(
    *,
    architecture: str = "Inkling2LoopForConditionalGeneration",
    is_block_outermost: bool = True,
    num_spec: int = 0,
    max_concurrent_batches: int = 2,
    disable_hybrid: bool = False,
    cache_block_size: int = 64,
    enable_prefix_caching: bool = True,
) -> Any:
    layout = types.SimpleNamespace(
        name="BLNHC" if is_block_outermost else "LBNHC",
        is_block_outermost=is_block_outermost,
    )
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(architectures=[architecture]),
        cache_config=types.SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: layout,
            block_size=cache_block_size,
            enable_prefix_caching=enable_prefix_caching,
        ),
        scheduler_config=types.SimpleNamespace(disable_hybrid_kv_cache_manager=disable_hybrid),
        speculative_config=(
            types.SimpleNamespace(num_speculative_tokens=num_spec) if num_spec else None
        ),
        num_speculative_tokens=num_spec,
        max_concurrent_batches=max_concurrent_batches,
        num_lookahead_tokens=num_spec,
    )


def build_inkling2_mock_layer_configs(
    *,
    target_dtype_bytes: int = 1,
    dspark: bool = True,
    conv_mgr_cls: type = MockSlidingWindowManager,
    num_spec: int = 7,
    max_steps: int = 2,
) -> dict[str, MockLayerConfig]:
    """Construct all 96 (base) or 99 (DSpark) Inkling-2-Mini KV layer configs."""
    layers: dict[str, MockLayerConfig] = {}
    t_spec = MockAttentionSpec(
        block_size=64,
        num_kv_heads=8,
        head_size=128,
        head_size_v=128,
        dtype_bytes=target_dtype_bytes,
    )
    for i in range(8):
        layers[f"target.full.{i}"] = MockFullAttentionManager.layer_config(t_spec)
    for i in range(40):
        layers[f"target.swa.{i}"] = MockSlidingWindowManager.layer_config(
            t_spec, sliding_window=1024
        )
    conv_spec = MockAttentionSpec(
        block_size=4,
        num_kv_heads=8,
        head_size=1024,
        head_size_v=0,
        dtype_bytes=2,
    )
    conv_kw: dict[str, Any] = {"sliding_window": 4}
    if conv_mgr_cls is not MockSlidingWindowManager:
        conv_kw.update(
            num_speculative_tokens=num_spec if dspark else 0,
            max_in_flight_steps=max_steps,
            num_lookahead_tokens=num_spec if dspark else 0,
        )
    for i in range(48):
        layers[f"target.conv.{i}"] = conv_mgr_cls.layer_config(conv_spec, **conv_kw)
    if dspark:
        d_spec = MockAttentionSpec(
            block_size=64,
            num_kv_heads=8,
            head_size=128,
            head_size_v=128,
            dtype_bytes=2,  # DSpark always forces BF16 draft KV
        )
        layers["draft.full.0"] = MockFullAttentionManager.layer_config(d_spec, is_draft=True)
        for i in range(2):
            layers[f"draft.swa.{i}"] = MockSlidingWindowManager.layer_config(
                d_spec, sliding_window=1024, is_draft=True
            )
    return layers


# ---------------------------------------------------------------------------
# 1. Exact 32 GB VRAM cap telemetry reproduction
# ---------------------------------------------------------------------------


class TestBlackwell32GBCapForensicReproduction(unittest.TestCase):
    def test_base_fp8_32gb_exact_13408_wall_and_conv_share(self) -> None:
        res = kvfix.simulate_inkling_kv(
            mode="unpatched",
            gpu=kvfix.RTX_PRO_6000_32GB_CAP_GPU,
            kv_cache_dtype="fp8",
            dspark=False,
        )
        self.assertEqual(res.total_groups, 12)
        self.assertEqual(res.total_padding_layers, 0)
        self.assertEqual(res.max_padding_waste_pct, 0.0)
        self.assertEqual(res.pool_bytes_per_block, 1024 * kvfix.KIB)
        self.assertEqual(kvfix.format_gib(res.available_kv_bytes), "11.07")
        self.assertEqual(kvfix.format_gib(res.needed_bytes_by_len[40000]), "13.96")
        self.assertEqual(kvfix.format_gib(res.needed_bytes_by_len[72000]), "14.44")
        self.assertEqual(kvfix.format_gib(res.needed_bytes_by_len[140000]), "15.48")
        self.assertEqual(res.estimated_max_model_len, 13408)
        # Prove 86.1% of the 40K KV demand is InklingConvState, NOT padding layers
        self.assertEqual(res.blocks_by_kind_at_40k["target_full"], 625)
        self.assertEqual(res.blocks_by_kind_at_40k["target_swa"], 1365)
        self.assertEqual(res.blocks_by_kind_at_40k["conv_state"], 12300)
        conv_share = res.blocks_by_kind_at_40k["conv_state"] / sum(
            res.blocks_by_kind_at_40k.values()
        )
        self.assertAlmostEqual(conv_share, 12300 / 14290, places=6)
        self.assertGreater(conv_share, 0.86)

    def test_parse_32gb_cap_log_fixture_matches_simulator(self) -> None:
        log_text = BLACKWELL_32GB_CAP_40K_LOG_FIXTURE
        parsed = kvfix.parse_vllm_kv_log_metrics(log_text)
        sim = kvfix.simulate_inkling_kv(
            mode="unpatched", gpu=kvfix.RTX_PRO_6000_32GB_CAP_GPU, kv_cache_dtype="fp8"
        )
        self.assertEqual(parsed["available_kv_gib"], 11.07)
        self.assertEqual(parsed["needed_kv_gib"], 13.96)
        self.assertEqual(parsed["estimated_max_model_len"], 13408)
        self.assertEqual(parsed["estimated_max_model_len"], sim.estimated_max_model_len)
        self.assertEqual(parsed["padding_warnings"], [])

    def test_dspark_bf16_reproduces_exact_350_percent_padding_warning(self) -> None:
        res = kvfix.simulate_inkling_kv(
            mode="unpatched",
            gpu=kvfix.RTX_PRO_6000_32GB_CAP_GPU,
            kv_cache_dtype="bf16",
            dspark=True,
            num_punica_loras=4,
        )
        self.assertEqual(res.total_groups, 13)
        self.assertEqual(res.total_padding_layers, 18)
        self.assertAlmostEqual(res.max_padding_waste_pct, 350.0, places=4)
        self.assertIn(
            "Add 7 padding layers, may waste at most 350.00% KV cache memory",
            res.padding_warnings,
        )
        self.assertEqual(res.estimated_max_model_len, 9488)

    def test_dspark_fp8_reproduces_99_single_layer_group_fragmentation(self) -> None:
        res = kvfix.simulate_inkling_kv(
            mode="unpatched",
            gpu=kvfix.RTX_PRO_6000_32GB_CAP_GPU,
            kv_cache_dtype="fp8",
            dspark=True,
            num_punica_loras=4,
        )
        self.assertEqual(res.total_groups, 99)
        self.assertEqual(res.pool_bytes_per_block, 256 * kvfix.KIB)
        self.assertEqual(res.estimated_max_model_len, 11920)


# ---------------------------------------------------------------------------
# 2. Post-fix capacity verification
# ---------------------------------------------------------------------------


class TestPostFixCapacityTargets(unittest.TestCase):
    def test_fixed_base_fp8_breaks_past_128k_in_32gb(self) -> None:
        # Prefix-caching enabled (default: alignment_tokens=64 -> 100% multi-turn hit rate)
        res = kvfix.simulate_inkling_kv(
            mode="fixed_lbnhc",
            gpu=kvfix.RTX_PRO_6000_32GB_CAP_GPU,
            kv_cache_dtype="fp8",
        )
        self.assertEqual(res.total_groups, 12)
        self.assertEqual(res.total_padding_layers, 0)
        self.assertEqual(res.blocks_by_kind_at_40k["conv_state"], 162)  # down from 12,300 (75.9x)!
        self.assertEqual(res.estimated_max_model_len, 627520)
        self.assertGreaterEqual(res.estimated_max_model_len, 131072)
        self.assertGreater(res.max_concurrency_128k, 3.0)

        # Prefix-caching disabled (alignment_tokens=0 -> minimal 36-block conv floor)
        res_nopc = kvfix.simulate_inkling_kv(
            mode="fixed_lbnhc",
            gpu=kvfix.RTX_PRO_6000_32GB_CAP_GPU,
            kv_cache_dtype="fp8",
            enable_prefix_caching=False,
        )
        self.assertEqual(res_nopc.blocks_by_kind_at_40k["conv_state"], 36)
        self.assertEqual(res_nopc.estimated_max_model_len, 635584)

    def test_fixed_base_bf16_exceeds_128k_in_32gb(self) -> None:
        res = kvfix.simulate_inkling_kv(
            mode="fixed_lbnhc",
            gpu=kvfix.RTX_PRO_6000_32GB_CAP_GPU,
            kv_cache_dtype="bf16",
        )
        self.assertEqual(res.estimated_max_model_len, 269440)
        self.assertGreaterEqual(res.estimated_max_model_len, 131072)

    def test_fixed_blnhc_dspark_plus_4x_punica_lora_in_32gb(self) -> None:
        for gpu, min_expected_ctx in (
            (kvfix.RTX_PRO_6000_32GB_CAP_GPU, 440000),
            (kvfix.WORKSTATION_32GB_R9700_GPU, 390000),
            (kvfix.RTX_PRO_6000_96GB_GPU, 3200000),
        ):
            with self.subTest(gpu=gpu.label):
                res = kvfix.simulate_inkling_kv(
                    mode="fixed_blnhc",
                    gpu=gpu,
                    kv_cache_dtype="fp8",
                    dspark=True,
                    num_punica_loras=4,
                )
                self.assertEqual(res.layout, "BLNHC")
                self.assertEqual(res.total_groups, 14)
                self.assertEqual(res.total_padding_layers, 0)
                self.assertEqual(res.max_padding_waste_pct, 0.0)
                self.assertEqual(res.padding_warnings, ())
                self.assertGreaterEqual(res.estimated_max_model_len, min_expected_ctx)
                self.assertGreaterEqual(res.max_concurrency_128k, 2.2)

    def test_fixed_blnhc_dspark_bf16_eliminates_350pct_waste(self) -> None:
        self.assertEqual(
            kvfix.RTX_PRO_6000_32GB_CAP_GPU.total_vram_mib,
            kvfix.RTX_PRO_6000_96GB_GPU.total_vram_mib,
        )
        self.assertEqual(kvfix.RTX_PRO_6000_32GB_CAP_GPU.total_vram_mib, 97887.0)
        res = kvfix.simulate_inkling_kv(
            mode="fixed_blnhc",
            gpu=kvfix.RTX_PRO_6000_32GB_CAP_GPU,
            kv_cache_dtype="bf16",
            dspark=True,
            num_punica_loras=4,
        )
        self.assertEqual(res.total_groups, 14)
        self.assertEqual(res.total_padding_layers, 0)
        self.assertEqual(res.max_padding_waste_pct, 0.0)
        self.assertEqual(res.estimated_max_model_len, 204352)

    def test_chunk_2048_reduces_swa_floor_and_raises_max_context(self) -> None:
        r8k = kvfix.simulate_inkling_kv(
            mode="fixed_blnhc",
            gpu=kvfix.RTX_PRO_6000_32GB_CAP_GPU,
            kv_cache_dtype="fp8",
            dspark=True,
            num_punica_loras=4,
            max_num_batched_tokens=8192,
        )
        r2k = kvfix.simulate_inkling_kv(
            mode="fixed_blnhc",
            gpu=kvfix.RTX_PRO_6000_32GB_CAP_GPU,
            kv_cache_dtype="fp8",
            dspark=True,
            num_punica_loras=4,
            max_num_batched_tokens=2048,
        )
        self.assertGreater(r2k.estimated_max_model_len, r8k.estimated_max_model_len)
        self.assertLess(r2k.needed_bytes_by_len[131072], r8k.needed_bytes_by_len[131072])


# ---------------------------------------------------------------------------
# 3. Mock-vLLM runtime patching, causal conv bit-exactness, isolation
# ---------------------------------------------------------------------------


class TestMockVLLMRuntimeAndCausalParity(unittest.TestCase):
    def tearDown(self) -> None:
        kvfix.revert_vllm_inkling_kv_patch()

    def test_apply_idempotent_and_clean_revert(self) -> None:
        env = build_mock_vllm_env()
        st1 = kvfix.apply_vllm_inkling_kv_patch(**env)
        self.assertTrue(st1.applied)
        self.assertEqual(st1.reason, "patched")
        self.assertTrue(hasattr(env["single_type_mod"], "InklingSconvTailManager"))
        self.assertIn("kv_cache_planning.get_kv_cache_groups", st1.patched_targets)
        self.assertIn("vllm.models.inkling2.nvidia.ops.sconv._conv", st1.patched_targets)
        self.assertIn(
            "vllm.models.inkling.nvidia.ops.sconv._fused_sconv_kernel", st1.patched_targets
        )
        self.assertIn(
            "vllm.models.inkling.amd.ops.sconv._fused_sconv_kernel", st1.patched_targets
        )
        # Outer `_sconv_kernel` on Inkling2 writes `out_ptr`, must NOT be touched or crash!
        self.assertFalse(any(t.endswith("._sconv_kernel") for t in st1.patched_targets))
        self.assertIn(
            "store_valid = valid & (safe_slot >= N)",
            env["sconv_ops_modules"][0]._conv.src,
        )
        self.assertIn(
            "store_valid = valid & (safe_slot >= N)",
            env["sconv_ops_modules"][2]._fused_sconv_kernel.src,
        )
        self.assertTrue(any(t.endswith(".conv_mix") for t in st1.patched_targets))

        # Second call is a strict no-op
        st2 = kvfix.apply_vllm_inkling_kv_patch(**env)
        self.assertFalse(st2.applied)
        self.assertEqual(st2.reason, "already_applied")

        # Verify patched InklingConvState returns InklingSconvTailManager (both NVIDIA & AMD)
        cfg_base = make_mock_vllm_config(num_spec=0, max_concurrent_batches=2, enable_prefix_caching=True)
        for mod in env["sconv_modules"]:
            lc = mod.InklingConvState().get_kv_cache_config(cfg_base)
            self.assertIs(lc.manager_cls, env["single_type_mod"].InklingSconvTailManager)
            self.assertEqual(lc.manager_config.params.alignment_tokens, 64)
            self.assertEqual(lc.manager_config.params.tail_tokens, 64)
            adm = lc.manager_cls.max_admission_blocks(
                lc.manager_config, block_size=8, max_in_flight_tokens=16384, max_model_len=131072
            )
            self.assertEqual(adm, 27)  # down from 2,050 (75.9x)!

        cfg_base_nopc = make_mock_vllm_config(num_spec=0, max_concurrent_batches=2, enable_prefix_caching=False)
        lc_nopc = env["sconv_modules"][0].InklingConvState().get_kv_cache_config(cfg_base_nopc)
        self.assertEqual(lc_nopc.manager_config.params.alignment_tokens, 0)
        self.assertEqual(
            lc_nopc.manager_cls.max_admission_blocks(
                lc_nopc.manager_config, block_size=8, max_in_flight_tokens=16384, max_model_len=131072
            ),
            6,
        )

        cfg_dspark = make_mock_vllm_config(num_spec=7, max_concurrent_batches=2, enable_prefix_caching=True)
        lc_d = env["sconv_modules"][0].InklingConvState().get_kv_cache_config(cfg_dspark)
        self.assertEqual(lc_d.manager_config.params.tail_tokens, 64)
        adm_d = lc_d.manager_cls.max_admission_blocks(
            lc_d.manager_config, block_size=8, max_in_flight_tokens=16384, max_model_len=131072
        )
        self.assertEqual(adm_d, 30)

        # Clean revert restores everything
        self.assertTrue(kvfix.revert_vllm_inkling_kv_patch())
        self.assertFalse(kvfix.revert_vllm_inkling_kv_patch())
        self.assertFalse(hasattr(env["single_type_mod"], "InklingSconvTailManager"))
        lc_restored = env["sconv_modules"][0].InklingConvState().get_kv_cache_config(cfg_base)
        self.assertIs(lc_restored.manager_cls, MockSlidingWindowManager)

    def test_bit_exact_causal_sconv_with_poisoned_null_block_zero(self) -> None:
        """Simulate the exact 4-tap causal depthwise conv kernel (`_conv` at
        `vllm/models/inkling2/nvidia/ops/sconv.py:131-163,259-266`) across:
          - short prompt (3 tokens)
          - multi-chunk prefill (8192 + 8192 + 13 = 16,397 tokens)
          - autoregressive decode (10 single-token steps)
          - DSpark k=7 speculative verify + partial rejection rollback + next step
        Assert ZERO writes to physical block 0 (poisoned with NaN) and 0.0 exact diff.
        """
        tail_cls = kvfix.build_inkling_sconv_tail_manager_cls(MockSlidingWindowManager)
        W = 4
        N = 8
        weights = (0.125, -0.25, 0.5, 0.75)

        def run_workload(
            use_tail_manager: bool,
            chunks: list[tuple[int, int]],
            spec_step_reject_after: tuple[int, int] | None = None,
        ) -> tuple[list[float], int, bool]:
            """chunks = list of (start_pos, chunk_len)."""
            pool = MockBlockPool(num_blocks=4096)
            spec = MockAttentionSpec(block_size=N, num_kv_heads=8, head_size=1024, head_size_v=0)
            num_spec = 7 if spec_step_reject_after else 0
            if use_tail_manager:
                lc = tail_cls.layer_config(
                    spec,
                    sliding_window=W,
                    num_speculative_tokens=num_spec,
                    max_in_flight_steps=2,
                    num_lookahead_tokens=num_spec,
                )
            else:
                lc = MockSlidingWindowManager.layer_config(spec, sliding_window=W)
            grp = MockKVCacheGroup.from_layers({"conv.0": lc})
            adm = lc.manager_cls.max_admission_blocks(lc.manager_config, N, 16384, 131072)
            mgr = lc.manager_cls(grp, block_pool=pool, max_admission_blocks_per_request=adm)

            # Physical cache: block_id -> [N slots]; poison block 0 with NaN!
            cache: dict[int, list[float]] = {0: [float("nan")] * N}
            null_block_written = False

            def x_val(pos: int) -> float:
                return math.sin(pos * 0.0137 + 0.3)

            def exec_chunk(req_id: str, start_pos: int, length: int) -> list[float]:
                nonlocal null_block_written
                # Exact vLLM allocate_slots order: evict expired, then allocate new
                mgr.remove_skipped_blocks(req_id, start_pos)
                mgr.allocate_new_blocks(req_id, start_pos + length)
                bt = [b.block_id for b in mgr.req_to_blocks[req_id]]

                xs = [x_val(start_pos + i) for i in range(length)]
                ys: list[float] = []
                for row in range(length):
                    pos = start_pos + row
                    blk_id = bt[pos // N]
                    slot = blk_id * N + (pos % N)
                    # Store into cache (patched skips block_id == 0 i.e. slot < N)
                    if not use_tail_manager or slot >= N:
                        if blk_id == 0:
                            null_block_written = True
                        cache.setdefault(blk_id, [0.0] * N)[pos % N] = xs[row]
                    # 4-tap causal conv matching `_tap_sum` lines 131-163
                    acc = 0.0
                    for k in range(W):
                        lag = W - 1 - k
                        src = pos - lag
                        src_row = row - lag
                        if src < 0:
                            xt = 0.0
                        elif src_row >= 0:
                            xt = xs[src_row]  # intra-forward tap
                        else:
                            src_blk = bt[src // N]
                            xt = cache[src_blk][src % N]
                            if math.isnan(xt):
                                raise AssertionError(
                                    f"Read poisoned null_block at pos={pos}, src={src}, start={start_pos}"
                                )
                        acc += weights[k] * xt
                    ys.append(acc)
                return ys

            outputs: list[float] = []
            for start_pos, length in chunks:
                outputs.extend(exec_chunk("req1", start_pos, length))

            if spec_step_reject_after is not None:
                base_pos, accepted = spec_step_reject_after
                # Verify 8 tokens (1 base + 7 draft)
                verify_out = exec_chunk("req1", base_pos, 8)
                outputs.extend(verify_out[:accepted])
                # Rejection rollback: next step starts at base_pos + accepted!
                next_out = exec_chunk("req1", base_pos + accepted, 8)
                outputs.extend(next_out)

            mgr.pop_blocks_for_free("req1")
            self.assertEqual(pool.currently_allocated, 0)
            self.assertTrue(all(math.isnan(v) for v in cache[0]))
            return outputs, pool.peak_allocated, null_block_written

        # Case A: short 3-token prompt + 2 decode steps
        ref_short, _, _ = run_workload(False, [(0, 3), (3, 1), (4, 1)])
        fix_short, peak_short, wrote0_short = run_workload(True, [(0, 3), (3, 1), (4, 1)])
        self.assertFalse(wrote0_short)
        self.assertEqual(ref_short, fix_short)
        self.assertLessEqual(peak_short, 2)

        # Case B: multi-chunk prefill (8192 + 8192 + 13 = 16,397 tokens) + 10 decode steps
        long_chunks = [(0, 8192), (8192, 8192), (16384, 13)] + [(16397 + i, 1) for i in range(10)]
        ref_long, peak_ref, _ = run_workload(False, long_chunks)
        fix_long, peak_fix, wrote0_long = run_workload(True, long_chunks)
        self.assertFalse(wrote0_long)
        self.assertEqual(len(ref_long), 16407)
        self.assertEqual(ref_long, fix_long)  # Bit-exact 0.0 max diff on every token!
        self.assertGreaterEqual(peak_ref, 1024)
        self.assertLessEqual(peak_fix, 4)  # Massive reduction: >1024 blocks -> <=4 blocks!

        # Case C: multi-chunk prefill + DSpark k=7 verify + partial rejection (accept 3, reject 4)
        spec_chunks = [(0, 8192), (8192, 19)]
        ref_spec, _, _ = run_workload(False, spec_chunks, spec_step_reject_after=(8211, 3))
        fix_spec, peak_spec, wrote0_spec = run_workload(
            True, spec_chunks, spec_step_reject_after=(8211, 3)
        )
        self.assertFalse(wrote0_spec)
        self.assertEqual(ref_spec, fix_spec)
        self.assertLessEqual(peak_spec, 8)

    def test_prefix_cache_boundary_hit_and_interior_unbacked_miss(self) -> None:
        """Verify prefix caching with InklingSconvTailManager only hits backed blocks:
        - Interior unbacked blocks (block_id == 0) are never inserted into the prefix cache.
        - A request resuming at a backed tail boundary gets the exact conv taps; a request
          ending inside an unbacked interior sees a cache miss and recomputes safely.
        """
        tail_cls = kvfix.build_inkling_sconv_tail_manager_cls(MockSlidingWindowManager)
        N = 8
        pool = MockBlockPool(num_blocks=128)
        spec = MockAttentionSpec(block_size=N, num_kv_heads=8, head_size=1024, head_size_v=0)
        lc = tail_cls.layer_config(spec, sliding_window=4, max_in_flight_steps=2)
        grp = MockKVCacheGroup.from_layers({"conv.0": lc})
        adm = tail_cls.max_admission_blocks(lc.manager_config, N, 16384, 131072)
        mgr = tail_cls(grp, block_pool=pool, max_admission_blocks_per_request=adm)

        # Prefill 8192 tokens -> only trailing blocks around [8189..8191] are backed.
        mgr.allocate_new_blocks("req1", 8192)
        blocks = mgr.req_to_blocks["req1"]
        self.assertEqual(len(blocks), 1024)
        # Blocks 0..1022 are unbacked (null); block 1023 is backed.
        cached_block_indices = {i for i, b in enumerate(blocks) if not b.is_null}
        self.assertIn(1023, cached_block_indices)
        self.assertNotIn(0, cached_block_indices)
        self.assertNotIn(512, cached_block_indices)
        # Simulated SlidingWindowManager prefix lookup at interior h=4096 (block 511):
        # requires block 511 cached -> miss (0 hit) -> safe full recompute.
        interior_hit = 511 in cached_block_indices
        self.assertFalse(interior_hit)
        # Simulated lookup at boundary h=8192 (requires block 1023 cached for [8189..8191]):
        boundary_hit = 1023 in cached_block_indices
        self.assertTrue(boundary_hit)
        # Evicting up to 8192 frees everything below 8189 (still keeps block 1023!).
        mgr.remove_skipped_blocks("req1", 8192)
        self.assertFalse(mgr.req_to_blocks["req1"][1023].is_null)
        # Free releases all remaining physical blocks cleanly.
        mgr.pop_blocks_for_free("req1")
        self.assertEqual(pool.currently_allocated, 0)

    def test_prefix_cache_100pct_alignment_hit_across_all_64_remainders(self) -> None:
        """Prove `alignment_tokens=64` backs the latest 64-aligned prefix-cache boundary
        for 64/64 = 100% of prompt lengths (eliminating multi-turn alignment misses across arbitrary lengths).
        """
        tail_cls = kvfix.build_inkling_sconv_tail_manager_cls(MockSlidingWindowManager)
        align = 64
        for N in (4, 8):
            spec = MockAttentionSpec(block_size=N, num_kv_heads=8, head_size=1024, head_size_v=0)
            lc_aligned = tail_cls.layer_config(
                spec,
                sliding_window=4,
                num_speculative_tokens=7,
                max_in_flight_steps=2,
                num_lookahead_tokens=7,
                alignment_tokens=align,
            )
            self.assertEqual(lc_aligned.manager_config.params.tail_tokens, 64)
            grp = MockKVCacheGroup.from_layers({"conv.0": lc_aligned})
            adm = tail_cls.max_admission_blocks(lc_aligned.manager_config, N, 16384, 131072)

            # Check EVERY remainder r in 0..63 PLUS the exact live Blackwell prompt lengths
            test_lengths = [8192 + r for r in range(align)] + [32244, 64518, 122070]
            hits = 0
            for L in test_lengths:
                pool = MockBlockPool(num_blocks=256)
                mgr = tail_cls(grp, block_pool=pool, max_admission_blocks_per_request=adm)
                # Simulate final chunk reaching L
                mgr.allocate_new_blocks("req", L)
                blocks = mgr.req_to_blocks["req"]
                boundary_tok = (L // align) * align
                b_hit = boundary_tok // N - 1
                num_full = L // N
                self.assertLess(b_hit, num_full)
                self.assertFalse(
                    blocks[b_hit].is_null,
                    f"N={N}, L={L} (rem={L % align}): boundary block {b_hit} was NULL!",
                )
                hits += 1
                mgr.pop_blocks_for_free("req")
                self.assertEqual(pool.currently_allocated, 0)
            self.assertEqual(hits, len(test_lengths))

    def test_verify_live_parity_fail_loud_and_10240_plan(self) -> None:
        plan = kvfix.build_live_verify_plan()
        self.assertEqual(plan.ref_parity_max_model_len, 10240)
        self.assertIn("segment_1179", plan.parity_prompts[1])
        self.assertNotIn("segment_1549", plan.parity_prompts[1])

        ref_cmd = kvfix._with_no_prefix_caching(plan.unpatched_cmd)
        self.assertIn("--no-enable-prefix-caching", ref_cmd)
        self.assertNotIn("--enable-prefix-caching", ref_cmd)

        sample = [{"tokens": ["391"], "token_logprobs": [-0.01]}]
        # Fail loud when check_logit_parity=True and ref_logits is None!
        ok_none, diff_none, err_none = kvfix.evaluate_live_parity(
            check_logit_parity=True, ref_logits=None, patched_logits=sample
        )
        self.assertFalse(ok_none)
        self.assertTrue(math.isinf(diff_none))
        self.assertIsNotNone(err_none)

        # Pass when check_logit_parity=False even if ref_logits is None
        ok_skip, diff_skip, err_skip = kvfix.evaluate_live_parity(
            check_logit_parity=False, ref_logits=None, patched_logits=sample
        )
        self.assertTrue(ok_skip)
        self.assertEqual(diff_skip, 0.0)
        self.assertIsNone(err_skip)

        # Exact match passes; token/logprob mismatch fails
        ok_match, diff_match, err_match = kvfix.evaluate_live_parity(
            check_logit_parity=True, ref_logits=sample, patched_logits=sample
        )
        self.assertTrue(ok_match)
        self.assertEqual(diff_match, 0.0)
        self.assertIsNone(err_match)

        bad_tok = [{"tokens": ["392"], "token_logprobs": [-0.01]}]
        ok_bad, _, _ = kvfix.evaluate_live_parity(
            check_logit_parity=True, ref_logits=sample, patched_logits=bad_tok
        )
        self.assertFalse(ok_bad)

    def test_zero_pad_blnhc_grouping_and_non_inkling_isolation(self) -> None:
        env = build_mock_vllm_env()
        kvfix.apply_vllm_inkling_kv_patch(**env)
        tail_cls = env["single_type_mod"].InklingSconvTailManager

        # 1. Inkling2 + DSpark FP8 under BLNHC -> 14 groups, 0 padding, exact partition
        cfg_blnhc = make_mock_vllm_config(
            architecture="Inkling2LoopForConditionalGeneration",
            is_block_outermost=True,
            num_spec=7,
        )
        layers_fp8 = build_inkling2_mock_layer_configs(
            target_dtype_bytes=1, dspark=True, conv_mgr_cls=tail_cls
        )
        groups_fp8 = env["kv_planning_mod"].get_kv_cache_groups(cfg_blnhc, layers_fp8)
        self.assertEqual(len(groups_fp8), 14)
        self.assertEqual(
            {n for g in groups_fp8 for n in g.layer_names}, set(layers_fp8.keys())
        )
        # Every group packs exactly 1 MiB (0% padding!)
        self.assertEqual({g.page_size_bytes for g in groups_fp8}, {1024 * kvfix.KIB})
        by_first = {g.layer_names[0]: g for g in groups_fp8}
        self.assertEqual(by_first["draft.full.0"].block_size, 256)
        self.assertEqual(by_first["draft.swa.0"].block_size, 128)
        # SWA window bounds preserved verbatim
        self.assertEqual(by_first["target.swa.0"].manager_config.params.sliding_window, 1024)
        self.assertEqual(by_first["draft.swa.0"].manager_config.params.sliding_window, 1024)

        # 2. Inkling2 + DSpark BF16 under BLNHC -> 14 groups, 0 padding, 2 MiB pool block
        layers_bf16 = build_inkling2_mock_layer_configs(
            target_dtype_bytes=2, dspark=True, conv_mgr_cls=tail_cls
        )
        groups_bf16 = env["kv_planning_mod"].get_kv_cache_groups(cfg_blnhc, layers_bf16)
        self.assertEqual(len(groups_bf16), 14)
        self.assertEqual({g.page_size_bytes for g in groups_bf16}, {2048 * kvfix.KIB})
        by_first_bf16 = {g.layer_names[0]: g for g in groups_bf16}
        self.assertEqual(by_first_bf16["draft.full.0"].block_size, 512)
        self.assertEqual(by_first_bf16["draft.swa.0"].block_size, 256)

        # 3. Inkling2 + DSpark under LBNHC falls back safely to orig_get_kv_cache_groups
        cfg_lbnhc = make_mock_vllm_config(
            architecture="Inkling2LoopForConditionalGeneration",
            is_block_outermost=False,
            num_spec=7,
        )
        calls_before = len(env["kv_planning_mod"]._calls)
        env["kv_planning_mod"].get_kv_cache_groups(cfg_lbnhc, layers_bf16)
        self.assertEqual(len(env["kv_planning_mod"]._calls), calls_before + 1)

        # 4. Non-Inkling models (Qwen3.6, Qwen3.8, Llama) strictly untouched pass-through!
        for arch in (
            "Qwen3_5MoeForConditionalGeneration",
            "Qwen3_5ForConditionalGeneration",
            "LlamaForCausalLM",
        ):
            with self.subTest(arch=arch):
                cfg_other = make_mock_vllm_config(
                    architecture=arch, is_block_outermost=True, num_spec=3
                )
                other_layers = {
                    f"layer.{i}": MockFullAttentionManager.layer_config(
                        MockAttentionSpec(block_size=64, num_kv_heads=4, head_size=128)
                    )
                    for i in range(8)
                }
                other_layers["mtp.0"] = MockFullAttentionManager.layer_config(
                    MockAttentionSpec(block_size=64, num_kv_heads=4, head_size=128),
                    is_draft=True,
                )
                before = len(env["kv_planning_mod"]._calls)
                out_groups = env["kv_planning_mod"].get_kv_cache_groups(cfg_other, other_layers)
                self.assertEqual(len(env["kv_planning_mod"]._calls), before + 1)
                self.assertEqual(env["kv_planning_mod"]._calls[-1], arch)
                self.assertEqual({g.block_size for g in out_groups}, {64})

    def test_conv_mix_sm90_null_slot_guard_and_zero_host_sync(self) -> None:
        class FakeTensor:
            def __init__(self, shape: tuple[int, ...]) -> None:
                self.shape = shape

        class FakeMask:
            def __init__(self, bits: list[bool], forbid_sync: bool = False) -> None:
                self._bits = bits
                self._forbid = forbid_sync

            def __and__(self, other: "FakeMask") -> "FakeMask":
                return FakeMask(
                    [a and b for a, b in zip(self._bits, other._bits)],
                    forbid_sync=self._forbid or other._forbid,
                )

            def any(self) -> "FakeScalar":
                if self._forbid:
                    raise AssertionError("Host sync (.any/.item) forbidden on sm_120 / capture / decode!")
                return FakeScalar(any(self._bits))

        class FakeScalar:
            def __init__(self, val: bool) -> None:
                self._val = val

            def item(self) -> bool:
                return self._val

        class FakeSlots:
            def __init__(self, vals: list[int], forbid_sync: bool = False) -> None:
                self._vals = vals
                self._forbid = forbid_sync

            def __ge__(self, other: int) -> FakeMask:
                if self._forbid:
                    raise AssertionError("slot_mapping must not be inspected on sm_120 / capture / decode!")
                return FakeMask([v >= other for v in self._vals], forbid_sync=self._forbid)

            def __lt__(self, other: int) -> FakeMask:
                if self._forbid:
                    raise AssertionError("slot_mapping must not be inspected on sm_120 / capture / decode!")
                return FakeMask([v < other for v in self._vals], forbid_sync=self._forbid)

        fake_cache = FakeTensor((100, 8, 8, 1024))  # block_size = 8

        def call_mix(cm: Any, slots: FakeSlots, num_tokens: int) -> Any:
            conv_out = FakeTensor((num_tokens, 2304))
            return cm.conv_mix(
                None, None, fake_cache, None, None, None, slots,
                None, 0, 288, conv_out, None, None, None, None, None, None, 1e-6,
            )

        # Case A: SM90 eager mode (not capturing)
        capturing_flag = [False]
        env = build_mock_vllm_env(include_conv_mix=True)
        kvfix.apply_vllm_inkling_kv_patch(**env, is_capturing_fn=lambda: capturing_flag[0])
        cm = env["conv_mix_mod"]

        # A1: eager decode (< 4 tokens) -> zero host sync, native CUDA fast path
        res_dec1 = call_mix(cm, FakeSlots([0, 1], forbid_sync=True), num_tokens=2)
        self.assertEqual(res_dec1, "native_cuda")

        # A2: SM90 CUDA graph capture (even with num_tokens=16!) -> zero host sync!
        capturing_flag[0] = True
        cm._log.clear()
        res_cap = call_mix(cm, FakeSlots([0] * 16, forbid_sync=True), num_tokens=16)
        self.assertEqual(res_cap, "native_cuda")
        self.assertEqual(cm._log, ["native_cuda"])

        # A3: SM90 eager chunk (>= 4 tokens), all slots backed (>= 8 or -1) -> native CUDA
        capturing_flag[0] = False
        cm._log.clear()
        res_backed = call_mix(cm, FakeSlots([-1, 16, 17, 18]), num_tokens=4)
        self.assertEqual(res_backed, "native_cuda")
        self.assertEqual(cm._log, ["native_cuda"])

        # A4: SM90 eager chunk (>= 4 tokens) with unbacked block-0 slots -> Triton fallback
        cm._log.clear()
        res_pf = call_mix(cm, FakeSlots([0, 1, 2, 24]), num_tokens=4)
        self.assertEqual(res_pf, "triton_fallback")
        self.assertEqual(cm._log, ["triton_short_conv", "attn_res"])

        # Case B: sm_120 (non-90/100) -> ZERO slot inspection / ZERO host sync EVER!
        kvfix.revert_vllm_inkling_kv_patch()
        env_120 = build_mock_vllm_env(include_conv_mix=True)
        env_120["conv_mix_mod"].current_platform = types.SimpleNamespace(
            is_device_capability_family=lambda f: f == 120
        )
        kvfix.apply_vllm_inkling_kv_patch(**env_120)
        cm120 = env_120["conv_mix_mod"]
        res_120 = call_mix(cm120, FakeSlots([0, 1, 2, 3, 4], forbid_sync=True), num_tokens=5)
        self.assertEqual(res_120, "native_cuda")
        self.assertEqual(cm120._log, ["native_cuda"])


# ---------------------------------------------------------------------------
# 4. Fail-loud version & signature guards + source transform
# ---------------------------------------------------------------------------


class TestVersionAndCompatibilityGuards(unittest.TestCase):
    def tearDown(self) -> None:
        kvfix.revert_vllm_inkling_kv_patch()

    def test_old_vllm_version_fails_loud_unless_allow_unverified(self) -> None:
        env = build_mock_vllm_env(version="0.34.9")
        with self.assertRaises(kvfix.InklingKVFixCompatibilityError):
            kvfix.apply_vllm_inkling_kv_patch(**env)

        st = kvfix.apply_vllm_inkling_kv_patch(**env, allow_unverified=True)
        self.assertTrue(st.applied)

    def test_missing_sliding_window_hook_fails_loud(self) -> None:
        env = build_mock_vllm_env()

        class BrokenSWM:
            Params = object

        env["single_type_mod"].SlidingWindowManager = BrokenSWM
        with self.assertRaises(kvfix.InklingKVFixCompatibilityError):
            kvfix.apply_vllm_inkling_kv_patch(**env)

    def test_drifted_planning_signature_fails_loud(self) -> None:
        env = build_mock_vllm_env()
        env["kv_planning_mod"].get_kv_cache_groups = lambda only_one_arg: []
        with self.assertRaises(kvfix.InklingKVFixCompatibilityError):
            kvfix.apply_vllm_inkling_kv_patch(**env)

    def test_upstream_already_fixed_is_clean_noop(self) -> None:
        env = build_mock_vllm_env(version="0.36.0", upstream_fixed=True)
        st = kvfix.apply_vllm_inkling_kv_patch(**env)
        self.assertFalse(st.applied)
        self.assertTrue(st.upstream_fixed)
        self.assertEqual(st.reason, "upstream_already_fixed")

    def test_upstream_migrated_to_mamba_manager_is_detected_as_fixed(self) -> None:
        env = build_mock_vllm_env(version="0.36.0", upstream_fixed=False)

        class MambaMigratedConvState:
            def get_kv_cache_config(self, vllm_config: Any) -> Any:
                # Upstream migrated InklingConvState to MambaManager
                return MambaManager.layer_config(None)  # type: ignore[name-defined]

        env["sconv_modules"] = [
            types.SimpleNamespace(
                __name__="vllm.models.inkling.nvidia.sconv_swa_attn",
                InklingConvState=MambaMigratedConvState,
            )
        ]
        st = kvfix.apply_vllm_inkling_kv_patch(**env)
        self.assertFalse(st.applied)
        self.assertTrue(st.upstream_fixed)
        self.assertEqual(st.reason, "upstream_already_fixed")

    def test_register_plugin_honors_disable_env(self) -> None:
        prev = os.environ.get("VLLM_INKLING_KV_FIX_DISABLE")
        os.environ["VLLM_INKLING_KV_FIX_DISABLE"] = "1"
        try:
            st = kvfix.register_inkling_kv_fix()
            self.assertFalse(st.applied)
            self.assertEqual(st.reason, "disabled_by_env")
        finally:
            if prev is None:
                os.environ.pop("VLLM_INKLING_KV_FIX_DISABLE", None)
            else:
                os.environ["VLLM_INKLING_KV_FIX_DISABLE"] = prev

    def test_sconv_source_transform_nvidia_amd_idempotent_and_fail_loud(self) -> None:
        src_v2 = "def _conv():\n    tl.store(dst, cur, mask=tc_mask & valid[:, None])\n"
        out_v2, ch_v2 = kvfix.transform_sconv_source_add_null_guard(src_v2)
        self.assertTrue(ch_v2)
        self.assertIn("store_valid = valid & (safe_slot >= N)", out_v2)
        self.assertIn("tl.store(dst, cur, mask=tc_mask & store_valid[:, None])", out_v2)
        # Idempotent on second call
        out_v2_again, ch_v2_again = kvfix.transform_sconv_source_add_null_guard(out_v2)
        self.assertFalse(ch_v2_again)
        self.assertEqual(out_v2_again, out_v2)

        src_amd = "def _fused_sconv_kernel():\n    tl.store(dst, xv, mask=tc_mask & valid[:, None])\n"
        out_amd, ch_amd = kvfix.transform_sconv_source_add_null_guard(src_amd)
        self.assertTrue(ch_amd)
        self.assertIn("tl.store(dst, xv, mask=tc_mask & store_valid[:, None])", out_amd)

        with self.assertRaises(kvfix.InklingKVFixCompatibilityError):
            kvfix.transform_sconv_source_add_null_guard("def _conv():\n    pass\n")

    def test_sconv_ops_missing_target_kernel_fails_loud(self) -> None:
        env = build_mock_vllm_env(include_sconv_ops=False)
        env["sconv_ops_modules"] = [
            types.SimpleNamespace(__name__="vllm.models.inkling.amd.ops.sconv")
        ]
        with self.assertRaises(kvfix.InklingKVFixCompatibilityError):
            kvfix.apply_vllm_inkling_kv_patch(**env)


# ---------------------------------------------------------------------------
# 5. Unified diff integrity (`--emit-git-patch`) & CLI smoke tests
# ---------------------------------------------------------------------------


class TestUnifiedDiffAndCLI(unittest.TestCase):
    def test_emit_git_patch_valid_hunks_and_all_8_target_files(self) -> None:
        patch = kvfix.emit_git_patch()
        self.assertNotIn("\r", patch, "Emitted git patch must use pure LF line endings")

        expected_files = {
            "csrc/inkling2/conv_mix.cu",
            "vllm/models/inkling/amd/ops/sconv.py",
            "vllm/models/inkling/amd/sconv_swa_attn.py",
            "vllm/models/inkling/nvidia/ops/sconv.py",
            "vllm/models/inkling/nvidia/sconv_swa_attn.py",
            "vllm/models/inkling2/nvidia/ops/sconv.py",
            "vllm/v1/core/kv_cache_planning.py",
            "vllm/v1/core/single_type_kv_cache_manager.py",
        }
        found_files: set[str] = set()
        hunk_re = re.compile(r"^@@ -(\d+),(\d+) \+(\d+),(\d+) @@")

        lines = patch.splitlines()
        i = 0
        total_hunks = 0
        while i < len(lines):
            line = lines[i]
            if line.startswith("diff --git a/"):
                m = re.match(r"^diff --git a/(\S+) b/(\S+)$", line)
                self.assertIsNotNone(m, f"Malformed diff header: {line}")
                assert m is not None
                self.assertEqual(m.group(1), m.group(2))
                found_files.add(m.group(1))
                i += 1
                continue
            hm = hunk_re.match(line)
            if hm:
                total_hunks += 1
                exp_old = int(hm.group(2))
                exp_new = int(hm.group(4))
                got_old = 0
                got_new = 0
                i += 1
                while i < len(lines) and not lines[i].startswith(("diff --git ", "@@ ")):
                    hl = lines[i]
                    if hl.startswith("+"):
                        got_new += 1
                    elif hl.startswith("-"):
                        got_old += 1
                    elif hl.startswith(" "):
                        got_old += 1
                        got_new += 1
                    elif hl.startswith("\\ No newline"):
                        pass
                    else:
                        self.fail(f"Unexpected hunk line: {hl!r}")
                    i += 1
                self.assertEqual(got_old, exp_old, f"Old hunk line count mismatch at {line}")
                self.assertEqual(got_new, exp_new, f"New hunk line count mismatch at {line}")
                continue
            i += 1

        self.assertEqual(found_files, expected_files)
        self.assertGreaterEqual(total_hunks, 10)
        # Verify upstream kv_cache_planning.py diff preserves runtime Inkling2 isolation
        # and exact page-size & empty-group guards!
        self.assertIn("Inkling2LoopForConditionalGeneration", patch)
        self.assertIn("if target_groups:", patch)
        self.assertIn("scaled_spec.page_size_bytes * n_layers != pool_bpb", patch)

        # Verify pyproject.toml declares the vllm.general_plugins entry point cleanly
        cfg = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        plugins = cfg.get("project", {}).get("entry-points", {}).get("vllm.general_plugins", {})
        self.assertEqual(
            plugins.get("inkling_kv_fix"),
            "sliderule.bench.vllm_inkling_kv_fix:register_inkling_kv_fix",
        )

    def test_cli_simulate_emit_patch_and_verify_dry_run(self) -> None:
        script = str(REPO_ROOT / "sliderule" / "bench" / "vllm_inkling_kv_fix.py")

        p_sim = subprocess.run(
            [sys.executable, script, "--simulate", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        rows = json.loads(p_sim.stdout)
        self.assertEqual(len(rows), 11)
        self.assertEqual(rows[0]["estimated_max_model_len"], 13408)
        bf16_dspark = [
            r for r in rows
            if r["mode"] == "fixed_blnhc" and r["kv_cache_dtype"] == "bf16" and r["dspark"]
        ]
        self.assertEqual(len(bf16_dspark), 1)
        self.assertEqual(bf16_dspark[0]["estimated_max_model_len"], 204352)

        p_patch = subprocess.run(
            [sys.executable, script, "--emit-git-patch"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(p_patch.stdout.replace("\r\n", "\n"), kvfix.emit_git_patch())

        p_dry = subprocess.run(
            [
                sys.executable,
                script,
                "--verify-live",
                "--dry-run",
                "--with-dspark",
                "--lora-module",
                "domain_lora_a=./adapters/domain_lora_a",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        plan = json.loads(p_dry.stdout)
        self.assertTrue(plan["dry_run"])
        self.assertEqual(plan["patched_env"]["VLLM_PLUGINS"], "inkling_kv_fix")
        self.assertEqual(plan["patched_env"]["VLLM_KV_CACHE_LAYOUT"], "BLNHC")
        self.assertIn("--enable-lora", plan["patched_cmd"])
        self.assertIn("--speculative-config", plan["patched_cmd"])
        self.assertGreaterEqual(plan["expected_patched_min_kv_tokens"], 64000)


if __name__ == "__main__":
    unittest.main()
