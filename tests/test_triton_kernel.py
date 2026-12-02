"""Offline unit tests for `sliderule.kernels.triton_symbolic_residual`."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sliderule.kernels.triton_symbolic_residual import (
    FusedSymbolicResidualLayer,
    attach_fused_symbolic_residual_hook,
    check_numerical_parity,
    render_benchmark_markdown,
    run_benchmark_suite,
)
from sliderule.symbolic.simplex_gate import SymbolicResidualLayer


class TestFusedSymbolicResidual(unittest.TestCase):
    def test_step0_exact_identity_fp32_and_bf16(self) -> None:
        torch.manual_seed(7)
        for dtype in (torch.float32, torch.bfloat16):
            layer = FusedSymbolicResidualLayer(
                d_model=64,
                num_heads=4,
                head_buckets=64,
                head_dim=16,
                num_passes=3,
                backend="eager",
            ).to(dtype=dtype)
            h = torch.randn(2, 12, 64, dtype=dtype)
            ids = torch.randint(1, 500, (2, 12), dtype=torch.long)
            for p_idx in range(3):
                out = layer(h, ids, pass_idx=p_idx)
                self.assertEqual(float((out - h).detach().abs().max()), 0.0)

    def test_parity_with_reference_and_pos_offset(self) -> None:
        torch.manual_seed(11)
        ref = SymbolicResidualLayer(
            d_model=64,
            num_heads=4,
            head_buckets=64,
            head_dim=16,
            num_passes=3,
            context_gated=True,
        )
        with torch.no_grad():
            ref.gate.copy_(torch.tensor([[0.2], [0.35], [-0.15]]))
            nn.init.normal_(ref.table.weight, std=0.05)

        fused = FusedSymbolicResidualLayer.from_reference(ref, backend="eager")
        h = torch.randn(2, 10, 64)
        ids = torch.randint(1, 1000, (2, 10), dtype=torch.long)

        for p_idx in range(3):
            y_ref = ref(h, ids, pass_idx=p_idx)
            y_fused = fused(h, ids, pass_idx=p_idx)
            self.assertLess(float((y_ref - y_fused).detach().abs().max()), 1e-6)

        # KV-cache single-token decode suffix automatically infers pos_offset = T_ids - T_h
        y_full = fused(h, ids, pass_idx=1)
        y_last = fused(h[:, -1:, :], ids, pass_idx=1)
        self.assertLess(float((y_full[:, -1:, :] - y_last).detach().abs().max()), 1e-6)

    def test_hot_swappable_typed_adapter_bank_and_3pass_checkpoint_grad(self) -> None:
        torch.manual_seed(23)
        layer = FusedSymbolicResidualLayer(
            d_model=48,
            num_heads=4,
            head_buckets=64,
            head_dim=16,
            num_passes=3,
            typed_feature_dim=12,
            backend="eager",
        )
        with torch.no_grad():
            layer.gate.copy_(torch.tensor([[0.25], [0.25], [0.25]]))
            nn.init.normal_(layer.table.weight, std=0.04)

        w_a = torch.randn(48, 12) * 0.1
        w_b = torch.randn(48, 12) * 0.1
        layer.register_tool_proj("cli_ops", w_a)
        layer.register_tool_proj("graph_audit", w_b)

        h = torch.randn(1, 8, 48)
        ids = torch.randint(1, 300, (1, 8), dtype=torch.long)
        tf = torch.randn(1, 8, 12)

        layer.swap_tool_proj("cli_ops")
        out_a = layer(h, ids, typed_features=tf, pass_idx=0)
        layer.swap_tool_proj("graph_audit")
        out_b = layer(h, ids, typed_features=tf, pass_idx=0)
        self.assertGreater(float((out_a - out_b).detach().abs().max()), 1e-4)

        # 3-pass looped hook + non-reentrant checkpoint gradient parity
        core = nn.Linear(48, 48, bias=False)
        h_in1 = torch.randn(2, 6, 48, requires_grad=True)
        h_in2 = h_in1.detach().clone().requires_grad_(True)
        ids2 = torch.randint(1, 300, (2, 6), dtype=torch.long)

        handle = attach_fused_symbolic_residual_hook(core, layer)
        try:
            handle.set_input_ids(ids2)
            x1 = h_in1
            for _ in range(3):
                x1 = core(x1)
            x1.pow(2).mean().backward()
            g_no_ckpt = layer.gate.grad.detach().clone()

            layer.zero_grad(set_to_none=True)
            core.zero_grad(set_to_none=True)
            handle.set_input_ids(ids2)
            x2 = h_in2
            for _ in range(3):
                x2 = checkpoint(core, x2, use_reentrant=False)
            x2.pow(2).mean().backward()
            g_ckpt = layer.gate.grad.detach().clone()
            self.assertLess(float((g_no_ckpt - g_ckpt).abs().max()), 1e-6)
        finally:
            handle.remove()

    def test_parity_helper_and_bench_smoke(self) -> None:
        t_truth = torch.randn(2, 8, 64, dtype=torch.float32)
        t_cand = t_truth + 1e-7
        ok, max_diff, _, _ = check_numerical_parity(t_cand, t_truth, t_truth, "fp32")
        self.assertTrue(ok)
        self.assertLess(max_diff, 1e-5)

        suite = run_benchmark_suite(
            d_model=64,
            num_passes=3,
            seq_len=16,
            configs=("B_Small_16K",),
            dtypes=("fp32",),
            warmup=1,
            iters=2,
            device_str="cpu",
        )
        self.assertIn("rows", suite)
        self.assertGreaterEqual(len(suite["rows"]), 1)
        md = render_benchmark_markdown(suite)
        self.assertIn("B_Small_16K", md)


if __name__ == "__main__":
    unittest.main()
