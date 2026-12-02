"""Offline unit tests for `sliderule.optim.actgra`."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sliderule.optim.actgra import (
    ActGRAOptimizer,
    QuantizedRemainderBF16,
    bf16_half_ulp,
    bf16_ulp,
    compute_subspace_retention,
)


class _TinyMoEModel(nn.Module):
    def __init__(self, d_model: int = 32, d_ff: int = 32, n_experts: int = 4) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(64, d_model)
        self.attn_q = nn.Linear(d_model, d_model, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(d_model, n_experts, bias=False)
        self.mlp.experts = nn.ModuleList([nn.Linear(d_model, d_ff, bias=False) for _ in range(n_experts)])
        self.out_proj = nn.Linear(d_ff, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, 64, bias=False)

    def forward(self, input_ids: torch.Tensor, active_experts: tuple[int, ...] = (0, 1)) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        h = torch.relu(self.attn_q(x))
        _ = self.mlp.gate(h)
        acc = torch.zeros_like(h)
        for e_idx in active_experts:
            acc = acc + self.mlp.experts[e_idx](h)
        return self.lm_head(self.out_proj(acc))


class TestActGRA(unittest.TestCase):
    def test_bf16_half_ulp_and_packed_4bit_unbiased_1e6_accumulation(self) -> None:
        w1 = torch.ones((4096,), dtype=torch.bfloat16)
        self.assertAlmostEqual(float(bf16_half_ulp(w1.float())[0]), 1.0 / 256.0, places=9)
        self.assertAlmostEqual(float(bf16_ulp(w1.float())[0]), 1.0 / 128.0, places=9)

        # Plain BF16 stalls at 0.0 on 1e-4 updates to 1.0; QuantizedRemainderBF16 (4-bit) accumulates accurately
        w_plain = torch.ones((4096,), dtype=torch.bfloat16)
        w_rem4 = torch.ones((4096,), dtype=torch.bfloat16)
        rem4 = QuantizedRemainderBF16(w_rem4, bits=4)
        self.assertAlmostEqual(rem4.bytes_per_param, 0.5, places=6)
        self.assertAlmostEqual(rem4.total_bytes_per_param, 2.5, places=6)

        gen = torch.Generator().manual_seed(42)
        step_delta = torch.full((4096,), 1e-4, dtype=torch.float32)
        for _ in range(40):
            w_plain.copy_((w_plain.float() + step_delta).to(torch.bfloat16))
            rem4.add_delta_(w_rem4, step_delta, generator=gen)

        self.assertEqual(float((w_plain.float() - 1.0).mean()), 0.0)
        mean_eff = float((rem4.reconstruct(w_rem4) - 1.0).mean())
        self.assertAlmostEqual(mean_eff, 0.004, delta=0.0006)
        self.assertGreater(float((w_rem4.float() - 1.0).abs().mean()), 0.0)

        # 8-bit remainder mode
        w_rem8 = torch.ones((1024,), dtype=torch.bfloat16)
        rem8 = QuantizedRemainderBF16(w_rem8, bits=8)
        self.assertAlmostEqual(rem8.bytes_per_param, 1.0, places=6)
        rem8.add_delta_(w_rem8, torch.full((1024,), -2e-4, dtype=torch.float32), generator=gen)
        self.assertAlmostEqual(float((rem8.reconstruct(w_rem8) - 1.0).mean()), -2e-4, delta=5e-5)

    def test_actgra_moe_policy_cold_expert_skip_and_memory_summary(self) -> None:
        torch.manual_seed(99)
        model = _TinyMoEModel(d_model=32, d_ff=32, n_experts=4).to(dtype=torch.bfloat16)
        opt = ActGRAOptimizer(
            model,
            lr=1e-3,
            dense_rank=8,
            expert_rank=4,
            refit_every=2,
            remainder_bits=4,
            auto_calibrate=True,
        )
        try:
            summary = opt.memory_summary()
            self.assertEqual(summary["remainder_bytes_per_param"], 0.5)
            self.assertEqual(summary["weight_plus_remainder_bytes_per_param"], 2.5)
            self.assertGreater(summary["memory_reduction_pct"], 70.0)
            self.assertGreaterEqual(summary["expert_layers"], 4)
            # Router (`mlp.gate`) must NOT be projected
            projected_names = set(opt.layers.keys())
            self.assertNotIn("mlp.gate.weight", projected_names)
            self.assertNotIn("embed_tokens.weight", projected_names)
            self.assertNotIn("lm_head.weight", projected_names)

            cold_before = model.mlp.experts[3].weight.detach().clone()
            hot_before = model.mlp.experts[0].weight.detach().clone()

            ids = torch.randint(0, 64, (2, 12))
            targets = torch.randint(0, 64, (2, 12))
            for _ in range(4):
                opt.zero_grad()
                logits = model(ids, active_experts=(0, 1))
                loss = nn.functional.cross_entropy(logits.reshape(-1, 64), targets.reshape(-1))
                loss.backward()
                opt.step()

            # Cold expert (never routed) must remain bit-identical
            self.assertTrue(torch.equal(cold_before, model.mlp.experts[3].weight))
            # Hot expert received updates (via remainder or BF16 flips)
            hot_proj = opt.layers["mlp.experts.0.weight"]
            hot_eff = hot_proj.remainder.reconstruct(model.mlp.experts[0].weight)
            self.assertGreater(float((hot_eff - hot_before.float()).norm()), 0.0)
        finally:
            opt.close()

    def test_subspace_retention_lift_over_random_basis(self) -> None:
        torch.manual_seed(7)
        # Low-rank activation signal (rank 4 in R^64)
        u = torch.randn(128, 4)
        v = torch.randn(4, 64)
        x = u @ v
        _, _, vh = torch.linalg.svd(x, full_matrices=False)
        fitted_basis = vh[:4]
        q_rand, _ = torch.linalg.qr(torch.randn(64, 4), mode="reduced")
        rand_basis = q_rand.T

        ret_fit = compute_subspace_retention(x, fitted_basis)
        ret_rand = compute_subspace_retention(x, rand_basis)
        self.assertGreater(ret_fit, 0.99)
        self.assertLess(ret_rand, 0.30)


if __name__ == "__main__":
    unittest.main()
