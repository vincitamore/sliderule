"""Offline unit tests for `sliderule.quant.looped_sensitivity`."""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from pathlib import Path
import sys
import unittest

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sliderule.quant.looped_sensitivity import (
    DEFAULT_LOOPED_MOE_GEOMETRY,
    build_looped_tensor_space,
    compute_batched_topk_forward_kl,
    expand_anchors_to_ladder,
    extract_scalar_sensitivities,
    generate_mock_looped_sensitivity,
    main as quant_main,
    sim_quant_dequant_iq4_nl,
    sim_quant_dequant_q2_0,
    sim_quant_dequant_q4_0,
    sim_quant_dequant_q8_0,
    sim_quant_dequant_tensor,
    solve_mckp_allocation,
    validate_allocation_invariants,
)


class TestLoopedSensitivity(unittest.TestCase):
    def test_block_quantizers_and_ncols_divisibility_guard(self) -> None:
        torch.manual_seed(13)
        w = torch.randn(128, 128) * 0.1
        e8 = float((sim_quant_dequant_q8_0(w) - w).pow(2).mean())
        e4 = float((sim_quant_dequant_q4_0(w) - w).pow(2).mean())
        eiq4 = float((sim_quant_dequant_iq4_nl(w) - w).pow(2).mean())
        e2 = float((sim_quant_dequant_q2_0(w) - w).pow(2).mean())
        self.assertLess(e8, e4)
        self.assertLess(eiq4, e2)
        self.assertLess(e4, e2)

        # Q4_K (QK=256) does not divide Inkling ncols=1152 -> must raise ValueError
        with self.assertRaises(ValueError):
            sim_quant_dequant_tensor(w, "Q4_K", tensor_name="blk.6.ffn_down_exps.weight")
        # Q2_0 (QK=64) and IQ4_NL (QK=32) divide 1152 cleanly
        _ = sim_quant_dequant_tensor(w, "Q2_0", tensor_name="blk.6.ffn_down_exps.weight")
        _ = sim_quant_dequant_tensor(w, "IQ4_NL", tensor_name="blk.6.ffn_down_exps.weight")

    def test_gibbs_nonnegative_topk_forward_kl(self) -> None:
        torch.manual_seed(21)
        logits = torch.randn(2, 10, 64)
        logp = torch.log_softmax(logits, dim=-1)
        topk_logp, topk_idx = torch.topk(logp, k=8, dim=-1)
        mask = torch.ones((2, 10), dtype=torch.float32)

        kl_same, tok_cnt = compute_batched_topk_forward_kl(logits, topk_logp, topk_idx, mask)
        self.assertEqual(tok_cnt, 20.0)
        self.assertLess(kl_same, 1e-6)
        self.assertGreaterEqual(kl_same, 0.0)

        kl_pert, _ = compute_batched_topk_forward_kl(logits + 0.5 * torch.randn_like(logits), topk_logp, topk_idx, mask)
        self.assertGreater(kl_pert, 0.05)

    def test_mock_3pass_sensitivity_and_mckp_pareto_monotonicity(self) -> None:
        sens_map, meta = generate_mock_looped_sensitivity(seed=42)
        self.assertEqual(len(sens_map), 194)
        self.assertEqual(meta["n_tensors"], 194)

        scalars = extract_scalar_sensitivities(sens_map)
        self.assertEqual(len(scalars), 194)

        # Expanded ladder is monotonically non-increasing in delta-KL
        expanded = expand_anchors_to_ladder("ffn_gate_up_exps.weight", {"Q2_0": 0.08, "Q4_0": 0.015})
        vals = list(expanded.values())
        self.assertTrue(all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1)))

        items = build_looped_tensor_space(measured_kl=sens_map)
        lm_params = DEFAULT_LOOPED_MOE_GEOMETRY.lm_total_params
        plan_26 = solve_mckp_allocation(items, int((2.6 / 8.0) * lm_params))
        plan_32 = solve_mckp_allocation(items, int((3.2 / 8.0) * lm_params))
        plan_38 = solve_mckp_allocation(items, int((3.8 / 8.0) * lm_params))

        # Monotonic size & monotonic proxy KL reduction as bpw rises
        self.assertLess(plan_26["estimated_bytes"], plan_32["estimated_bytes"])
        self.assertLess(plan_32["estimated_bytes"], plan_38["estimated_bytes"])
        self.assertGreater(plan_26["proxy_total_kl_cost"], plan_32["proxy_total_kl_cost"])
        self.assertGreater(plan_32["proxy_total_kl_cost"], plan_38["proxy_total_kl_cost"])

        for plan in (plan_26, plan_32, plan_38):
            violations = validate_allocation_invariants(plan["allocation"], plan["llama_quantize_flags"])
            self.assertEqual(violations, [])

        # Validator catches missing BF16 sink protection and illegal IQ1_S
        bad_alloc = dict(plan_32["allocation"])
        bad_alloc["blk.6.ffn_gate_up_exps.weight"] = "IQ1_S"
        v_bad = validate_allocation_invariants(bad_alloc, flags=[])
        self.assertGreaterEqual(len(v_bad), 3)

        # CLI dry smoke
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = quant_main(["--target-bpw", "3.8", "--mock-sensitivity", "--print-table"])
        self.assertEqual(rc, 0)
        self.assertIn("Looped-MoE MCKP Plan", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
