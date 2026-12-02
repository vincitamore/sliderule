"""Offline unit tests for `sliderule.symbolic.simplex_gate`."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sliderule.symbolic.simplex_gate import (
    InDocSuffixCopier,
    NeuralTopKDist,
    SimplexLogitMixer,
    SymbolicResidualLayer,
    SymbolicResidualLayerNumpy,
    SymbolicSuffixIndex,
    compute_ngram_hashes_python,
    compute_ngram_hashes_torch,
    estimate_symbolic_residual_budget,
    solve_simplex_mix_lambdas,
    tokenize_symbolic,
)


class TestSimplexGate(unittest.TestCase):
    def test_suffix_index_copier_and_cpu_drafter(self) -> None:
        idx = SymbolicSuffixIndex()
        idx.add_document("host=svc-web-01 mgmt=192.0.2.10 site=us-west ref=[[docs/architecture/overview]]")
        idx.add_document("host=staging-rtr-01 mgmt=203.0.113.10 site=lab ref=[[runbooks/firewall-change]]")

        prefix = tokenize_symbolic("host=svc-web-01 mgmt=")
        pred = idx.predict(prefix)
        top_tok, top_prob = pred.top_token()
        self.assertEqual(top_tok, "192")
        self.assertGreater(top_prob, 0.8)

        draft = idx.draft_continuation(prefix, max_draft=6, min_match_len=2, min_prob=0.5)
        draft_str = "".join(d.token for d in draft)
        self.assertTrue(draft_str.startswith("192.0.2"))

        copier = InDocSuffixCopier()
        st_copier = copier.new_state()
        for tok in tokenize_symbolic("token-alpha-9981 -> verified; token-alpha-"):
            copier.step_observe(st_copier, tok)
        pred_c = copier.step_predict(st_copier)
        c_tok, _ = pred_c.top_token()
        self.assertEqual(c_tok, "9981")
        self.assertGreaterEqual(pred_c.raw_max_match_len, 3)

    def test_convex_simplex_kkt_optimality_and_mixer(self) -> None:
        rng = np.random.default_rng(123)
        n = 400
        # Base expert weak; expert 0 sharp on target
        p_base = rng.uniform(0.05, 0.35, size=n).tolist()
        p_e0 = rng.uniform(0.55, 0.95, size=n).tolist()
        p_e1 = rng.uniform(0.05, 0.25, size=n).tolist()
        p_exps_rows = [[p_e0[i], p_e1[i]] for i in range(n)]

        lambdas, nll, kkt_res = solve_simplex_mix_lambdas(p_base, p_exps_rows)
        self.assertLessEqual(sum(lambdas), 1.0 + 1e-9)
        self.assertTrue(all(x >= -1e-12 for x in lambdas))
        self.assertLess(kkt_res, 1e-10)
        self.assertGreater(lambdas[0], 0.85)
        self.assertLess(nll, float(-np.mean(np.log(p_base))))

        # End-to-end SimplexLogitMixer zero-cal analytic mixing lifts exact structured token
        idx = SymbolicSuffixIndex()
        idx.add_document("host=staging-rtr-01 mgmt=203.0.113.10 port=13241")
        mixer = SimplexLogitMixer()
        prefix = tokenize_symbolic("host=staging-rtr-01 mgmt=203.0.113.")
        sym = idx.predict(prefix)
        neural = NeuralTopKDist(
            probs={"10": 0.15, "20": 0.50, "30": 0.25},
            tail_mass=0.10,
            entropy_nats=1.2,
            vocab_size=50_000,
        )
        mixed = mixer.mix(neural, sym, vocab_size=50_000)
        self.assertEqual(mixed.top_token, "10")
        self.assertGreater(mixed.probs["10"], neural.probs["10"])

    def test_overflow_free_hash_and_numpy_torch_residual_parity(self) -> None:
        ids = [[101, 202, 303, 404, 505, 606, 707, 808]]
        py_ids, py_msk = compute_ngram_hashes_python(ids, num_heads=4, head_buckets=64)
        th_ids, th_msk = compute_ngram_hashes_torch(torch.tensor(ids, dtype=torch.long), num_heads=4, head_buckets=64)
        np.testing.assert_array_equal(np.asarray(py_ids), th_ids.numpy())
        np.testing.assert_allclose(np.asarray(py_msk), th_msk.numpy(), atol=0.0)

        # Numpy vs PyTorch SymbolicResidualLayer parity and exact step-0 identity
        torch.manual_seed(5)
        th_layer = SymbolicResidualLayer(d_model=32, num_heads=4, head_buckets=64, head_dim=8, num_passes=3)
        np_layer = SymbolicResidualLayerNumpy(d_model=32, num_heads=4, head_buckets=64, head_dim=8, num_passes=3)
        h_np = np.random.default_rng(9).standard_normal((1, 8, 32)).astype(np.float32)
        h_th = torch.from_numpy(h_np)
        ids_th = torch.tensor(ids, dtype=torch.long)

        # Step-0 exact identity
        self.assertEqual(float((th_layer(h_th, ids_th) - h_th).detach().abs().max()), 0.0)
        self.assertEqual(float(np.abs(np_layer.forward(h_np, ids) - h_np).max()), 0.0)

        # Sync non-zero weights and assert parity
        with torch.no_grad():
            th_layer.gate.copy_(torch.tensor([[0.3], [0.2], [0.1]]))
            th_layer.table.weight.normal_(std=0.05)
        np_layer.table[:] = th_layer.table.weight.detach().numpy()
        np_layer.out_proj[:] = th_layer.out_proj.weight.detach().numpy()
        np_layer.norm_weight[:] = th_layer.norm_weight.detach().numpy()
        np_layer.gate[:] = th_layer.gate.detach().numpy()

        y_th = th_layer(h_th, ids_th, pass_idx=1).detach().numpy()
        y_np = np_layer.forward(h_np, ids, pass_idx=1)
        np.testing.assert_allclose(y_th, y_np, atol=1e-5)

        budget = estimate_symbolic_residual_budget(
            d_model=2304, num_heads=4, head_buckets=16384, head_dim=64, num_passes=3, use_match_len_sidecar=True
        )
        self.assertEqual(budget["total_params"], 4_934_211)


if __name__ == "__main__":
    unittest.main()
