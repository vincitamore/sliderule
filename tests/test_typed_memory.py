"""Offline unit tests for `sliderule.symbolic.typed_memory`."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sliderule.symbolic.inline_probes import ServiceRecord, build_demo_schema_snapshot
from sliderule.symbolic.typed_memory import (
    ENTITY_FEAT_DIM,
    ENTITY_FEAT_INDEX,
    STATE_ATOM_DIM,
    StreamingStateAtoms,
    TypedEntityMemoryLayer,
    attach_typed_entity_memory_hook,
    compile_typed_entity_memory,
    compute_entity_hashes_python,
    compute_entity_hashes_torch,
    encode_text_to_ids,
    estimate_typed_entity_memory_budget,
)


class TestTypedMemory(unittest.TestCase):
    def test_compile_latency_and_hot_reload_zero_retrain(self) -> None:
        snap1 = build_demo_schema_snapshot()
        tbl1 = compile_typed_entity_memory(snap1)
        self.assertLess(tbl1.compile_ms, 50.0)
        self.assertGreater(tbl1.populated_buckets, 20)

        # Known demo host fires expected staging/prod flags
        v_prod = tbl1.lookup_text("svc-web-01")
        self.assertGreater(float(v_prod[:, ENTITY_FEAT_INDEX["is_production_scope"]].max()), 0.5)
        v_stage = tbl1.lookup_text("staging-rtr-01")
        self.assertGreater(float(v_stage[:, ENTITY_FEAT_INDEX["is_staging_scope"]].max()), 0.5)

        # Build TypedEntityMemoryLayer with non-zero gate and verify zero-retrain hot_reload_table
        torch.manual_seed(17)
        layer = TypedEntityMemoryLayer(d_model=64, entity_table=tbl1, num_passes=3)
        with torch.no_grad():
            layer.gate.copy_(torch.tensor([0.5, 0.5, 0.5]))

        new_host_ids = torch.tensor([encode_text_to_ids("staging-canary-99")], dtype=torch.long)
        h = torch.randn(1, new_host_ids.shape[1], 64)
        feats_before = layer.lookup_entity_features(new_host_ids)
        self.assertEqual(float(feats_before[:, :, ENTITY_FEAT_INDEX["is_staging_scope"]].max()), 0.0)

        # Add brand-new synthetic host + doc and hot-reload in <10 ms
        new_svc = ServiceRecord(
            name="staging-canary-99",
            display_name="Staging Canary Node 99",
            kind="switch",
            adapter="ssh",
            vendor="switchos",
            site="lab",
            lifecycle="active",
            mgmt_ip="203.0.113.99",
            is_staging_scope=True,
            requires_snapshot_sop=False,
        )
        snap2 = replace(snap1, services=(*snap1.services, new_svc))
        tbl2 = compile_typed_entity_memory(snap2)
        reload_ms = layer.hot_reload_table(tbl2)
        self.assertLess(reload_ms, 25.0)

        feats_after = layer.lookup_entity_features(new_host_ids)
        self.assertEqual(float(feats_after[:, :, ENTITY_FEAT_INDEX["is_staging_scope"]].max()), 1.0)
        out_after = layer(h, new_host_ids, pass_idx=0)
        self.assertGreater(float((out_after - h).detach().abs().max()), 1e-4)

    def test_step0_exact_identity_and_hash_parity(self) -> None:
        tbl = compile_typed_entity_memory()
        ids_list = [encode_text_to_ids("fleet-cli fw filter list --host svc-web-01")]
        py_ids, py_msk = compute_entity_hashes_python(ids_list)
        th_ids, th_msk = compute_entity_hashes_torch(torch.tensor(ids_list, dtype=torch.long))
        np.testing.assert_array_equal(np.asarray(py_ids), th_ids.numpy())
        np.testing.assert_allclose(np.asarray(py_msk), th_msk.numpy(), atol=0.0)

        for dtype in (torch.float32, torch.bfloat16):
            layer = TypedEntityMemoryLayer(d_model=64, entity_table=tbl, num_passes=3).to(dtype=dtype)
            h = torch.randn(1, len(ids_list[0]), 64, dtype=dtype)
            ids_t = torch.tensor(ids_list, dtype=torch.long)
            for p_idx in range(3):
                out = layer(h, ids_t, pass_idx=p_idx)
                self.assertEqual(float((out - h).detach().abs().max()), 0.0)

        # 3-pass looped hook integration
        core = nn.Linear(64, 64, bias=False)
        layer_f = TypedEntityMemoryLayer(d_model=64, entity_table=tbl, num_passes=3)
        handle = attach_typed_entity_memory_hook(core, layer_f)
        try:
            ids_t = torch.tensor(ids_list, dtype=torch.long)
            handle.set_batch(ids_t)
            x = torch.randn(1, len(ids_list[0]), 64)
            for _ in range(3):
                x = core(x)
            self.assertEqual(tuple(x.shape), (1, len(ids_list[0]), 64))
        finally:
            handle.remove()

    def test_streaming_state_atoms_causality_and_probe_isolation(self) -> None:
        tbl = compile_typed_entity_memory()
        atoms = StreamingStateAtoms(tbl)

        # 1. Production write risk + unsnapshotted risk detection
        _, snaps_prod, vecs_prod = atoms.process_text("fleet-cli fw filter add --host svc-web-01")
        self.assertEqual(vecs_prod.shape[1], STATE_ATOM_DIM)
        self.assertTrue(snaps_prod[-1].prod_write_risk)
        self.assertTrue(snaps_prod[-1].unsnapshotted_write_risk)

        # 2. Snapshot-before-write clears unsnapshotted risk on staging host
        _, snaps_ok, _ = atoms.process_text(
            "fleet-cli snapshot --host staging-rtr-01\nfleet-cli fw filter add --host staging-rtr-01"
        )
        self.assertFalse(snaps_ok[-1].prod_write_risk)
        self.assertFalse(snaps_ok[-1].unsnapshotted_write_risk)
        self.assertTrue(snaps_ok[-1].snapshot_seen_before_write)

        # 3. Native <|content_thinking|> never sets in_probe_tag; [[probe:...]]> clears in_doc_link
        toks_probe = ["<|content_thinking|>", "plan", "<|content_text|>", "[[", "probe", ":", "doc", "|", "path", "=", "specs/change-control", "]]", ">"]
        snaps_p, vecs_batch = atoms.process_tokens(toks_probe)
        self.assertFalse(snaps_p[0].in_probe_tag)
        self.assertFalse(snaps_p[2].in_probe_tag)
        self.assertTrue(snaps_p[5].in_probe_tag)
        self.assertFalse(snaps_p[5].in_doc_link)
        self.assertFalse(snaps_p[-1].in_probe_tag)

        # Exact 0.0 ULP batch == stream parity
        atoms.reset()
        stream_vecs = np.stack([atoms.step(tok).to_vector() for tok in toks_probe], axis=0)
        np.testing.assert_array_equal(vecs_batch, stream_vecs)

        # IPv4 / CIDR automaton
        _, snaps_ip, _ = atoms.process_text("subnet 192.0.2.10/24 ok")
        self.assertTrue(any(s.in_cidr_suffix for s in snaps_ip))

        budget = estimate_typed_entity_memory_budget(d_model=2304, num_passes=3)
        self.assertEqual(budget["proj_in_dim"], ENTITY_FEAT_DIM + STATE_ATOM_DIM)


if __name__ == "__main__":
    unittest.main()
