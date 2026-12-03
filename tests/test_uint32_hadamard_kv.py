"""Offline unit tests for `sliderule.kernels.uint32_hadamard_kv`."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sliderule.kernels import uint32_hadamard_kv as hkv


class TestUint32HadamardKV(unittest.TestCase):
    def test_hadamard32_orthogonality_and_device_cache(self) -> None:
        torch.manual_seed(17)
        x = torch.randn(4, 256, dtype=torch.float32)
        y = hkv.apply_hadamard32(x)
        x_rec = hkv.apply_hadamard32(y)
        self.assertLess(float((x_rec - x).abs().max().item()), 1e-5)
        self.assertIn("cpu", hkv._H32_DEVICE_CACHE)

    def test_pack_unpack_8_nibble_roundtrip_including_bit31_lane(self) -> None:
        torch.manual_seed(29)
        # Construct exact integer multiples of scale across [-7..+7] including lane 7 (bits 28..31)
        vals = torch.tensor(
            [[-7, -5, -3, -1, 0, 2, 5, 7] * 4],
            dtype=torch.float32,
        ) * 0.25
        words, scales = hkv.pack_uint32_k4v4(vals, use_hadamard=False)
        self.assertEqual(words.shape, (1, 4))
        self.assertEqual(words.dtype, torch.int32)
        self.assertEqual(scales.shape, (1, 1))
        self.assertEqual(scales.dtype, torch.float16)

        rec = hkv.unpack_uint32_k4v4(words, scales, use_hadamard=False)
        self.assertLess(float((rec - vals).abs().max().item()), 1e-3)

    def test_non_multiple_splitk_parity_and_empty_splits_h32_off_and_on(self) -> None:
        torch.manual_seed(777)
        # Include seq_len < num_splits (empty splits) plus prime/non-multiple lengths
        for seq_len, splits in ((1, 4), (7, 4), (31, 5), (131, 9), (257, 7), (4097, 16)):
            q = torch.randn((12, 128), dtype=torch.float32)
            k = torch.randn((seq_len, 4, 128), dtype=torch.float32)
            v = torch.randn((seq_len, 4, 128), dtype=torch.float32)
            for use_h32 in (False, True):
                kw, ks = hkv.pack_uint32_k4v4(k, use_hadamard=use_h32)
                vw, vs = hkv.pack_uint32_k4v4(v, use_hadamard=use_h32)
                ref = hkv.reference_k4v4_decode(
                    q, kw, ks, vw, vs, use_hadamard_k=use_h32, use_hadamard_v=use_h32
                )
                chunk_ref = hkv.chunked_reference_k4v4_decode(
                    q,
                    kw,
                    ks,
                    vw,
                    vs,
                    use_hadamard_k=use_h32,
                    use_hadamard_v=use_h32,
                    chunk_tokens=19 if seq_len <= 257 else 512,
                )
                self.assertLess(float((chunk_ref - ref).abs().max().item()), 1e-5)

                for var in ("unrolled", "gqa_shared"):
                    out = hkv.uint32_hadamard_splitk_decode(
                        q,
                        kw,
                        ks,
                        vw,
                        vs,
                        num_splits=splits,
                        block_n=16,
                        use_hadamard_k=use_h32,
                        use_hadamard_v=use_h32,
                        variant=var,
                        use_triton=False,
                    )
                    err = float((out - ref).abs().max().item())
                    self.assertLess(err, 1e-5, f"var={var}, seq={seq_len}, h32={use_h32}: err={err}")

    def test_hadamard_h32_reduces_channel_outlier_error(self) -> None:
        torch.manual_seed(909)
        n_q, n_kv, d, seq = 24, 4, 256, 128
        q = torch.randn((n_q, d), dtype=torch.float32) * 0.5
        k = torch.randn((seq, n_kv, d), dtype=torch.float32) * 0.35
        v = torch.randn((seq, n_kv, d), dtype=torch.float32) * 0.35
        k[:, :, 0::32] += 10.0
        v[:, :, 0::32] += 4.0

        qf = q.view(n_kv, n_q // n_kv, d)
        out_fp32 = torch.einsum(
            "hgs,shd->hgd",
            torch.softmax(torch.einsum("hgd,shd->hgs", qf, k) / (d ** 0.5), dim=-1),
            v,
        ).reshape(n_q, d)

        rel_l2 = {}
        cos = {}
        for use_h32 in (False, True):
            kw, ks = hkv.pack_uint32_k4v4(k, use_hadamard=use_h32)
            vw, vs = hkv.pack_uint32_k4v4(v, use_hadamard=use_h32)
            out_q = hkv.uint32_hadamard_splitk_decode(
                q, kw, ks, vw, vs, use_hadamard_k=use_h32, use_hadamard_v=use_h32, use_triton=False
            )
            rel_l2[use_h32] = float((out_q - out_fp32).norm().item() / out_fp32.norm().item())
            cos[use_h32] = float(
                F.cosine_similarity(out_q.reshape(1, -1), out_fp32.reshape(1, -1)).item()
            )
        self.assertGreater(rel_l2[False] / rel_l2[True], 2.0)
        self.assertGreater(cos[True], cos[False])

    def test_128k_byte_footprint_op_count_audit_and_cli_smoke(self) -> None:
        bytes_128k = hkv.kv_layer_bytes_k4v4(131072, 24, 4, 256)
        self.assertEqual(bytes_128k, 151019520)
        audit = hkv.count_kv_unpack_ops(131072, 4, 256)
        self.assertEqual(audit["kv_bytes_k4v4"], 150994944)
        self.assertEqual(audit["load_reduction_uint32_x"], 4.0)
        self.assertEqual(audit["load_reduction_uint4_x"], 16.0)
        self.assertEqual(audit["total_op_reduction_x"], 9.0)

        script = str(REPO_ROOT / "sliderule" / "kernels" / "uint32_hadamard_kv.py")
        proc = subprocess.run(
            [sys.executable, script, "--device", "cpu", "--offline-smoke", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertTrue(data["parity_all_passed"])
        self.assertEqual(len(data["parity_checks"]), 4)
        self.assertEqual(len(data["latency_sweep"]), 4)
        md = hkv.render_benchmark_markdown(data)
        self.assertIn("unrolled", md)


if __name__ == "__main__":
    unittest.main()
