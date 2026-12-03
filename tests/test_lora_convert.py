"""Offline unit tests for `sliderule.bench.lora_convert` and A100 benchmark JSON integrity."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sliderule.bench import lora_convert as lc


def _sample_attn_only_state_dict() -> dict[str, torch.Tensor]:
    prefix = "base_model.model.model.language_model.layers.0"
    return {
        f"{prefix}.self_attn.q_proj.linear.lora_A.weight": torch.randn(64, 256, dtype=torch.float32),
        f"{prefix}.self_attn.q_proj.linear.lora_B.weight": torch.randn(256, 64, dtype=torch.float32),
        f"{prefix}.self_attn.k_proj.linear.lora_A.weight": torch.randn(64, 256, dtype=torch.float32),
        f"{prefix}.self_attn.k_proj.linear.lora_B.weight": torch.randn(128, 64, dtype=torch.float32),
        f"{prefix}.self_attn.v_proj.linear.lora_A.weight": torch.randn(64, 256, dtype=torch.float32),
        f"{prefix}.self_attn.v_proj.linear.lora_B.weight": torch.randn(128, 64, dtype=torch.float32),
        f"{prefix}.self_attn.o_proj.linear.lora_A.weight": torch.randn(64, 256, dtype=torch.float32),
        f"{prefix}.self_attn.o_proj.linear.lora_B.weight": torch.randn(256, 64, dtype=torch.float32),
        f"{prefix}.self_attn.o_proj.gate_proj.lora_A.weight": torch.randn(64, 256, dtype=torch.float32),
        f"{prefix}.self_attn.o_proj.gate_proj.lora_B.weight": torch.randn(256, 64, dtype=torch.float32),
    }


class TestLoraConvert(unittest.TestCase):
    def test_remap_attn_only_state_dict_and_bf16_cast(self) -> None:
        sd = _sample_attn_only_state_dict()
        out, stats = lc.remap_attn_lora_state_dict(sd)

        self.assertEqual(stats.converted_tensors, 10)
        self.assertEqual(stats.skipped_expert_tensors, 0)
        expected_params = sum(t.numel() for t in sd.values())
        self.assertEqual(stats.total_params, expected_params)
        self.assertEqual(stats.estimated_bf16_bytes, expected_params * 2)

        for target in lc.VLLM_PUNICA_TARGET_MODULES:
            key_a = f"base_model.model.model.llm.layers.0.attn.{target}.lora_A.weight"
            key_b = f"base_model.model.model.llm.layers.0.attn.{target}.lora_B.weight"
            self.assertIn(key_a, out)
            self.assertIn(key_b, out)
            self.assertEqual(out[key_a].dtype, torch.bfloat16)
            self.assertEqual(out[key_b].dtype, torch.bfloat16)

    def test_post_hoc_expert_slice_guard_and_override(self) -> None:
        sd = _sample_attn_only_state_dict()
        sd["base_model.model.model.language_model.layers.6.mlp.experts.gate_up_proj.lora_A.weight"] = (
            torch.randn(32, 256, dtype=torch.float32)
        )

        self.assertTrue(
            lc.is_moe_expert_lora_key(
                "base_model.model.model.language_model.layers.6.mlp.experts.gate_up_proj.lora_A.weight"
            )
        )
        with self.assertRaises(ValueError) as ctx:
            lc.remap_attn_lora_state_dict(sd)
        self.assertIn("Post-hoc slicing", str(ctx.exception))

        out, stats = lc.remap_attn_lora_state_dict(sd, allow_unsafe_slice=True)
        self.assertEqual(stats.converted_tensors, 10)
        self.assertEqual(stats.skipped_expert_tensors, 1)
        self.assertEqual(len(out), 10)

    def test_unmapped_key_rejected_and_config_rewrite(self) -> None:
        with self.assertRaises(ValueError):
            lc.map_attn_lora_key("base_model.model.model.language_model.layers.0.unknown_proj.lora_A.weight")

        cfg = {
            "r": 64,
            "lora_alpha": 128,
            "target_modules": ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear", "gate_proj"],
            "target_parameters": ["experts.gate_up_proj"],
            "unsloth_fused_expert_lora": True,
            "auto_mapping": {"base_model_class": "LoopedMoE", "unsloth_fused_expert_lora": True},
        }
        rewritten = lc.rewrite_punica_adapter_config(cfg)
        self.assertEqual(rewritten["target_modules"], list(lc.VLLM_PUNICA_TARGET_MODULES))
        self.assertNotIn("target_parameters", rewritten)
        self.assertNotIn("unsloth_fused_expert_lora", rewritten)
        self.assertNotIn("unsloth_fused_expert_lora", rewritten["auto_mapping"])
        self.assertEqual(rewritten["r"], 64)
        self.assertEqual(rewritten["lora_alpha"], 128)

    def test_on_disk_conversion_and_cli_smoke(self) -> None:
        sd = _sample_attn_only_state_dict()
        cfg = {
            "r": 64,
            "lora_alpha": 128,
            "target_modules": ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear", "gate_proj"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src_attn_r64"
            dst = Path(tmp) / "dst_punica_bf16"
            src.mkdir()
            save_file(sd, str(src / "adapter_model.safetensors"))
            (src / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = lc.main([str(src), str(dst)])
            self.assertEqual(rc, 0)
            self.assertIn("10 BF16 tensors", buf.getvalue())

            loaded = load_file(str(dst / "adapter_model.safetensors"))
            self.assertEqual(len(loaded), 10)
            self.assertTrue(all(t.dtype == torch.bfloat16 for t in loaded.values()))
            out_cfg = json.loads((dst / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(out_cfg["target_modules"], list(lc.VLLM_PUNICA_TARGET_MODULES))

    def test_new_a100_benchmark_artifacts_internal_consistency(self) -> None:
        bench = REPO_ROOT / "benchmarks" / "results"

        # 1. Attention-only r=64 Multi-LoRA serving law
        ml = json.loads((bench / "a100_attn_only_multilora_law.json").read_text(encoding="utf-8"))
        full_b = ml["adapter_footprint"]["full_moe_plus_attn_r32"]["safetensors_bytes"]
        attn_b = ml["adapter_footprint"]["attn_only_r64_vllm_punica_bf16"]["safetensors_bytes"]
        self.assertAlmostEqual(full_b / attn_b, ml["adapter_footprint"]["attn_only_r64_vllm_punica_bf16"]["size_reduction_vs_full_x"], places=1)
        self.assertAlmostEqual(attn_b / (1024.0 * 1024.0), 66.78, places=2)
        for row in ml["trained_from_scratch_comparison"]["held_out_suites"]:
            expected_ret = 100.0 * row["attn_r64_passed"] / row["full_r32_passed"]
            self.assertAlmostEqual(row["retention_pct"], expected_ret, places=1)

        # 2. Evolutionary context optimization
        ctx = json.loads((bench / "a100_evolutionary_context_opt.json").read_text(encoding="utf-8"))
        ce = ctx["dev_optimization"]["conformal_early_exit"]
        self.assertEqual(ce["full_evaluations"] + ce["early_exits"], ce["total_evaluated"])
        self.assertAlmostEqual(100.0 * ce["early_exits"] / ce["total_evaluated"], ce["early_exit_rate_pct"], places=1)
        self.assertEqual(ce["audit_false_negatives"], 0)
        summary = ctx["blind_held_out_evaluation"]["cross_architecture_summary"]
        self.assertAlmostEqual(summary["min_combined_score"] / summary["max_combined_score"], summary["transfer_retention_ratio"], places=4)

        # 3. Split-K quantized KV FlashDecode & 6-bit+CSR BW16
        sk = json.loads((bench / "a100_splitk_kv_and_bw16_6bit_csr.json").read_text(encoding="utf-8"))
        p6 = sk["bw16_full_400_tensor_inspection"]["vram_projections"]["6bit_csr"]
        self.assertAlmostEqual(p6["in_range_pct"] + p6["outlier_pct"], 100.0, places=3)
        self.assertTrue(p6["fits_32gb_with_128k_kv"])
        row_128k = [r for r in sk["triton_splitk_quantized_kv_flashdecode"]["rows"] if r["seq_len"] == 131072][0]
        self.assertAlmostEqual(row_128k["triton_unsplit_1l_ms"] / row_128k["triton_splitk_1l_ms"], row_128k["speedup_vs_unsplit_x"], places=1)
        self.assertAlmostEqual(row_128k["upstream_cuda_1l_ms"] / row_128k["triton_splitk_1l_ms"], row_128k["speedup_vs_upstream_cuda_x"], places=1)
        self.assertEqual(row_128k["triton_splitk_max_abs_err"], 0.0)

        # 4. Typed memory live hot-reload probe
        tm = json.loads((bench / "a100_typed_memory_hotswap.json").read_text(encoding="utf-8"))
        hr = tm["zero_retrain_hot_reload_probe"]
        self.assertEqual(hr["zero_retrain_weight_max_diff"], 0.0)
        self.assertEqual(hr["probes"]["control_unrelated_prose"]["assistant_nll_delta"], 0.0)
        self.assertEqual(hr["probes"]["control_unrelated_prose"]["final_logit_l2_delta"], 0.0)


if __name__ == "__main__":
    unittest.main()
