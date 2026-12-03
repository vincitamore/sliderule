"""Convert attention-only looped-MoE LoRA adapters to vLLM Punica BF16 format.

Empirical Multi-LoRA Serving Law (see ``benchmarks/results/a100_attn_only_multilora_law.md``):
  - Post-hoc slicing attention weights out of a jointly trained MoE+attention
    LoRA collapses quality below the unadapted base model.
  - Training attention-only ``r=64`` (``alpha=128``) from scratch concentrates
    adaptation into the 5 Punica-supported attention projections, yielding
    ``66.78 MiB`` BF16 adapters (``46.3x`` smaller than ``3,090.80 MiB`` full
    MoE+attention adapters) that retain ``96.7%-97.7%`` held-out quality while
    hot-swapping at ``-5.7 ms`` mean overhead (zero stall) on quantized vLLM.

By default this converter refuses checkpoints that contain routed MoE expert
LoRA tensors (``allow_unsafe_slice=False``) so joint adapters cannot silently
degrade during deployment.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

# Unsloth / PEFT looped-MoE attention projection -> vLLM Punica checkpoint name
ATTN_LORA_KEY_MAP: tuple[tuple[str, str], ...] = (
    (".self_attn.q_proj.linear.", ".attn.wq_du."),
    (".self_attn.k_proj.linear.", ".attn.wk_dv."),
    (".self_attn.v_proj.linear.", ".attn.wv_dv."),
    (".self_attn.o_proj.linear.", ".attn.wo_ud."),
    (".self_attn.o_proj.gate_proj.", ".attn.gate_attn."),
)

VLLM_PUNICA_TARGET_MODULES: tuple[str, ...] = (
    "wq_du",
    "wk_dv",
    "wv_dv",
    "wo_ud",
    "gate_attn",
)

_MOE_EXPERT_MARKERS: tuple[str, ...] = (
    ".mlp.experts.",
    ".block_sparse_moe.experts.",
    ".ffn_gate_up_exps.",
    ".ffn_down_exps.",
)


@dataclass(frozen=True)
class LoraConversionStats:
    """Summary returned by ``convert_attn_lora_dir`` and state-dict remappers."""

    converted_tensors: int
    skipped_expert_tensors: int
    total_params: int
    estimated_bf16_bytes: int
    output_safetensors_bytes: int | None = None

    @property
    def estimated_bf16_mib(self) -> float:
        return self.estimated_bf16_bytes / (1024.0 * 1024.0)

    @property
    def output_safetensors_mib(self) -> float | None:
        if self.output_safetensors_bytes is None:
            return None
        return self.output_safetensors_bytes / (1024.0 * 1024.0)


def is_moe_expert_lora_key(key: str) -> bool:
    """Return True if a LoRA tensor key belongs to a routed MoE expert weight."""
    return any(marker in key for marker in _MOE_EXPERT_MARKERS)


def map_attn_lora_key(
    key: str,
    key_map: Sequence[tuple[str, str]] = ATTN_LORA_KEY_MAP,
) -> str:
    """Map one Unsloth/PEFT attention LoRA tensor key to vLLM Punica naming."""
    remapped = key.replace("model.language_model.", "model.llm.")
    for old_sub, new_sub in key_map:
        if old_sub in remapped:
            return remapped.replace(old_sub, new_sub)
    raise ValueError(f"Unmapped attention LoRA tensor key: {key!r}")


def _tensor_numel(tensor: Any) -> int:
    if hasattr(tensor, "numel") and callable(tensor.numel):
        return int(tensor.numel())
    if hasattr(tensor, "size"):
        return int(tensor.size)
    raise TypeError(f"Unsupported tensor object without numel/size: {type(tensor)!r}")


def _cast_to_bf16_if_torch(tensor: Any) -> Any:
    if hasattr(tensor, "to") and hasattr(tensor, "contiguous"):
        try:
            import torch

            if isinstance(tensor, torch.Tensor):
                return tensor.to(torch.bfloat16).contiguous()
        except ImportError:
            pass
    return tensor


def remap_attn_lora_state_dict(
    tensors: Mapping[str, Any],
    *,
    allow_unsafe_slice: bool = False,
    cast_bf16: bool = True,
    key_map: Sequence[tuple[str, str]] = ATTN_LORA_KEY_MAP,
) -> tuple[dict[str, Any], LoraConversionStats]:
    """Remap an attention-only LoRA state dict to vLLM Punica keys.

    Raises ``ValueError`` if routed MoE expert LoRA keys are present unless
    ``allow_unsafe_slice=True`` is explicitly passed.
    """
    expert_keys = [k for k in tensors if is_moe_expert_lora_key(k)]
    if expert_keys and not allow_unsafe_slice:
        raise ValueError(
            f"Refusing to post-hoc slice {len(expert_keys)} MoE expert LoRA tensors "
            f"(e.g. {expert_keys[0]!r}). Post-hoc slicing of joint MoE+attention adapters "
            "collapses held-out quality below the unadapted base model. Train an "
            "attention-only r=64 adapter from scratch instead, or pass "
            "allow_unsafe_slice=True to override."
        )

    out: dict[str, Any] = {}
    total_params = 0
    for k, v in tensors.items():
        if is_moe_expert_lora_key(k):
            continue
        nk = map_attn_lora_key(k, key_map=key_map)
        if nk in out:
            raise ValueError(f"Duplicate mapped vLLM Punica key {nk!r} from {k!r}")
        out[nk] = _cast_to_bf16_if_torch(v) if cast_bf16 else v
        total_params += _tensor_numel(v)

    if not out:
        raise ValueError("No attention LoRA tensors found in input checkpoint")

    stats = LoraConversionStats(
        converted_tensors=len(out),
        skipped_expert_tensors=len(expert_keys),
        total_params=total_params,
        estimated_bf16_bytes=total_params * 2,
    )
    return out, stats


def rewrite_punica_adapter_config(
    config: Mapping[str, Any],
    target_modules: Sequence[str] = VLLM_PUNICA_TARGET_MODULES,
) -> dict[str, Any]:
    """Rewrite PEFT ``adapter_config.json`` metadata for vLLM Punica serving."""
    new_cfg: dict[str, Any] = dict(config)
    new_cfg["target_modules"] = list(target_modules)
    new_cfg.pop("target_parameters", None)
    new_cfg.pop("unsloth_fused_expert_lora", None)
    if isinstance(new_cfg.get("auto_mapping"), dict):
        auto_map = dict(new_cfg["auto_mapping"])
        auto_map.pop("unsloth_fused_expert_lora", None)
        new_cfg["auto_mapping"] = auto_map
    return new_cfg


def convert_attn_lora_dir(
    src_dir: Path | str,
    dst_dir: Path | str,
    *,
    allow_unsafe_slice: bool = False,
) -> LoraConversionStats:
    """Convert an on-disk Unsloth/PEFT adapter directory to vLLM Punica BF16."""
    try:
        from safetensors.torch import load_file, save_file
    except ImportError as exc:
        raise RuntimeError(
            "safetensors and torch are required for on-disk LoRA conversion "
            "(install with `pip install torch safetensors`)."
        ) from exc

    src = Path(src_dir)
    dst = Path(dst_dir)
    cfg_path = src / "adapter_config.json"
    sf_path = src / "adapter_model.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {src}")
    if not sf_path.is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {src}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tensors = load_file(str(sf_path))
    out_tensors, stats = remap_attn_lora_state_dict(
        tensors,
        allow_unsafe_slice=allow_unsafe_slice,
        cast_bf16=True,
    )

    dst.mkdir(parents=True, exist_ok=True)
    out_sf = dst / "adapter_model.safetensors"
    save_file(out_tensors, str(out_sf))

    new_cfg = rewrite_punica_adapter_config(cfg)
    (dst / "adapter_config.json").write_text(
        json.dumps(new_cfg, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    return LoraConversionStats(
        converted_tensors=stats.converted_tensors,
        skipped_expert_tensors=stats.skipped_expert_tensors,
        total_params=stats.total_params,
        estimated_bf16_bytes=stats.estimated_bf16_bytes,
        output_safetensors_bytes=out_sf.stat().st_size,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sliderule-lora-convert",
        description=(
            "Convert a trained-from-scratch attention-only LoRA adapter into "
            "BF16 vLLM Punica format (~66.78 MiB at r=64)."
        ),
    )
    parser.add_argument("src_dir", type=Path, help="Source PEFT/Unsloth adapter directory")
    parser.add_argument("dst_dir", type=Path, help="Destination vLLM Punica adapter directory")
    parser.add_argument(
        "--allow-unsafe-slice",
        action="store_true",
        help=(
            "Override the guard that rejects joint MoE+attention adapters. "
            "Not recommended: post-hoc slicing collapses held-out quality."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    stats = convert_attn_lora_dir(
        args.src_dir,
        args.dst_dir,
        allow_unsafe_slice=bool(args.allow_unsafe_slice),
    )
    out_mib = stats.output_safetensors_mib if stats.output_safetensors_mib is not None else stats.estimated_bf16_mib
    print(
        f"[sliderule-lora-convert] {args.src_dir} -> {args.dst_dir}: "
        f"{stats.converted_tensors} BF16 tensors ({out_mib:.2f} MiB), "
        f"skipped_expert={stats.skipped_expert_tensors}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
