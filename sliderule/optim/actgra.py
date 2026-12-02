#!/usr/bin/env python3
"""Pure-PyTorch PocketRL ActGRA + 4-bit/8-bit Stochastic Rounding Remainder Optimizer.

Ported and extended from PocketRL (Stephen Chung & Wenyu Du, DualverseAI, arXiv:2611.37942,
https://github.com/dualverse-ai/pocketrl, Apache-2.0; see NOTICE).

Two orthogonal memory-reduction mechanisms for full-parameter BF16 RLVR training (7B on a
single 32 GB GPU with zero CPU offload; portable across CUDA, ROCm gfx1201, and CPU):

  1. QuantizedRemainderBF16:
     Stores packed 4-bit signed remainders (2 nibbles per uint8 byte -> exact 0.5 B/param;
     2.5 B/param total with BF16 weights) or 8-bit signed remainders (1.0 B/param) alongside
     BF16 weights, quantized against exact BF16 half-ULP h(w) = ULP_bf16(w) / 2 with unbiased
     stochastic rounding and +8 neighbor carry so 1e-6 RL updates never stall at 0.

  2. ActGRAOptimizer (torch.optim.Optimizer subclass + hook manager):
     Fits an activation-range orthonormal basis Q in R^{k x r} (stored transposed as B = Q^T
     in R^{r x k}) per projected linear layer via streaming Halko randomized QR sketching,
     periodically refitted every K steps with momentum transport M <- M (B_old B_new^T).
     Projected linear weights have autograd disabled; forward hooks cache X B^T and backward
     hooks accumulate S = sum_t dY_t^T (X_t B^T) in R^{d x r} without ever materializing full
     d x k gradients, running row-variance Adam in projected space and lifting updates back
     into BF16 weights via row-chunked QuantizedRemainderBF16.

MoE-aware workbench extensions:
  - Per-module rank policy: dense_rank (default 128) for attention/dense/shared MLP layers,
    expert_rank (default 32) for sparse MoE expert modules, and automatic router/gate exclusion.
  - Graceful low-token and cold-expert fallback during basis refit (SVD subspace completion
    when 0 < tokens < rank; keep-previous or deterministic random orthonormal when tokens == 0)
    and graceful gradient skip when an expert receives 0 tokens in a training step.
  - Seamless auto_calibrate=True mode for standard PyTorch / TRL GRPOTrainer loops AND explicit
    PocketRL calibrate() / begin_step() / step() two-phase mode.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import re
from typing import Any, Callable, Iterator, Sequence
import warnings

import torch
from torch import nn


DEFAULT_BETAS: tuple[float, float] = (0.9, 0.95)
DEFAULT_EPS: float = 1e-8
SEED_MASK: int = 0x7FFF_FFFF_FFFF_FFFF
_MIN_HALF_ULP: float = 1.1920929e-7  # 2^-23 (FP32 eps floor for zero/subnormal weights)

# Matches MoE routers / gates without matching MLP projections like gate_proj or gate_up_proj.
DEFAULT_ROUTER_PATTERN = re.compile(
    r"(^|\.)((\w+_)?router|(mlp|moe|block_sparse_moe|feed_forward|ffn)\.gate|shared_expert_gate|gate_router)(\.|$)"
)
# Matches routed MoE expert sub-modules (deliberately excludes shared_expert which sees all tokens).
DEFAULT_EXPERT_PATTERN = re.compile(
    r"(^|\.)(experts|switch_mlp|routed_experts|expert_\d+)(\.|$)"
)
# Embeddings and output head stay frozen by default (matches PocketRL's decoder-block training).
DEFAULT_EXCLUDE_PATTERN = re.compile(
    r"(^|\.)(embed_tokens|lm_head|wte|wpe|tok_embeddings|word_embeddings)(\.|$)"
)


def _compile_patterns(
    patterns: Sequence[str | re.Pattern[str]] | None,
    default: re.Pattern[str],
) -> tuple[re.Pattern[str], ...]:
    if patterns is None:
        return (default,)
    return tuple(re.compile(p) if isinstance(p, str) else p for p in patterns)


def _matches_any(name: str, patterns: Sequence[re.Pattern[str]]) -> bool:
    return any(p.search(name) is not None for p in patterns)


def bf16_half_ulp(weight_fp32: torch.Tensor) -> torch.Tensor:
    """Compute half-ULP h(w) = ULP_bf16(w) / 2 = 2^(E - 127) / 256 for FP32-promoted BF16 values.

    BF16 uses 8 exponent bits (same bias 127 as FP32) and 7 explicit mantissa bits, so
    ULP_bf16(w) = 2^(E - 127) / 128 and half-ULP h(w) = 2^(E - 127) / 256.
    Zero/subnormal entries are clamped to 2^-23 (~1.1920929e-7) to preserve a finite scale.
    """
    exponent = (weight_fp32.contiguous().view(torch.int32) & 0x7F800000).view(torch.float32)
    return exponent.mul_(1.0 / 256.0).clamp_min_(_MIN_HALF_ULP)


def bf16_ulp(weight_fp32: torch.Tensor) -> torch.Tensor:
    """Compute ULP_bf16(w) = 2 * bf16_half_ulp(w)."""
    return bf16_half_ulp(weight_fp32).mul_(2.0)


def _safe_qr(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduced QR in FP32 with safe CPU fallback if a GPU backend lacks a solver path."""
    mat = matrix.contiguous()
    try:
        return torch.linalg.qr(mat, mode="reduced")
    except RuntimeError:
        q, r = torch.linalg.qr(mat.cpu(), mode="reduced")
        return q.to(mat.device), r.to(mat.device)


def _safe_svd(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduced SVD in FP32 with safe CPU fallback."""
    mat = matrix.contiguous()
    try:
        return torch.linalg.svd(mat, full_matrices=False)
    except RuntimeError:
        u, s, vh = torch.linalg.svd(mat.cpu(), full_matrices=False)
        return u.to(mat.device), s.to(mat.device), vh.to(mat.device)


def _canonicalize_qr(q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Make QR columns sign-canonical using diag(R) and return Q^T in shape (rank, width)."""
    diag_signs = r.diagonal().sign()
    diag_signs.masked_fill_(diag_signs == 0, 1.0)
    return q.mul(diag_signs).T.contiguous()


def _random_orthonormal_basis(
    rank: int,
    width: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Return a deterministic FP32 orthonormal-row basis of shape (rank, width)."""
    gen = torch.Generator(device=device).manual_seed(int(seed) & SEED_MASK)
    mat = torch.randn((width, rank), device=device, dtype=torch.float32, generator=gen)
    q, r = _safe_qr(mat)
    return _canonicalize_qr(q, r)


def compute_subspace_retention(matrix: torch.Tensor, basis: torch.Tensor) -> float:
    """Return Frobenius energy retention ||M B^T||_F^2 / ||M||_F^2 for orthonormal-row basis B.

    For activations X in R^{T x k} or true gradients G in R^{d x k} and basis B in R^{r x k}
    (B B^T = I_r), this equals the fraction of squared Frobenius norm captured by the subspace.
    """
    with torch.no_grad():
        m = matrix.detach().float().reshape(-1, matrix.shape[-1])
        b = basis.detach().float()
        denom = float(m.square().sum())
        if denom <= 0.0:
            return 0.0
        proj = m @ b.T
        num = float(proj.square().sum())
        return max(0.0, min(1.0, num / denom))


def _unpack_4bit(packed: torch.Tensor, numel: int) -> torch.Tensor:
    """Unpack uint8 nibble storage into signed float32 counts in [-8, +7]."""
    lo = packed & 0x0F
    hi = packed >> 4
    unpacked = torch.stack((lo, hi), dim=1).reshape(-1)[:numel]
    return unpacked.float().sub_(8.0)


def _pack_4bit_(packed: torch.Tensor, quantized_flat: torch.Tensor) -> None:
    """Pack signed counts in [-8, +7] into uint8 storage (2 nibbles/byte) in place."""
    nibbles = quantized_flat.clamp(-8.0, 7.0).add_(8.0).to(torch.uint8)
    packed.copy_(nibbles[::2])
    high_count = nibbles.numel() // 2
    if high_count > 0:
        packed[:high_count].bitwise_or_(nibbles[1::2] << 4)
    if nibbles.numel() % 2 == 1:
        # Preserve neutral 8 (signed 0) in the unused trailing high nibble.
        packed[-1].bitwise_or_(0x80)


class QuantizedRemainderBF16:
    """Packed 4-bit (0.5 B/param) or 8-bit (1.0 B/param) stochastic rounding remainder for BF16 weights.

    Tracks sub-ULP fractional updates relative to each weight's exact BF16 half-ULP h(w):
        w_effective = w_bf16 + (count / scale) * h(w_bf16)
    where scale = 8 for 4-bit (bins in [-8, +7], step h(w)/8 = ULP(w)/16, carrying +8 to the
    adjacent BF16 representable value) and scale = 127 for 8-bit (bins in [-127, +127]).

    Combined storage with BF16 weights is 2.5 bytes/param (4-bit) or 3.0 bytes/param (8-bit),
    eliminating FP32 master weights while preserving unbiased accumulation of 1e-6 RL updates.
    """

    def __init__(self, weight: torch.Tensor, bits: int = 4, chunk_rows: int = 1024) -> None:
        if weight.dtype != torch.bfloat16:
            raise ValueError(f"QuantizedRemainderBF16 requires torch.bfloat16 weights, got {weight.dtype}")
        if bits not in (4, 8):
            raise ValueError(f"Rounding remainder bits must be 4 or 8, got {bits}")
        if chunk_rows < 2:
            raise ValueError(f"chunk_rows must be >= 2, got {chunk_rows}")
        self.bits: int = bits
        self.shape: tuple[int, ...] = tuple(weight.shape)
        self.numel: int = int(weight.numel())
        # Keep chunk_rows even so row chunks stay byte-aligned for 4-bit packed nibbles.
        self.chunk_rows: int = chunk_rows + (chunk_rows % 2)
        if bits == 4:
            self.counts = torch.full(
                ((self.numel + 1) // 2,),
                0x88,
                dtype=torch.uint8,
                device=weight.device,
            )
        else:
            self.counts = torch.zeros_like(weight, dtype=torch.int8)

    @property
    def scale(self) -> int:
        return 8 if self.bits == 4 else 127

    @property
    def nbytes(self) -> int:
        return int(self.counts.numel() * self.counts.element_size())

    @property
    def bytes_per_param(self) -> float:
        if self.numel == 0:
            return 0.0
        return self.nbytes / self.numel

    @property
    def total_bytes_per_param(self) -> float:
        if self.numel == 0:
            return 0.0
        return 2.0 + self.bytes_per_param

    @torch.no_grad()
    def to(self, device: torch.device | str) -> QuantizedRemainderBF16:
        """Move packed remainder storage to ``device`` if not already resident there."""
        target = torch.device(device)
        if self.counts.device != target:
            self.counts = self.counts.to(device=target)
        return self

    def _quantize_and_store_chunk_(
        self,
        target: torch.Tensor,
        high: torch.Tensor,
        residual: torch.Tensor,
        storage_slice: torch.Tensor,
        generator: torch.Generator | None,
    ) -> None:
        scale = self.scale
        rounded = (high + residual).to(torch.bfloat16)
        next_high = rounded.float()
        next_half_ulp = bf16_half_ulp(next_high)
        # Compensated residual (high - next_high) + residual avoids FP32 absorption when |delta| << |high|
        # (both high and next_high are exact BF16 values, so high - next_high is exact across adjacent ULPs).
        exact_residual = (high - next_high).add_(residual)
        if generator is not None:
            stochastic = torch.empty_like(exact_residual).uniform_(generator=generator)
        else:
            stochastic = torch.empty_like(exact_residual).uniform_()
        quantized = exact_residual.div_(next_half_ulp).mul_(scale)
        quantized.add_(stochastic).floor_()

        if self.bits == 4:
            # Carry +8 to the neighboring BF16 value and store its signed remainder.
            carry = quantized >= 8.0
            if bool(carry.any()):
                shifted = (next_high[carry] + 2.0 * next_half_ulp[carry]).to(torch.bfloat16)
                shifted_high = shifted.float()
                shifted_counts = next_high[carry] + next_half_ulp[carry] - shifted_high
                shifted_counts.div_(bf16_half_ulp(shifted_high)).mul_(scale).round_()
                rounded[carry] = shifted
                quantized[carry] = shifted_counts
            _pack_4bit_(storage_slice, quantized.reshape(-1))
        else:
            storage_slice.copy_(quantized.clamp_(-127.0, 127.0).to(torch.int8).reshape_as(storage_slice))
        target.copy_(rounded)

    @torch.no_grad()
    def reconstruct(self, weight: torch.Tensor) -> torch.Tensor:
        """Reconstruct effective FP32 values (BF16 weight + scaled remainder)."""
        if weight.dtype != torch.bfloat16:
            raise ValueError(f"Expected bfloat16 weight, got {weight.dtype}")
        if weight.numel() != self.numel:
            raise ValueError(f"Weight numel {weight.numel()} does not match remainder numel {self.numel}")
        if self.numel == 0:
            return weight.float()
        high = weight.float()
        if self.bits == 4:
            counts = _unpack_4bit(self.counts, self.numel).reshape_as(high)
        else:
            counts = self.counts.float().reshape_as(high)
        return high.add_(counts.mul_(1.0 / self.scale).mul_(bf16_half_ulp(high)))

    @torch.no_grad()
    def add_delta_(
        self,
        weight: torch.Tensor,
        delta: torch.Tensor,
        generator: torch.Generator | None = None,
        *,
        weight_decay_factor: float = 1.0,
        chunk_elems: int = 1 << 20,
    ) -> None:
        """Apply an arbitrary-shape FP32/BF16 delta in place via chunked stochastic rounding."""
        if weight.dtype != torch.bfloat16:
            raise ValueError(f"Expected bfloat16 weight, got {weight.dtype}")
        if weight.numel() != self.numel:
            raise ValueError(f"Weight numel {weight.numel()} does not match remainder numel {self.numel}")
        if delta.shape != weight.shape:
            raise ValueError(f"Delta shape {tuple(delta.shape)} does not match weight shape {tuple(weight.shape)}")
        if self.numel == 0:
            return

        contiguous = weight.is_contiguous()
        flat_w = weight.view(-1) if contiguous else weight.reshape(-1)
        flat_d = delta.reshape(-1)
        flat_c8 = None if self.bits == 4 else self.counts.reshape(-1)
        step = max(2, int(chunk_elems) + (int(chunk_elems) % 2))

        for start in range(0, self.numel, step):
            stop = min(start + step, self.numel)
            target = flat_w[start:stop]
            if self.bits == 4:
                packed = self.counts[start // 2:(stop + 1) // 2]
                counts = _unpack_4bit(packed, stop - start)
                storage = packed
            else:
                assert flat_c8 is not None
                storage = flat_c8[start:stop]
                counts = storage.float()

            high = target.float()
            residual = counts.mul_(1.0 / self.scale).mul_(bf16_half_ulp(high))
            if weight_decay_factor != 1.0:
                residual.mul_(weight_decay_factor).add_(high, alpha=weight_decay_factor - 1.0)
            residual.add_(flat_d[start:stop].float())
            self._quantize_and_store_chunk_(target, high, residual, storage, generator)

        if not contiguous:
            weight.copy_(flat_w.view_as(weight))

    @torch.no_grad()
    def add_low_rank_(
        self,
        weight: torch.Tensor,
        update: torch.Tensor,
        basis: torch.Tensor,
        generator: torch.Generator | None = None,
        *,
        weight_decay_factor: float = 1.0,
    ) -> None:
        """Lift a low-rank update (rows x rank) @ basis (rank x width) into BF16 weight in row chunks."""
        if weight.ndim != 2:
            raise ValueError(f"add_low_rank_ requires a 2D weight matrix, got shape {tuple(weight.shape)}")
        if weight.dtype != torch.bfloat16:
            raise ValueError(f"Expected bfloat16 weight, got {weight.dtype}")
        row_count, width = weight.shape
        if update.shape[0] != row_count or basis.shape[1] != width or update.shape[1] != basis.shape[0]:
            raise ValueError(
                f"Incompatible shapes for add_low_rank_: weight={tuple(weight.shape)}, "
                f"update={tuple(update.shape)}, basis={tuple(basis.shape)}"
            )
        if self.numel == 0:
            return

        matmul_dtype = torch.float32 if (update.dtype == torch.float32 or basis.dtype == torch.float32) else basis.dtype
        basis_mat = basis if basis.dtype == matmul_dtype else basis.to(matmul_dtype)
        for start in range(0, row_count, self.chunk_rows):
            stop = min(start + self.chunk_rows, row_count)
            target = weight[start:stop]
            if self.bits == 4:
                # Even chunk_rows guarantees start * width is always even (byte-aligned).
                packed = self.counts[start * width // 2:(stop * width + 1) // 2]
                counts = _unpack_4bit(packed, target.numel()).reshape_as(target)
                storage = packed
            else:
                storage = self.counts[start:stop]
                counts = storage.float()

            high = target.float()
            residual = counts.mul_(1.0 / self.scale).mul_(bf16_half_ulp(high))
            if weight_decay_factor != 1.0:
                residual.mul_(weight_decay_factor).add_(high, alpha=weight_decay_factor - 1.0)
            u_chunk = update[start:stop]
            if u_chunk.dtype != matmul_dtype:
                u_chunk = u_chunk.to(matmul_dtype)
            lifted = torch.matmul(u_chunk, basis_mat)
            residual.add_(lifted)
            self._quantize_and_store_chunk_(target, high, residual, storage, generator)


@dataclass
class _ActivationSketch:
    """Streaming Gaussian activation sketch Y = Omega @ X in R^{rank x width}."""

    value: torch.Tensor
    seed: int
    tokens: int = 0
    sequences: int = 0

    def add(self, inputs: torch.Tensor, max_tokens: int | None = None) -> None:
        activations = inputs.detach().reshape(-1, inputs.shape[-1])
        if activations.numel() == 0:
            return
        nonzero = activations.abs().amax(dim=-1) > 0
        if not bool(nonzero.any()):
            return
        activations = activations[nonzero]
        if max_tokens is not None:
            remaining = max_tokens - self.tokens
            if remaining <= 0:
                return
            if activations.shape[0] > remaining:
                activations = activations[:remaining]

        # Chunk very large token batches so Omega stays tiny in VRAM.
        rank = self.value.shape[0]
        for start in range(0, activations.shape[0], 8192):
            chunk = activations[start:start + 8192]
            tok = chunk.shape[0]
            self.sequences += 1
            seed = (self.seed + 65537 * self.sequences) & SEED_MASK
            gen = torch.Generator(device=chunk.device).manual_seed(seed)
            omega = torch.randn((rank, tok), device=chunk.device, dtype=torch.float32, generator=gen)
            self.value.addmm_(omega, chunk.float())
            self.tokens += tok


@dataclass
class _ProjectedLinear:
    """Per-layer ActGRA state: orthonormal basis B = Q^T, projected Adam state, and BF16 remainder."""

    name: str
    module: nn.Linear
    rank: int
    is_expert: bool
    seed: int
    remainder_bits: int
    betas: tuple[float, float] = DEFAULT_BETAS
    eps: float = DEFAULT_EPS
    weight_decay: float = 0.0
    momentum: torch.Tensor = field(init=False)
    variance: torch.Tensor = field(init=False)
    remainder: QuantizedRemainderBF16 = field(init=False)
    basis: torch.Tensor | None = field(init=False, default=None)
    gradient: torch.Tensor | None = field(init=False, default=None)
    local_step: int = field(init=False, default=0)
    last_refit_mode: str = field(init=False, default="uninitialized")
    last_refit_tokens: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        rows, width = self.module.weight.shape
        self.rank = max(1, min(int(self.rank), rows, width))
        device = self.module.weight.device
        self.momentum = torch.zeros((rows, self.rank), dtype=torch.bfloat16, device=device)
        self.variance = torch.zeros((rows, 1), dtype=torch.float32, device=device)
        self.remainder = QuantizedRemainderBF16(self.module.weight, bits=self.remainder_bits)

    @torch.no_grad()
    def sync_device(self) -> bool:
        """Move per-layer ActGRA tensors to match ``self.module.weight.device`` if drifted."""
        device = self.module.weight.device
        moved = False
        if self.momentum.device != device:
            self.momentum = self.momentum.to(device=device)
            moved = True
        if self.variance.device != device:
            self.variance = self.variance.to(device=device)
            moved = True
        if self.remainder.counts.device != device:
            self.remainder.to(device)
            moved = True
        if self.basis is not None and self.basis.device != device:
            self.basis = self.basis.to(device=device)
            moved = True
        if self.gradient is not None and self.gradient.device != device:
            self.gradient = self.gradient.to(device=device)
            moved = True
        return moved

    def _install_basis_with_transport(self, basis_fp32: torch.Tensor, seed: int) -> None:
        if self.basis is not None:
            transport = self.basis.float() @ basis_fp32.T
            self.momentum.copy_(self.momentum.float() @ transport)
        self.basis = basis_fp32.to(torch.bfloat16)
        self.seed = seed

    @torch.no_grad()
    def _complete_low_token_basis(
        self,
        scaled_sketch: torch.Tensor,
        tokens: int,
        seed: int,
    ) -> torch.Tensor | None:
        """Build a strictly orthonormal rank x width basis when 0 < tokens < rank.

        Extracts the exact right singular subspace of the observed tokens via reduced SVD,
        then completes the remaining (rank - eff_rank) directions using orthogonalized prior
        basis rows (if available) plus deterministic random directions via two-pass MGS + QR.
        """
        width = self.module.weight.shape[1]
        device = scaled_sketch.device
        _, singular_values, vh = _safe_svd(scaled_sketch)
        if not torch.isfinite(singular_values).all() or float(singular_values[0]) <= 1e-12:
            return None

        tol = float(singular_values[0]) * 1e-5
        eff_rank = int((singular_values > tol).sum().item())
        eff_rank = min(eff_rank, max(1, tokens), self.rank)
        if eff_rank <= 0:
            return None

        observed_rows = vh[:eff_rank].contiguous()
        if eff_rank == self.rank:
            return observed_rows

        need = self.rank - eff_rank
        gen = torch.Generator(device=device).manual_seed((seed + 131071) & SEED_MASK)
        rand_comp = torch.randn((need, width), device=device, dtype=torch.float32, generator=gen)

        if self.basis is not None:
            prev = self.basis.float()
            prev_orth = prev - (prev @ observed_rows.T) @ observed_rows
            prev_orth = prev_orth - (prev_orth @ observed_rows.T) @ observed_rows
            norms = prev_orth.norm(dim=1)
            order = torch.argsort(norms, descending=True)
            keep_mask = norms[order] > 0.25
            kept_idx = order[keep_mask][:need]
            if kept_idx.numel() > 0:
                kept = prev_orth[kept_idx]
                if kept.shape[0] < need:
                    cand = torch.cat((kept, rand_comp[:need - kept.shape[0]]), dim=0)
                else:
                    cand = kept + 1e-3 * rand_comp
            else:
                cand = rand_comp
        else:
            cand = rand_comp

        # Two-pass Modified Gram-Schmidt projection orthogonal to observed_rows.
        cand = cand - (cand @ observed_rows.T) @ observed_rows
        cand = cand - (cand @ observed_rows.T) @ observed_rows
        stack = torch.cat((observed_rows, cand), dim=0)
        q, r = _safe_qr(stack.T)
        if not torch.isfinite(q).all() or float(r.diagonal().abs().min()) <= 1e-6:
            # Degenerate candidate fallback: pure Gaussian complement.
            rand2 = torch.randn((need, width), device=device, dtype=torch.float32, generator=gen)
            rand2 = rand2 - (rand2 @ observed_rows.T) @ observed_rows
            rand2 = rand2 - (rand2 @ observed_rows.T) @ observed_rows
            q, r = _safe_qr(torch.cat((observed_rows, rand2), dim=0).T)
        return _canonicalize_qr(q, r)

    @torch.no_grad()
    def refit(self, activation_sketch: torch.Tensor | None, tokens: int, seed: int) -> str:
        """Fit or refresh the orthonormal basis B = Q^T with MoE cold/low-token fallback."""
        width = self.module.weight.shape[1]
        device = self.module.weight.device

        # Regime 1: Cold expert (0 tokens observed during calibration/sketching).
        if activation_sketch is None or tokens <= 0:
            self.last_refit_tokens = 0
            if self.basis is not None:
                self.last_refit_mode = "cold_keep_previous"
                return self.last_refit_mode
            basis_fp32 = _random_orthonormal_basis(self.rank, width, (seed + 7919) & SEED_MASK, device)
            self._install_basis_with_transport(basis_fp32, seed)
            self.last_refit_mode = "cold_random_orthonormal"
            return self.last_refit_mode

        scaled = activation_sketch.float().mul(1.0 / math.sqrt(tokens))
        sketch_norm = float(scaled.norm())
        if not math.isfinite(sketch_norm) or sketch_norm <= 1e-12:
            self.last_refit_tokens = 0
            if self.basis is not None:
                self.last_refit_mode = "cold_keep_previous"
                return self.last_refit_mode
            basis_fp32 = _random_orthonormal_basis(self.rank, width, (seed + 7919) & SEED_MASK, device)
            self._install_basis_with_transport(basis_fp32, seed)
            self.last_refit_mode = "cold_random_orthonormal"
            return self.last_refit_mode

        # Regime 2: Low-token sparse MoE fallback (0 < tokens < rank).
        if tokens < self.rank:
            basis_fp32 = self._complete_low_token_basis(scaled, tokens, seed)
            if basis_fp32 is not None and torch.isfinite(basis_fp32).all():
                self._install_basis_with_transport(basis_fp32, seed)
                self.last_refit_tokens = tokens
                self.last_refit_mode = "low_token_svd_complete"
                return self.last_refit_mode
            if self.basis is not None:
                self.last_refit_tokens = tokens
                self.last_refit_mode = "cold_keep_previous"
                return self.last_refit_mode
            basis_fp32 = _random_orthonormal_basis(self.rank, width, (seed + 7919) & SEED_MASK, device)
            self._install_basis_with_transport(basis_fp32, seed)
            self.last_refit_tokens = tokens
            self.last_refit_mode = "cold_random_orthonormal"
            return self.last_refit_mode

        # Regime 3: Standard Halko randomized QR range finder (tokens >= rank).
        gen = torch.Generator(device=device).manual_seed((seed + 7919) & SEED_MASK)
        signs = torch.randint(0, 2, scaled.shape, device=device, generator=gen, dtype=torch.int8)
        perturbation = torch.where(signs > 0, 1.0 / math.sqrt(width), -1.0 / math.sqrt(width))
        mean_norm = scaled.norm(dim=1).mean().clamp_min_(1e-6)
        perturbed = scaled + perturbation.mul_(1e-3 * mean_norm)
        q, r = _safe_qr(perturbed.T)
        basis_fp32 = _canonicalize_qr(q, r)
        if not torch.isfinite(basis_fp32).all():
            fallback = self._complete_low_token_basis(scaled, tokens, seed)
            basis_fp32 = fallback if fallback is not None else _random_orthonormal_basis(
                self.rank, width, (seed + 7919) & SEED_MASK, device
            )
            mode = "low_token_svd_complete" if fallback is not None else "cold_random_orthonormal"
        else:
            mode = "halko_qr"

        self._install_basis_with_transport(basis_fp32, seed)
        self.last_refit_tokens = tokens
        self.last_refit_mode = mode
        return mode

    @torch.no_grad()
    def apply(self, clip: float, lr: float, generator: torch.Generator) -> bool:
        """Apply row-variance projected Adam update and lift into BF16 + quantized remainder."""
        if self.gradient is None:
            return False
        if self.basis is None:
            raise RuntimeError(f"ActGRA basis missing when applying update for {self.name}")

        self.local_step += 1
        t = self.local_step
        beta1, beta2 = self.betas

        projected = self.gradient.mul_(clip)
        self.variance.mul_(beta2).add_(projected.square().mean(dim=1, keepdim=True), alpha=1.0 - beta2)
        momentum = self.momentum.float().mul_(beta1).add_(projected, alpha=1.0 - beta1)
        self.momentum.copy_(momentum)

        corrected_momentum = momentum.div_(1.0 - beta1 ** t)
        denom = self.variance.div(1.0 - beta2 ** t).sqrt_().add_(self.eps)
        normalized = corrected_momentum.div_(denom)
        if float(normalized.square().mean().sqrt()) > 1e-12:
            weight = self.module.weight
            scale = -lr * math.sqrt(weight.shape[1] / self.rank)
            update = normalized.mul_(scale).to(torch.bfloat16)
            wd_factor = (1.0 - lr * self.weight_decay) if self.weight_decay > 0.0 else 1.0
            self.remainder.add_low_rank_(
                weight,
                update,
                self.basis,
                generator,
                weight_decay_factor=wd_factor,
            )
        self.gradient = None
        return True


class ActGRAOptimizer(torch.optim.Optimizer):
    """Activation-fitted Gradient Projection optimizer with quantized BF16 rounding remainders.

    Subclasses ``torch.optim.Optimizer`` for native interoperability with PyTorch LR schedulers,
    HuggingFace Trainer, and TRL GRPOTrainer while supporting both:
      - Seamless ``auto_calibrate=True`` (default): automatically fits step-0 bases on the first
        grad-enabled forward pass and sketches/refits every ``refit_every`` steps without extra
        rollout passes (ignoring ``torch.no_grad()`` generation steps).
      - Explicit PocketRL two-phase API (``auto_calibrate=False``): caller runs
        ``with opt.calibrate(): ...``, ``opt.begin_step()``, ``loss.backward()``, ``opt.step()``.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 1e-6,
        dense_rank: int = 128,
        expert_rank: int = 32,
        refit_every: int = 8,
        min_sketch_tokens: int = 1024,
        remainder_bits: int = 4,
        betas: tuple[float, float] = DEFAULT_BETAS,
        eps: float = DEFAULT_EPS,
        weight_decay: float = 0.0,
        max_grad_norm: float = 1.0,
        seed: int = 42,
        auto_calibrate: bool = True,
        freeze_embeddings: bool = True,
        train_small_params: bool = True,
        max_small_param_numel: int = 4_000_000,
        rank_policy: Callable[[str, nn.Linear], int | None] | None = None,
        expert_patterns: Sequence[str | re.Pattern[str]] | None = None,
        router_patterns: Sequence[str | re.Pattern[str]] | None = None,
        exclude_patterns: Sequence[str | re.Pattern[str]] | None = None,
        allow_missing_grads: bool = True,
    ) -> None:
        if dense_rank < 1 or expert_rank < 1 or refit_every < 1 or min_sketch_tokens < 0:
            raise ValueError("dense_rank, expert_rank, and refit_every must be >= 1 and min_sketch_tokens >= 0")
        if not math.isfinite(lr) or lr <= 0.0:
            raise ValueError(f"Learning rate must be positive and finite, got {lr}")
        if not math.isfinite(max_grad_norm) or max_grad_norm < 0.0:
            raise ValueError(f"max_grad_norm must be nonnegative and finite, got {max_grad_norm}")
        if remainder_bits not in (4, 8):
            raise ValueError(f"remainder_bits must be 4 or 8, got {remainder_bits}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"betas must be in [0, 1), got {betas}")
        if weight_decay < 0.0 or not math.isfinite(weight_decay):
            raise ValueError(f"weight_decay must be nonnegative and finite, got {weight_decay}")

        self.model = model
        self.dense_rank = int(dense_rank)
        self.expert_rank = int(expert_rank)
        self.refit_every = int(refit_every)
        self.min_sketch_tokens = int(min_sketch_tokens)
        self.remainder_bits = int(remainder_bits)
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm)
        self.seed = int(seed)
        self.auto_calibrate = bool(auto_calibrate)
        self.allow_missing_grads = bool(allow_missing_grads)

        self._expert_regexes = _compile_patterns(expert_patterns, DEFAULT_EXPERT_PATTERN)
        self._router_regexes = _compile_patterns(router_patterns, DEFAULT_ROUTER_PATTERN)
        self._exclude_regexes = _compile_patterns(exclude_patterns, DEFAULT_EXCLUDE_PATTERN)

        self.step_number: int = 0
        self._refitted_at: int = -1
        self._calibrating: bool = False
        self._step_active: bool = bool(auto_calibrate)
        self._calib_sketches: dict[str, _ActivationSketch] = {}
        self._online_sketches: dict[str, _ActivationSketch] = {}
        self.last_grad_norm: float = 0.0
        self.last_calibration_stats: dict[str, Any] = {}
        self.last_step_stats: dict[str, Any] = {}
        self.unprojected_large_params: list[str] = []

        self._layers: dict[str, _ProjectedLinear] = {}
        self._small: dict[str, tuple[nn.Parameter, nn.Parameter]] = {}
        self._generators: dict[torch.device, torch.Generator] = {}
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []

        projected_param_names: set[str] = set()
        for mod_name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            is_expert = _matches_any(mod_name, self._expert_regexes)
            if rank_policy is not None:
                chosen_rank = rank_policy(mod_name, module)
                if chosen_rank is None:
                    continue
                if chosen_rank < 1:
                    raise ValueError(f"rank_policy returned invalid rank {chosen_rank} for {mod_name}")
            else:
                if _matches_any(mod_name, self._exclude_regexes):
                    continue
                if _matches_any(mod_name, self._router_regexes):
                    continue
                chosen_rank = self.expert_rank if is_expert else self.dense_rank

            if module.weight.dtype != torch.bfloat16:
                raise ValueError(
                    f"ActGRAOptimizer requires torch.bfloat16 weights for projected linear '{mod_name}', "
                    f"got {module.weight.dtype}. Cast the model via model.to(torch.bfloat16) first."
                )
            weight_name = f"{mod_name}.weight" if mod_name else "weight"
            layer_seed = (self.seed * 10007 + len(self._layers) * 1009 + 17) & SEED_MASK
            self._layers[weight_name] = _ProjectedLinear(
                name=weight_name,
                module=module,
                rank=chosen_rank,
                is_expert=is_expert,
                seed=layer_seed,
                remainder_bits=self.remainder_bits,
                betas=self.betas,
                eps=self.eps,
                weight_decay=self.weight_decay,
            )
            projected_param_names.add(weight_name)
            self._ensure_generator(module.weight.device)

        if not self._layers:
            raise ValueError("ActGRAOptimizer found no eligible nn.Linear layers to project")

        for param_name, param in model.named_parameters():
            if param_name in projected_param_names:
                param.requires_grad_(False)
                continue
            if freeze_embeddings and _matches_any(param_name, self._exclude_regexes):
                param.requires_grad_(False)
                continue
            is_router_param = _matches_any(param_name, self._router_regexes)
            is_small = (
                param.ndim <= 1
                or param_name.endswith("conv1d.weight")
                or is_router_param
                or param.numel() <= max_small_param_numel
            )
            if train_small_params and is_small:
                param.requires_grad_(True)
                master = nn.Parameter(param.detach().to(dtype=torch.float32, copy=True))
                self._small[param_name] = (param, master)
                self._ensure_generator(param.device)
            else:
                param.requires_grad_(False)
                if not _matches_any(param_name, self._exclude_regexes):
                    self.unprojected_large_params.append(param_name)

        if self.unprojected_large_params:
            warnings.warn(
                f"ActGRAOptimizer left {len(self.unprojected_large_params)} large non-Linear parameter(s) "
                f"frozen to protect VRAM (first: {self.unprojected_large_params[0]}).",
                UserWarning,
                stacklevel=2,
            )

        self._adam = (
            torch.optim.AdamW(
                [master for _, master in self._small.values()],
                lr=lr,
                betas=self.betas,
                eps=self.eps,
                weight_decay=self.weight_decay,
                foreach=False,
                fused=False,
            )
            if self._small
            else None
        )

        # Register managed parameters with torch.optim.Optimizer so LR schedulers & HF Trainer work natively.
        managed_params: list[nn.Parameter] = [layer.module.weight for layer in self._layers.values()]
        managed_params.extend(param for param, _ in self._small.values())
        defaults = dict(lr=lr, betas=self.betas, eps=self.eps, weight_decay=self.weight_decay)
        super().__init__(managed_params, defaults)

        # Install forward/backward hooks.
        self.attach_hooks()

    def _ensure_generator(self, device: torch.device) -> torch.Generator:
        if device not in self._generators:
            local_seed = (self.seed ^ (0x5A5A3C3C + len(self._generators))) & SEED_MASK
            self._generators[device] = torch.Generator(device=device).manual_seed(local_seed)
        return self._generators[device]

    @torch.no_grad()
    def sync_devices(self) -> bool:
        """Align all optimizer buffers, masters, Adam state, sketches, and RNG generators with model devices.

        Protects against external ``model.to(device)`` calls (e.g. inside HuggingFace Trainer / TRL
        GRPOTrainer) occurring after ``ActGRAOptimizer`` construction.
        """
        moved = False
        active_devices: set[torch.device] = set()
        for layer in self._layers.values():
            target = layer.module.weight.device
            active_devices.add(target)
            if layer.sync_device():
                moved = True
            self._ensure_generator(target)

        for name, (param, master) in list(self._small.items()):
            target = param.device
            active_devices.add(target)
            if master.device != target:
                new_master = nn.Parameter(master.detach().to(device=target))
                if master.grad is not None:
                    new_master.grad = master.grad.detach().to(device=target)
                self._small[name] = (param, new_master)
                if self._adam is not None:
                    for group in self._adam.param_groups:
                        params_list = group["params"]
                        for idx, existing in enumerate(params_list):
                            if existing is master:
                                params_list[idx] = new_master
                    if master in self._adam.state:
                        state = self._adam.state.pop(master)
                        for key, val in list(state.items()):
                            if isinstance(val, torch.Tensor) and key != "step" and val.device != target:
                                state[key] = val.to(device=target)
                        self._adam.state[new_master] = state
                moved = True
            self._ensure_generator(target)

        for sketch_map in (self._calib_sketches, self._online_sketches):
            for name, sketch in sketch_map.items():
                layer = self._layers.get(name)
                if layer is not None and sketch.value.device != layer.module.weight.device:
                    sketch.value = sketch.value.to(device=layer.module.weight.device)
                    moved = True

        for stale in list(self._generators.keys()):
            if stale not in active_devices:
                del self._generators[stale]
                moved = True
        return moved

    @property
    def lr(self) -> float:
        return float(self.param_groups[0]["lr"])

    @property
    def layers(self) -> dict[str, _ProjectedLinear]:
        return self._layers

    @property
    def needs_refit(self) -> bool:
        return self.step_number % self.refit_every == 0 and self._refitted_at != self.step_number

    def attach_hooks(self) -> None:
        """Register forward/pre hooks on projected linear and embedding modules (idempotent)."""
        if self._hooks:
            return
        for layer in self._layers.values():
            self._hooks.append(layer.module.register_forward_pre_hook(self._make_pre_hook(layer)))
            self._hooks.append(layer.module.register_forward_hook(self._make_post_hook(layer)))
        for module in self.model.modules():
            if isinstance(module, nn.Embedding):
                self._hooks.append(module.register_forward_hook(self._embedding_anchor_hook))

    def detach_hooks(self) -> None:
        """Remove all registered forward/pre hooks from the model (idempotent)."""
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()

    close = detach_hooks
    remove_hooks = detach_hooks

    def _embedding_anchor_hook(self, _module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
        if (
            self._step_active
            and not self._calibrating
            and torch.is_grad_enabled()
            and isinstance(output, torch.Tensor)
            and output.is_floating_point()
            and not output.requires_grad
        ):
            output.requires_grad_(True)

    def _new_sketch(self, layer: _ProjectedLinear, salt: int) -> _ActivationSketch:
        weight = layer.module.weight
        return _ActivationSketch(
            value=torch.zeros((layer.rank, weight.shape[1]), device=weight.device, dtype=torch.float32),
            seed=(layer.seed + salt) & SEED_MASK,
        )

    def _make_pre_hook(self, layer: _ProjectedLinear) -> Callable[..., Any]:
        def pre_hook(_module: nn.Module, inputs: tuple[Any, ...]) -> Any:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return None
            x = inputs[0]

            # Fast O(1) lazy check in case the model was moved via model.to(device) after init.
            weight_dev = layer.module.weight.device
            if layer.momentum.device != weight_dev or (layer.basis is not None and layer.basis.device != weight_dev):
                layer.sync_device()
                self._ensure_generator(weight_dev)

            # Explicit calibrate() collection phase.
            if self._calibrating:
                if x.numel() > 0:
                    sketch = self._calib_sketches.get(layer.name)
                    if sketch is None:
                        sketch = self._new_sketch(layer, salt=100003 + self.step_number * 97)
                        self._calib_sketches[layer.name] = sketch
                    elif sketch.value.device != weight_dev:
                        sketch.value = sketch.value.to(device=weight_dev)
                    token_cap = max(layer.rank, self.min_sketch_tokens)
                    if sketch.tokens < token_cap:
                        sketch.add(x, max_tokens=token_cap)
                return None

            if not self._step_active or not torch.is_grad_enabled():
                return None

            # Seamless auto-calibration (only during grad-enabled training passes, never during generate()).
            if self.auto_calibrate and x.numel() > 0:
                if layer.basis is None:
                    init_sketch = self._new_sketch(layer, salt=100003 + self.step_number * 97)
                    init_sketch.add(x, max_tokens=max(layer.rank, self.min_sketch_tokens))
                    layer.refit(init_sketch.value, init_sketch.tokens, init_sketch.seed)
                    if self._refitted_at < 0:
                        self._refitted_at = self.step_number
                elif (self.step_number + 1) % self.refit_every == 0:
                    sketch = self._online_sketches.get(layer.name)
                    if sketch is None:
                        sketch = self._new_sketch(layer, salt=200003 + (self.step_number + 1) * 97)
                        self._online_sketches[layer.name] = sketch
                    elif sketch.value.device != weight_dev:
                        sketch.value = sketch.value.to(device=weight_dev)
                    token_cap = max(layer.rank, self.min_sketch_tokens)
                    if sketch.tokens < token_cap:
                        sketch.add(x, max_tokens=token_cap)

            # Anchor autograd through frozen BF16 linear weights if input has requires_grad=False.
            if x.is_floating_point() and not x.requires_grad:
                return (x.detach().requires_grad_(True), *inputs[1:])
            return None

        return pre_hook

    def _make_post_hook(self, layer: _ProjectedLinear) -> Callable[..., Any]:
        def post_hook(_module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            if self._calibrating or not self._step_active or not torch.is_grad_enabled():
                return
            if not inputs or not isinstance(inputs[0], torch.Tensor) or not isinstance(output, torch.Tensor):
                return
            if not output.requires_grad or output.numel() == 0 or inputs[0].numel() == 0:
                return
            if layer.basis is None:
                raise RuntimeError(
                    f"ActGRA basis for '{layer.name}' is uninitialized. "
                    "Call calibrate() before begin_step(), or enable auto_calibrate=True."
                )

            with torch.no_grad():
                x = inputs[0].detach()
                x_flat = x.reshape(-1, x.shape[-1])
                basis_t = layer.basis.to(device=x.device, dtype=x.dtype).T
                x_projected = x_flat @ basis_t

            def accumulate(output_gradient: torch.Tensor) -> None:
                with torch.no_grad():
                    grad = output_gradient.reshape(-1, output_gradient.shape[-1])
                    if grad.numel() == 0:
                        return
                    sketched = grad.T @ x_projected.to(device=grad.device, dtype=grad.dtype)
                    if layer.gradient is None:
                        layer.gradient = sketched.float()
                    else:
                        layer.gradient.add_(sketched.float())

            output.register_hook(accumulate)

        return post_hook

    def _apply_refit_sketches(self, sketches: dict[str, _ActivationSketch]) -> dict[str, Any]:
        self.sync_devices()
        counts = {
            "halko_qr": 0,
            "low_token_svd_complete": 0,
            "cold_keep_previous": 0,
            "cold_random_orthonormal": 0,
        }
        low_token_layers: list[str] = []
        cold_layers: list[str] = []
        for name, layer in self._layers.items():
            sketch = sketches.pop(name, None)
            if sketch is None or sketch.tokens == 0:
                mode = layer.refit(None, 0, (layer.seed + 100003) & SEED_MASK)
                cold_layers.append(name)
            else:
                mode = layer.refit(sketch.value, sketch.tokens, sketch.seed)
                if mode == "low_token_svd_complete":
                    low_token_layers.append(name)
            counts[mode] = counts.get(mode, 0) + 1
        stats = {
            "step": self.step_number,
            "modes": counts,
            "low_token_layers": low_token_layers,
            "cold_layers": cold_layers,
        }
        self.last_calibration_stats = stats
        return stats

    @contextmanager
    def calibrate(self) -> Iterator[None]:
        """Run representative forward passes under torch.no_grad() to fit all activation bases.

        Handles sparse MoE experts gracefully: experts with 0 < tokens < rank use SVD subspace
        completion, and cold experts with 0 tokens keep their previous basis (or initialize a
        deterministic orthonormal basis on step 0) rather than crashing.
        """
        if self._calibrating:
            raise RuntimeError("ActGRAOptimizer.calibrate() cannot be re-entered while already calibrating")
        self.sync_devices()
        prev_active = self._step_active
        self._step_active = False
        self._calibrating = True
        self._calib_sketches.clear()
        try:
            with torch.no_grad():
                yield
        finally:
            self._calibrating = False
            self._step_active = prev_active

        self._apply_refit_sketches(self._calib_sketches)
        self._calib_sketches.clear()
        self._online_sketches.clear()
        self._refitted_at = self.step_number

    def begin_step(self) -> None:
        """Explicitly start a gradient accumulation step (used with auto_calibrate=False)."""
        if self._calibrating:
            raise RuntimeError("Finish calibrate() before calling begin_step()")
        if not self.auto_calibrate and self.needs_refit:
            raise RuntimeError("ActGRAOptimizer requires calibrate() before beginning a scheduled refit step")
        self.zero_grad(set_to_none=True)
        self._step_active = True

    def zero_grad(self, set_to_none: bool = True) -> None:
        for layer in self._layers.values():
            layer.gradient = None
        for param, _ in self._small.values():
            if set_to_none:
                param.grad = None
            elif param.grad is not None:
                param.grad.zero_()
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> Any:
        """Clip projected + small gradients globally, apply Adam + BF16 remainder updates, and refit if due."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if not self._step_active:
            raise RuntimeError("Call begin_step() before step() when auto_calibrate=False")

        self.sync_devices()

        squares: dict[torch.device, torch.Tensor] = {
            dev: torch.zeros((), device=dev, dtype=torch.float32) for dev in self._generators
        }
        active_projected = 0
        skipped_projected = 0
        for layer in self._layers.values():
            grad = layer.gradient
            if grad is None:
                if not self.allow_missing_grads and not layer.is_expert:
                    raise RuntimeError(f"Missing ActGRA backward gradient for dense layer '{layer.name}'")
                skipped_projected += 1
                continue
            active_projected += 1
            if grad.device not in squares:
                squares[grad.device] = torch.zeros((), device=grad.device, dtype=torch.float32)
            squares[grad.device].add_(grad.square().sum())

        for param, _ in self._small.values():
            if param.grad is not None:
                if param.device not in squares:
                    squares[param.device] = torch.zeros((), device=param.device, dtype=torch.float32)
                squares[param.device].add_(param.grad.float().square().sum())

        norm = math.sqrt(sum(float(total) for total in squares.values()))
        if not math.isfinite(norm):
            self.zero_grad(set_to_none=True)
            raise FloatingPointError(f"ActGRA gradient norm is nonfinite: {norm}")

        clip = min(1.0, self.max_grad_norm / max(norm, 1e-12)) if self.max_grad_norm > 0.0 else 1.0
        lr = self.lr

        updated_layers = 0
        for layer in self._layers.values():
            if layer.apply(clip, lr, self._generators[layer.module.weight.device]):
                updated_layers += 1

        if self._adam is not None:
            for group in self._adam.param_groups:
                group["lr"] = lr
            any_small_grad = False
            for param, master in self._small.values():
                if param.grad is not None:
                    master.grad = param.grad.float().mul_(clip)
                    param.grad = None
                    any_small_grad = True
                else:
                    master.grad = None
            if any_small_grad:
                self._adam.step()
                for param, master in self._small.values():
                    param.copy_(master)
                self._adam.zero_grad(set_to_none=True)

        self.step_number += 1
        self.last_grad_norm = norm
        self.last_step_stats = {
            "step": self.step_number,
            "grad_norm": norm,
            "clip": clip,
            "lr": lr,
            "updated_projected_layers": updated_layers,
            "skipped_projected_layers": skipped_projected,
        }

        # Scheduled online basis refit for auto_calibrate mode (applied after update, ready for next step).
        if (
            self.auto_calibrate
            and self.step_number % self.refit_every == 0
            and self._refitted_at != self.step_number
            and self._online_sketches
        ):
            self._apply_refit_sketches(self._online_sketches)
            self._online_sketches.clear()
            self._refitted_at = self.step_number

        if not self.auto_calibrate:
            self._step_active = False

        return loss if closure is not None else norm

    def memory_summary(self) -> dict[str, Any]:
        """Return exact persistent byte accounting for weights, remainders, bases, and optimizer state."""
        projected_params = 0
        weight_bytes = 0
        remainder_bytes = 0
        basis_bytes = 0
        momentum_bytes = 0
        variance_bytes = 0
        dense_layers = 0
        expert_layers = 0

        for layer in self._layers.values():
            w = layer.module.weight
            projected_params += w.numel()
            weight_bytes += w.numel() * w.element_size()
            remainder_bytes += layer.remainder.nbytes
            if layer.basis is not None:
                basis_bytes += layer.basis.numel() * layer.basis.element_size()
            else:
                basis_bytes += layer.rank * w.shape[1] * 2
            momentum_bytes += layer.momentum.numel() * layer.momentum.element_size()
            variance_bytes += layer.variance.numel() * layer.variance.element_size()
            if layer.is_expert:
                expert_layers += 1
            else:
                dense_layers += 1

        small_params = sum(p.numel() for p, _ in self._small.values())
        # Small params hold BF16/FP32 weight + FP32 master + 2 FP32 Adam moments.
        small_state_bytes = small_params * 12

        total_actgra_bytes = (
            weight_bytes + remainder_bytes + basis_bytes + momentum_bytes + variance_bytes + small_state_bytes
        )
        # Standard BF16 policy + FP32 master + FP32 grad + FP32 m + FP32 v = 18 B/param (or 16 B/param optimizer+master).
        dense_fp32_adamw_bytes = (projected_params + small_params) * 16

        return {
            "projected_layers": len(self._layers),
            "dense_layers": dense_layers,
            "expert_layers": expert_layers,
            "projected_params": projected_params,
            "small_params": small_params,
            "remainder_bits": self.remainder_bits,
            "weight_bytes": weight_bytes,
            "remainder_bytes": remainder_bytes,
            "remainder_bytes_per_param": remainder_bytes / max(1, projected_params),
            "weight_plus_remainder_bytes_per_param": (weight_bytes + remainder_bytes) / max(1, projected_params),
            "basis_bytes": basis_bytes,
            "momentum_bytes": momentum_bytes,
            "variance_bytes": variance_bytes,
            "small_state_bytes": small_state_bytes,
            "total_persistent_bytes": total_actgra_bytes,
            "total_bytes_per_projected_param": total_actgra_bytes / max(1, projected_params),
            "dense_fp32_adamw_baseline_bytes": dense_fp32_adamw_bytes,
            "memory_reduction_pct": (
                100.0 * (1.0 - total_actgra_bytes / dense_fp32_adamw_bytes)
                if dense_fp32_adamw_bytes > 0
                else 0.0
            ),
        }

    def state_dict(self) -> dict[str, Any]:
        if self._calibrating:
            raise RuntimeError("Cannot save ActGRAOptimizer state_dict during calibrate()")
        base_sd = super().state_dict()
        return {
            "version": 1,
            "step": self.step_number,
            "refitted_at": self._refitted_at,
            "settings": (
                self.dense_rank,
                self.expert_rank,
                self.refit_every,
                self.min_sketch_tokens,
                self.remainder_bits,
                self.max_grad_norm,
            ),
            "param_groups": base_sd["param_groups"],
            "projected": {
                name: {
                    "basis": None if layer.basis is None else layer.basis.detach().cpu(),
                    "momentum": layer.momentum.detach().cpu(),
                    "variance": layer.variance.detach().cpu(),
                    "remainder": layer.remainder.counts.detach().cpu(),
                    "seed": layer.seed,
                    "local_step": layer.local_step,
                    "last_refit_mode": layer.last_refit_mode,
                    "last_refit_tokens": layer.last_refit_tokens,
                }
                for name, layer in self._layers.items()
            },
            "masters": {name: master.detach().cpu() for name, (_, master) in self._small.items()},
            "adam": self._adam.state_dict() if self._adam is not None else None,
            "rounding_rng": [gen.get_state().cpu() for gen in self._generators.values()],
        }

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self._calibrating:
            raise RuntimeError("Cannot load ActGRAOptimizer state_dict during calibrate()")
        expected_settings = (
            self.dense_rank,
            self.expert_rank,
            self.refit_every,
            self.min_sketch_tokens,
            self.remainder_bits,
            self.max_grad_norm,
        )
        if (
            state_dict.get("version") != 1
            or tuple(state_dict.get("settings", ())) != expected_settings
            or set(state_dict.get("projected", {}).keys()) != set(self._layers.keys())
            or set(state_dict.get("masters", {}).keys()) != set(self._small.keys())
            or len(state_dict.get("rounding_rng", [])) != len(self._generators)
        ):
            raise ValueError("ActGRAOptimizer state_dict has incompatible model, settings, or device count")

        for name, layer in self._layers.items():
            saved = state_dict["projected"][name]
            device = layer.module.weight.device
            basis = saved["basis"]
            layer.basis = None if basis is None else basis.to(device=device, dtype=torch.bfloat16)
            layer.momentum.copy_(saved["momentum"].to(device=device))
            layer.variance.copy_(saved["variance"].to(device=device))
            layer.remainder.counts.copy_(saved["remainder"].to(device=device))
            layer.seed = int(saved["seed"])
            layer.local_step = int(saved["local_step"])
            layer.last_refit_mode = str(saved.get("last_refit_mode", "restored"))
            layer.last_refit_tokens = int(saved.get("last_refit_tokens", 0))
            layer.gradient = None

        for name, (param, master) in self._small.items():
            master.copy_(state_dict["masters"][name].to(device=master.device))
            param.copy_(master)

        if self._adam is not None and state_dict.get("adam") is not None:
            self._adam.load_state_dict(state_dict["adam"])

        for gen, saved_rng in zip(self._generators.values(), state_dict["rounding_rng"], strict=True):
            gen.set_state(saved_rng.cpu())

        if "param_groups" in state_dict and len(state_dict["param_groups"]) == len(self.param_groups):
            for dst, src in zip(self.param_groups, state_dict["param_groups"], strict=True):
                for k, v in src.items():
                    if k != "params":
                        dst[k] = v

        self.step_number = int(state_dict["step"])
        self._refitted_at = int(state_dict["refitted_at"])
        self._online_sketches.clear()


__all__ = [
    "ActGRAOptimizer",
    "DEFAULT_BETAS",
    "DEFAULT_EPS",
    "DEFAULT_EXCLUDE_PATTERN",
    "DEFAULT_EXPERT_PATTERN",
    "DEFAULT_ROUTER_PATTERN",
    "QuantizedRemainderBF16",
    "bf16_half_ulp",
    "bf16_ulp",
    "compute_subspace_retention",
]
