# A100-SXM4-80GB Triton Split-K Quantized KV FlashDecode & `6-bit + CSR` Walsh-Hadamard `BW16` Findings

## 1. Triton Split-K Quantized KV (`K4/V4`) FlashDecode (`Hq=24, Hkv=4, D=256`)

Live A100-SXM4-80GB timings comparing Triton Split-K (`auto_splits=16..64`), unsplit Triton (`num_splits=1`), and upstream single-group CUDA (`glc_kv_cache.cu`, `<<<24, 256>>>`) against an exact FP32 reference:

| Seq Len | 1-Layer KV (MB) | Splits | Triton Split-K (1L / 16L) | Triton Unsplit (1L) | Upstream CUDA (1L / 16L) | Speedup vs Unsplit | Speedup vs CUDA | Max FP32 Err | Eff. BW |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `8K` | 9.01 | 16 | 5.44 ms / 87.0 ms | 17.64 ms | 4.22 ms / 67.6 ms | `3.24x` | `0.78x` | `0.0` | 1.74 GB/s |
| `32K` | 36.01 | 64 | 22.13 ms / 354.1 ms | 71.93 ms | 27.64 ms / 442.3 ms | `3.25x` | `1.25x` | `0.0` | 1.71 GB/s |
| `64K` | 72.01 | 64 | 44.19 ms / 707.0 ms | 144.02 ms | 57.34 ms / 917.4 ms | `3.26x` | `1.30x` | `4e-6` | 1.71 GB/s |
| `128K` | 144.01 | 64 | **88.32 ms** / **1,413.2 ms** | 288.11 ms | 112.74 ms / 1,803.9 ms | **`3.26x`** | **`1.28x`** | **`0.0`** | **1.71 GB/s** |

**Honest ALU/unpack bandwidth diagnosis:** Split-K parallelism lifts SM occupancy by `3.26x` over unsplit Triton and beats single-group CUDA by `1.28x` at `128K` with `0.0` FP32 max error. However, effective memory bandwidth plateaus at **`1.71 GB/s`** (`<0.1%` of A100 HBM bandwidth) on both scalar-unpack kernels because bit/byte-serial nibble unpacking inside the inner attention loop saturates integer ALU issue slots. Reaching the HBM roofline requires replacing scalar byte unpacking with a **vectorized `uint32` 8-nibble unpack** kernel.

## 2. Full 400-Tensor Empirical `BW16` Inspection (`24.33B` Weights, `400/400` SHA-256 Verified)

Inspecting every `BW16` lattice tensor in `Selenite-Qwen3.8-27B-Facet` (`z_codes`: `min=-96`, `max=+106`, `189` unique symbols, `std=8.694`, Shannon entropy `5.1588 bpw`) shows that **`6-bit + CSR` eliminates serial Huffman decoding while fitting cleanly inside `32 GB` VRAM + `128K` K4/V4 KV**:

| Packing Format | Signed Range | In-Range Coverage | Outliers | BW16 VRAM | Text-Only Total | Full Multimodal | Fits 32 GB + 128K KV |
|---|---|---:|---:|---:|---:|---:|---|
| `4-bit + CSR` | `[-7, +7]` | 63.72% | 36.28% | 40.35 GB | 45.49 GB | 46.41 GB | no |
| `5-bit + CSR` | `[-15, +15]` | 92.49% | 7.51% | 22.40 GB | 27.54 GB | 28.46 GB | yes |
| **`6-bit + CSR`** | **`[-31, +31]`** | **`99.83%`** (`99.827%`) | **`0.173%`** | **20.08 GB** | **25.22 GB** | **26.14 GB** | **YES** |
| `7-bit + CSR` | `[-63, +63]` | 100.00% | 0.0001% | 23.00 GB | 28.13 GB | 29.06 GB | yes |
| `int8` (upstream unpacked) | `[-128, +127]` | 100.00% | 0.00% | 27.37 GB | 32.51 GB | 33.43 GB | no (overflows 32 GB) |

## 3. Live A100 `6-bit + CSR` Walsh-Hadamard `BW16` GEMV vs `cuBLAS BF16`

Using the exact scale-outside-Hadamard reconstruction `(H_w @ lat @ H_w) * scales_f16 * s_out * s_in / gsr_diag` (preventing 64-row cross-row scale smearing and cutting `v_proj` max reconstruction error `3.75x`):

| Layer-15 Real Tensor | Shape | Outliers | BF16 Size | `6-bit + CSR` Compact / Actual | `6-bit + CSR` GEMV (e2e w/ Walsh) | `cuBLAS BF16` GEMV | Cosine vs BF16 |
|---|---|---:|---:|---:|---:|---:|---:|
| `self_attn.v_proj` | `1024 x 5120` | 2.34% | 10.0 MB | 4.46 / 5.16 MB | 42.1 us (210.9 us, 128.5 GB/s) | 18.2 us (577.1 GB/s) | **0.999993** |
| `mlp.gate_proj` | `17408 x 5120` | 0.00% | 170.0 MB | 69.79 / 71.79 MB | 420.3 us (462.2 us, 179.1 GB/s) | 119.1 us (1,496.5 GB/s) | **0.999992** |
| `mlp.down_proj` | `5120 x 17408` | 0.008% | 170.0 MB | 69.77 / 71.79 MB | 431.9 us (474.7 us, 174.3 GB/s) | 112.4 us (1,585.9 GB/s) | **0.999993** |

## 4. Real End-to-End Exact Full-Vocab Forward KL (`Qwen/Qwen3.8-27B BF16` vs Decoded `BW16`)

Measured over `32` prompts (`1,348` tokens, `512` full `248,320`-vocab distributions) after fixing `scales_f16` outside row-`H_w` and canonical multi-dimensional `conv1d` shapes:

| Category | Distributions | Mean Forward KL | Median KL | Top-1 Agreement | Base PPL | Decoded PPL | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `general` prose | 192 | **0.0230** | 0.0103 | 92.71% | 5.58 | 5.76 | `+3.1%` PPL |
| `code` | 160 | **0.0292** | 0.0185 | 90.00% | 13.52 | 14.27 | `+5.6%` PPL |
| `rare_domain_identifiers` | 160 | **0.0794** | 0.0457 | 85.00% | 43.44 | 46.23 | **`3.45x` general KL** |
| **Overall** | **512** | **0.0426** | **0.0214** | **89.45%** | **15.47** | **16.25** | `logprob cos = 0.999902` (`+5.03%` PPL) |

Honest verdict: `Selenite-Qwen3.8-27B-Facet` is a strong `~5.5 bpw` quantization (`KL=0.023` on general prose), not literally lossless in logit space; rare domain identifiers (IPs, hostnames, CLI flags) experience a `3.45x` KL amplification over general text, motivating domain-weighted block-scale KL tuning.
