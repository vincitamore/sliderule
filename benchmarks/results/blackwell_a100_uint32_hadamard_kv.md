# Blackwell (`sm_120`) & A100 (`sm_80`) Vectorized `uint32` Split-K Hadamard-K4/V4 FlashDecode

Live GPU timings and numerical parity for [`sliderule/kernels/uint32_hadamard_kv.py`](../../sliderule/kernels/uint32_hadamard_kv.py) (`Hq=24, Hkv=4, D=256`, `128K` footprint **`2.42 GB`** across 16 full-attention layers, `3.56x` compression vs BF16).

Packing 8 symmetric 4-bit nibbles per 32-bit word cuts memory loads `4.0x` (`16.0x` under 128-bit vector loads) and total unpack ops `9.0x` (`1.208B -> 134.2M` at `128K`). Eliminating 3D `[BLOCK_N, N_WORDS, 8]` register spills via 2D 8-lane unrolling (`unrolled`) with per-group FP16 scale factored outside the inner dot product breaks straight through the `1.71 GB/s` scalar ALU ceiling.

## 1. `128K` (`131,072`) Headline Speedup vs Scalar Baselines

| GPU & Kernel (`unrolled`, `128K`, `151.02 MB/L`) | `H_32` | 1L Median | 16L Total | Eff. BW | vs Scalar Triton (`88.32 ms`) | vs Upstream CUDA (`112.74 ms`) |
|---|---|---:|---:|---:|---:|---:|
| **RTX PRO 6000 Blackwell (`sm_120`)** | off | **0.5899 ms** | **9.439 ms** | **256.00 GB/s** | **149.72x** | **191.11x** |
| **RTX PRO 6000 Blackwell (`sm_120`)** | on | **0.6220 ms** | **9.952 ms** | **242.80 GB/s** | **142.00x** | **181.26x** |
| **NVIDIA A100-SXM4-80GB (`sm_80`)** | off | **1.4408 ms** | **23.052 ms** | **104.82 GB/s** | **61.30x** | **78.25x** |
| **NVIDIA A100-SXM4-80GB (`sm_80`)** | on | **1.5534 ms** | **24.855 ms** | **97.22 GB/s** | **56.86x** | **72.58x** |

## 2. Full Depth Sweep (`8K` to `128K`, `unrolled` Kernel)

| Seq Len | Blackwell `H_32` off (1L / 16L / BW) | Blackwell `H_32` on (1L / 16L / BW) | A100 `H_32` off (1L / 16L / BW) | A100 `H_32` on (1L / 16L / BW) |
|---:|---:|---:|---:|---:|
| `8,192` | `0.0838 ms` / `1.341 ms` / `112.85 GB/s` | `0.2116 ms` / `3.386 ms` / `44.71 GB/s` | `0.2109 ms` / `3.375 ms` / `44.86 GB/s` | `0.3645 ms` / `5.833 ms` / `25.96 GB/s` |
| `32,768` | `0.1802 ms` / `2.883 ms` / `209.63 GB/s` | `0.2099 ms` / `3.359 ms` / `179.94 GB/s` | `0.5294 ms` / `8.471 ms` / `71.35 GB/s` | `0.6441 ms` / `10.306 ms` / `58.65 GB/s` |
| `65,536` | `0.3047 ms` / `4.876 ms` / `247.82 GB/s` | `0.3357 ms` / `5.371 ms` / `224.96 GB/s` | `0.7782 ms` / `12.452 ms` / `97.04 GB/s` | `0.8981 ms` / `14.369 ms` / `84.10 GB/s` |
| **`131,072`** | **`0.5899 ms`** / **`9.439 ms`** / **`256.00 GB/s`** | **`0.6220 ms`** / **`9.952 ms`** / **`242.80 GB/s`** | **`1.4408 ms`** / **`23.052 ms`** / **`104.82 GB/s`** | **`1.5534 ms`** / **`24.855 ms`** / **`97.22 GB/s`** |

## 3. Kernel Architecture Ablation at `128K` (`H_32` off)

| Variant | Blackwell `sm_120` (1L / BW) | A100 `sm_80` (1L / BW) | Engineering Diagnosis |
|---|---:|---:|---|
| **`unrolled` (2D 8-lane, zero `tl.reshape`)** | **`0.5899 ms` (`256.0 GB/s`)** | **`1.4408 ms` (`104.82 GB/s`)** | **Fastest**: `8x` smaller live register tile, zero spills, zero `tl.dot` FP32 emulation |
| `3d_tensor_unpack` (`[BLOCK_N, N_WORDS, 8]`) | `1.0343 ms` (`146.01 GB/s`) | `2.4750 ms` (`61.02 GB/s`) | 3D register pressure spills to local memory (`1.72x-1.75x` slower) |
| `gqa_shared` (`tl.dot(..., input_precision="ieee")`) | `1.1996 ms` (`125.89 GB/s`) | `2.7310 ms` (`55.30 GB/s`) | Exact IEEE FP32 `tl.dot` bypasses tensor cores (`1.90x-2.03x` slower) |

## 4. Non-Multiple Parity & `H_32` Channel-Outlier Accuracy

- **Non-multiple numerical parity (`131`, `4097`, `65537` x `H_32` off/on x 3 variants):** **`18/18` passed** on Blackwell (`max_abs_diff <= 6e-7`) and **`18/18` passed** on A100 (`max_abs_diff <= 5e-7`) against chunked FP32 online-softmax reference.
- **Channel-outlier KV quantization accuracy (`2,048` tokens, `+10.0` key / `+4.0` value outlier channels):** Orthogonal `H_32` rotation cuts relative L2 quantization error **`2.63x`** on Blackwell (`0.005454 -> 0.002074`, cosine `0.999985 -> 0.999998`) and **`2.73x`** on A100 (`0.005382 -> 0.001971`, cosine `0.999985 -> 0.999998`) while adding only `~5%-8%` latency at `128K`.
