# SlideRule

Systems engineering tools, portable Triton kernels, symbolic-decoding primitives, low-memory RLVR training, and looped-MoE quantization for maximizing local LLM speed and context headroom on a single 32 GB GPU.

SlideRule is the neural-systems counterpart to our companion gradient-free discrete sequence engine ([`abacus`](https://github.com/vincitamore/abacus)). Where [`abacus`](https://github.com/vincitamore/abacus) builds language models strictly from counts and discrete search, SlideRule measures and eliminates the real bottlenecks of serving, grounding, quantizing, and adapting 7B-35B local neural models inside a 32 GB VRAM envelope (RTX 5090, Radeon AI PRO R9700, RTX PRO 6000 under a 32 GB cap).

Every number reported below is reproduced from saved benchmark runs under [`benchmarks/results/`](benchmarks/results/).

## Architecture

SlideRule is organized into five self-contained subsystems:

```text
sliderule/
  bench/
    engines.py                  # 0K-128K depth, prefix cache, bs=1/4/8, 32 GB cap, Multi-LoRA, DSpark, Suffix, XGrammar CLI
  kernels/
    triton_symbolic_residual.py # Portable CUDA/ROCm fused Triton + torch.compile SymbolicResidualLayer + --bench CLI
  symbolic/
    simplex_gate.py             # SymbolicSuffixIndex, InDocSuffixCopier, convex SimplexLogitMixer, CPU speculative drafter
    typed_memory.py             # TypedEntityMemoryLayer (<10 ms zero-retrain hot_reload_table) & StreamingStateAtoms
    inline_probes.py            # Collision-safe [[probe:...]]> streaming InlineProbeSession & EBNF/JSON/Suffix compiler
  optim/
    actgra.py                   # Pure-PyTorch CUDA/ROCm ActGRA optimizer + packed 4-bit BF16 stochastic-rounding remainder
  quant/
    looped_sensitivity.py       # 3-pass looped-MoE sensitivity profiler, (K+1)-bucket KL, & Pareto-hull MCKP allocator
```

## Quickstart

```bash
# Editable install (core numpy + stdlib bench/symbolic stack)
pip install -e .

# Optional PyTorch / Triton extras for kernels, ActGRA, and quantization simulation
pip install -e ".[torch]"
pip install -e ".[triton]"

# Run the full offline unit test + public firewall audit suite
python -m unittest discover -s tests -v
```

### Common CLI Workflows

```bash
# 1. Benchmark a live OpenAI-compatible vLLM / SGLang / llama.cpp endpoint (0K-128K + prefix cache + concurrency)
sliderule-bench \
  --url http://127.0.0.1:8080 \
  --label vllm_qwen36_35b_32gb \
  --depths 0K,8K,32K,64K,128K \
  --batch-sizes 1,4,8 \
  --probe-grammar \
  --probe-speculative suffix \
  --out run.json \
  --md-out run.md

# 2. Compare multiple engine JSON reports against a baseline
sliderule-bench --compare llamacpp_base.json vllm_dspark.json vllm_qwen36.json --md-out compare.md --json-out compare.json

# 3. Benchmark portable fused Triton vs torch.compile vs eager SymbolicResidualLayer
sliderule-triton-bench --bench --configs B_Small_16K,B_Large_131K

# 4. Solve a 32 GB looped-MoE mixed-precision GGUF allocation at 3.8 bpw
sliderule-quant --target-bpw 3.8 --mock-sensitivity --print-table
```

## Verified Hardware Results

### 1. RTX PRO 6000 Blackwell (`sm_120`, 96 GB) Engine & 32 GB Cap Shootout (`0K-128K`)

Full data: [`benchmarks/results/blackwell_rtx_pro_6000_engine_shootout.md`](benchmarks/results/blackwell_rtx_pro_6000_engine_shootout.md) and [`blackwell_rtx_pro_6000_engine_shootout.json`](benchmarks/results/blackwell_rtx_pro_6000_engine_shootout.json).

#### Single-Stream (`bs=1`) Depth Sweep & Concurrency Scaling (`bs=4/8`)

| Engine / Model | 0K (tok/s) | 8K (tok/s) | 32K (tok/s) | 64K (tok/s) | 128K (tok/s) | 0K bs=4 / bs=8 agg | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp sm_120a` Inkling-2-Mini NVFP4 | 117.7 (1.75x) | 113.5 (8.67x) | 106.6 (28.76x) | 97.9 (63.12x) | n/a | 287.1 / n/a | 21.3 GiB |
| `llama.cpp` Inkling-2-Mini + DSpark Q8_0 | 81.1 | 91.3 | 72.5 | 66.8 | n/a | spec 118.5 (67.1% acc) | 23.4 GiB |
| `vLLM 0.35.0` Inkling-2-Mini NVFP4 (base) | 160.9 (32.0x) | 152.2 (6.57x) | 135.7 (2.52x) | 118.8 (8.79x) | 95.8 | 306.6 / 264.9 | 93.3 GiB |
| `vLLM 0.35.0` Inkling-2-Mini + **DSpark (`k=7`)** | **325.8** (2.77x) | **311.9** | **264.9** (17.7x) | **246.5** (**27.6x**) | **176.0** | **426.5** / 149.9 (spec **418.1**) | 86.6 GiB |
| `vLLM 0.35.0` Inkling-2-Mini + **SuffixDecoding** | 194.1 | 205.4 | **288.1** (17.8x) | n/a | n/a | 212.0 / n/a | 85.8 GiB |
| `vLLM 0.35.0` **Qwen3.6-35B-A3B-NVFP4** | 268.6 | 256.7 | 218.2 | 186.6 (26.7x) | 143.1 (37.2x) | **667.0 / 1,161.4** | 91.7 GiB |
| `vLLM 0.35.0` **Qwen3.8-27B-NVFP4** | 63.1 | 62.8 | 59.4 (21.0x) | 55.3 (44.7x) | 48.8 (**121.8x**) | 220.6 / 433.0 | 92.3 GiB |

Notes:
- Prefix-cache speedups (`cold_ttft / warm_ttft`) are shown in parentheses. At 128K, `Qwen3.8-27B-NVFP4` cold prefill drops from `56.74 s` to `465.9 ms` (`121.8x`), and `Inkling-2-Mini + DSpark` at 64K drops from `6,540 ms` to `236.7 ms` (`27.6x`).
- `vLLM + DSpark (k=7)` delivers `2.77x` higher 0K decode than `llama.cpp sm_120a` (`325.8` vs `117.7 tok/s`) and `1.84x` over vLLM base at 128K (`176.0` vs `95.8 tok/s`).
- **Live Multi-LoRA Hot-Swap (`vLLM` Punica, `35 MB` attention-only adapters):** interleaving `base` (`153.8 tok/s`) and 3 domain adapters (`124.3 tok/s` each) produced **`-5.7 ms` mean swap overhead** (zero stall), **`100%` domain parity**, and `396.5 tok/s` aggregate at `bs=4`.

#### 32 GB VRAM Cap Verification (`--gpu-memory-utilization 0.33 --kv-cache-dtype fp8 --max-num-seqs 8`)

vLLM's default `--max-num-seqs 1024` reserves 1,024 hybrid/Mamba state slots, exhausting 32 GB before KV allocation. Pinning `--max-num-seqs 8` with FP8 KV unlocks full long-context serving inside 32 GB with zero decode slowdown:

| Model | Engine | Peak VRAM | FP8 KV Capacity | 0K | 8K | 32K | 64K |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.6-35B-A3B-NVFP4` | vLLM 0.35.0 | 32,287 MiB | **716,578 tok** | 268.7 | 267.7 | 247.8 | 227.4 (15.5x) |
| `Qwen3.8-27B-NVFP4` | vLLM 0.35.0 | 32,315 MiB | **186,185 tok** | 63.3 | 62.3 | 59.5 | 55.5 (45.9x) |

#### Honest Upstream Engineering Findings

1. **vLLM 0.35.0 Inkling-2-Mini 32 GB KV-padding regression (`350%` waste):** Even with `--max-num-seqs 8` and FP8 KV, vLLM 0.35.0's 48-layer looped KV group padding demands `13.96 GiB` minimum KV for 40K context, capping the `11.07 GiB` available KV inside 32 GB (`18.24 GiB` weights) to just `13,408` tokens. By contrast, `llama.cpp` holds a full `64K` context inside `20.8 GiB` (`21,281 MiB`).
2. **SGLang PR `#51926` `sm_120` FA4 graph capture hang:** Weights load cleanly in `2.10 s` (`17.87 GB`) and `SWAKVPool` allocates efficiently (`58.12 GB` -> `1.27M` full + `126.8K` SWA tokens), but `--attention-backend triton` raises `AssertionError: Inkling2 requires FA4 attention` while `--attention-backend fa4` hangs `>240 s` during the first `bs=8` decode CUDA graph capture (FA4 CuTe-DSL targets datacenter `sm_100` `tcgen05`/TMEM rather than workstation `sm_120`).
3. **`GeoRefine / Selenite` `.glcu` empirical kernel audit (`Selenite-Qwen3.8-27B-Facet`):** Full data in [`benchmarks/results/blackwell_selenite_glcu_audit.json`](benchmarks/results/blackwell_selenite_glcu_audit.json).
   - Upstream CUDA build fails (`glc_kv_cache.cu:192,235` reference undefined `GLC_UNI_ERR_INTERNAL`, requiring `-DGLC_UNI_ERR_INTERNAL=-6`), and `glc_serve` has no `.glcu` serving wire-up.
   - The `20.944 GB` on-disk archive inflates raw language and vision weights in VRAM so fast unpacked int8 `bw16_gsr64` requires **`33.43 GB` VRAM** (`32.51 GB` text-only, overflowing 32 GB).
   - Huffman-packed `bw16_huff_splitk` fits 32 GB (`18.5-23.0 GB`) but ceilings at **`5.4 tok/s`** (`182.2 ms` across 400 matrices + `1.70 ms` `lm_head`; `M=128` tiled prefill is `87.6x` slower than cuBLAS BF16).
   - `glc_kv_cache` K4/V4 achieves `3.56x` compression (`0.990` cosine vs FP32; K4/V2 degrades to `0.808`), but single-block-per-head GQA latency stalls to `188.2 ms` at 32K (`<5.3 tok/s`), `376.3 ms` at 64K (`<2.7 tok/s`), and `1,216.0 ms` at 128K (**`<0.82 tok/s`**, `60x` slower than live vLLM `48.8 tok/s`).

---

### 2. Portable Fused Triton `SymbolicResidualLayer` (`sm_120` & `A100-80GB`)

Full data: [`benchmarks/results/blackwell_triton_symbolic_residual.json`](benchmarks/results/blackwell_triton_symbolic_residual.json) and [`a100_symbolic_residual_autograd.json`](benchmarks/results/a100_symbolic_residual_autograd.json).

Written in pure Triton (no CUDA-only PTX or `libdevice` assembly, portable across NVIDIA CUDA and AMD ROCm `gfx1201`/`gfx942`) with bit-exact overflow-free `mod 2^31 - 1` causal multi-head N-gram hashing, RMSNorm, pass-aware zero-initialized residual gates (`d_model=2304`, `num_passes=3`), and hot-swappable typed adapter projections.

| Config | Mode | Dtype | Step-0 Diff | Eager 3-Pass | `torch.compile` 3-Pass | Fused Triton + CG 3-Pass | Per-Pass (CG) | Speedup vs Eager |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `B_Small_16K` | `prefill_2048` | BF16 | `0.0` | 2.878 ms | 0.435 ms | **0.146 ms** | **0.049 ms** | **19.73x** |
| `B_Large_131K` | `prefill_2048` | BF16 | `0.0` | 2.869 ms | 0.442 ms | **0.146 ms** | **0.049 ms** | **19.66x** |
| `B_Small_16K` | `decode_1tok` | BF16 | `0.0` | 2.753 ms | 0.391 ms | **0.168 ms** | **0.057 ms** | **16.42x** |
| `B_Large_131K` | `decode_1tok` | BF16 | `0.0` | 2.799 ms | 0.390 ms | **0.167 ms** | **0.057 ms** | **16.72x** |
| `B_Large_131K` | `decode_1tok` | FP32 | `0.0` | 2.661 ms | 0.389 ms | **0.234 ms** | **0.080 ms** | **11.39x** |

- **Exact `0.0` step-0 identity** across all 8 cells (`FP32` max abs diff vs eager: `2.38e-7` to `4.77e-7`).
- **`O(1)` table-size scaling:** `B_Small_16K` (`0.05733 ms/pass`) == `B_Large_131K` (`0.05734 ms/pass`) on decode, and `0.04941` == `0.04924 ms/pass` on prefill.
- **Autograd & checkpoint verification (`A100-SXM4-80GB`):** `0.0` gradient discrepancy across `checkpoint(use_reentrant=False)` 3-pass backward, smooth BF16 convergence (`0.1445 -> 0.0299` loss, zero NaNs).

---

### 3. Symbolic-Accelerated Inference

Structured domain workloads (CLI command generation, JSON telemetry schemas, knowledge-graph path links, and long-context needle overrides) benefit directly from combining deterministic symbolic structures with local neural weights:

| Technique | Module | Measured Impact on Live Blackwell vLLM |
|---|---|---|
| **Domain-Seeded `SuffixDecoding`** | `sliderule.symbolic.inline_probes` | **`2.09x` avg speedup** (`172.4 -> 360.5 tok/s`), peaking at **`631.5 tok/s`** on structured knowledge-graph path tokens and `314.8 tok/s` on CLI commands; `288.1 tok/s` (`2.12x`) on 32K repetitive logs |
| **Compiled `XGrammar` (EBNF + JSON)** | `sliderule.symbolic.inline_probes` | **`0.00 ms` (`0.0%`) TPOT overhead** (`6.22 ms` vs `6.22 ms`), `8/8 (100%)` valid compiled CLI/JSON outputs (`154.5` EBNF / `152.8` JSON vs `154.9 tok/s` unconstrained) |
| **Collision-Safe Inline Micro-Probes** | `sliderule.symbolic.inline_probes` | **`0.148 ms`** mean probe execution (`15/15` fired), lifting grounded accuracy from `7/12 (58.3%)` to **`12/12 (100.0%, +41.7 pp)`**; `[[probe:...]]>` + `stop=["]]>"]` eliminates native `<|content_thinking|>` `|>` stop collisions |
| **Convex Simplex Logit Mixing** | `sliderule.symbolic.simplex_gate` | **`100.0%` needle retrieval** across `32K` (`36.0 ms`), `64K` (`69.1 ms`), and `128K` (`132.8 ms`) on `Qwen3.8-27B-NVFP4` (from `91.7%` neural); cuts live next-token NLL by `-1.82 nats` (`73.8% -> 94.8%` top-1, KKT residual `< 2e-13`) |
| **Hot-Reloadable Typed Entity Memory** | `sliderule.symbolic.typed_memory` | `<10 ms` zero-retrain `hot_reload_table(...)` updates host/CLI/doc embeddings in place; `StreamingStateAtoms` tracks scope & snapshot SOP with `0.0` ULP batch == stream parity |

---

### 4. 32 GB Single-GPU Training (`ActGRA`) & Looped-MoE Quantization

#### Full-BF16 7B RLVR (GSPO) on a Single RTX 5090 (32 GB, Zero CPU Offload)

Full data: [`benchmarks/results/rtx5090_actgra_7b_rlvr.json`](benchmarks/results/rtx5090_actgra_7b_rlvr.json).

`sliderule/optim/actgra.py` adapts PocketRL's Activation-fitted Gradient Projection (`ActGRA`) and packed 4-bit stochastic-rounding BF16 remainder (`2.5 B/param` weights + remainder; `2.60 B/param` total persistent state) into a pure-PyTorch CUDA/ROCm-portable `torch.optim.Optimizer` with MoE-aware `dense_rank`/`expert_rank` policies and cold-expert skip guards.

| Optimizer (`Qwen2.5-7B-Instruct`, Full BF16, No LoRA, No CPU Offload) | Batch / Seq | Status | Peak Allocated VRAM | Notes |
|---|---:|---|---:|---|
| **`ActGRA` (`r=128`, 4-bit remainder)** | `bs=8, g=8` | **PASS (20/20 steps)** | **20.94 GiB** (`26.49 GiB` nvidia-smi) | **`83.75%`** persistent memory cut vs FP32 AdamW; **`59.97x`** live gradient retention lift (`72.5%` vs `2.1%` random); 100% layers show BF16 ULP flips at `lr=1e-6` |
| `adamw8bit` (bitsandbytes) | `bs=8, seq=384` | **OOM** (forward) | 30.69 GiB | Exceeds 31.36 GiB RTX 5090 VRAM |
| `adamw8bit` (bitsandbytes) | `bs=1, seq=256` | **OOM** (step) | 30.54 GiB | Fails even at `bs=1` |
| `adamw_torch` | `bs=1, seq=256` | **OOM** (step) | 29.52 GiB | Fails even at `bs=1` |

A 128-expert MoE CUDA smoke (`627M` params, `dense_rank=128`, `expert_rank=32`, 4-bit remainder) ran at `1.68 GiB` peak allocated (`83.58%` memory cut, `0.338 s/step`, cold experts bit-identical).

#### 3-Pass Looped-MoE Sensitivity Profiling & Pareto Quantization (`Inkling-2-Mini`)

Full data: [`benchmarks/results/looped_moe_quant_pareto.md`](benchmarks/results/looped_moe_quant_pareto.md) and [`looped_moe_quant_pareto.json`](benchmarks/results/looped_moe_quant_pareto.json).

In a 24-layer 3-pass looped MoE (`blk.6-17` executed 3x per token), quantization error compounds across loop passes and `ffn_down_exps.weight` (`ncols=1152`) requires `QK <= 64` block sizes while `attn_sink_proj` and `conv_proj` stay in BF16. Solving the per-tensor MCKP over empirical 3-pass delta-KL sensitivities yields a sharp 3D Pareto frontier:

| Build | Size (GB) | BPW | 32 GB KV Headroom | OOD KL | Top-1 (%) | Decode (tok/s) | Prompt (tok/s) | Pareto 3D |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`looped-3.8bpw-tuned`** | 12.30 | 3.77 | 19.2 GB | **0.14581** | **88.67** | 76.35 | 2,352.9 | **YES** |
| **`looped-3.2bpw-scale`** | 10.35 | 3.17 | 21.1 GB | 0.20605 | 86.19 | 76.68 | 2,463.0 | **YES** |
| `looped-3.2bpw-pv` | 10.35 | 3.17 | 21.1 GB | 0.20919 | 85.94 | 74.96 | 2,110.9 | no |
| **`looped-2.6bpw-init`** | 8.39 | 2.58 | 23.1 GB | 1.49394 | 70.48 | **79.19** | 2,416.2 | **YES** |

The `3.8 bpw` Pareto build reduces OOD KL by **`-30.3%`** vs `3.2 bpw` PV (`-29.2%` vs `3.2 bpw` scale-tuned) at only `-0.4 tok/s` (`76.35` vs `76.68 tok/s`) while preserving `19.2 GB` of 32 GB KV headroom.

## Open Roadmap

1. **vLLM looped-architecture KV-padding fix:** Eliminate the `350%` 48-layer loop KV group padding overhead on `Inkling-2-Mini` so vLLM serves `64K-128K` context inside a 32 GB VRAM cap on par with `Qwen3.6-35B-A3B` and `llama.cpp`.
2. **Non-FA4 Triton looped-MoE attention backend:** Ship a portable Triton attention kernel for looped MoEs on workstation Blackwell (`sm_120`) and AMD RDNA 4 (`gfx1201`), removing the datacenter `sm_100` FA4/`tcgen05` blocker in SGLang.
3. **Cascaded `SuffixAutomaton + DSpark / MTP` speculator:** Combine zero-VRAM domain-seeded CPU suffix drafting (`>600 tok/s` on structured tokens) with neural block/MTP drafting on open prose within one parallel verification step.
4. **Fused Triton decode megakernels:** Fuse NVFP4/MXFP4 dequant-GEMV, RoPE, RMSNorm, and `SymbolicResidualLayer` updates to cut kernel launch latency on `bs=1` single-GPU decode.
5. **Looped-adapter retrofits on 35B sparse MoEs:** Evaluate lightweight recurrent core passes and attention-only Punica adapters on `Qwen3.6-35B-A3B` class models inside 32 GB VRAM.

## License & Attribution

Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full third-party notices, including PocketRL (Apache-2.0) attribution for `sliderule/optim/actgra.py` and EpistemicEvolution (MIT).
