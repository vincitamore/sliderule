# SlideRule

Systems engineering tools, portable Triton kernels, drop-in vLLM KV-cache plugins, symbolic-decoding primitives, low-memory RLVR training, and looped-MoE quantization for maximizing local LLM speed and context headroom on a single 32 GB GPU.

SlideRule is the neural-systems counterpart to our companion gradient-free discrete sequence engine ([`abacus`](https://github.com/vincitamore/abacus)). Where [`abacus`](https://github.com/vincitamore/abacus) builds language models strictly from counts and discrete search, SlideRule measures and eliminates the real bottlenecks of serving, grounding, quantizing, and adapting 7B-35B local neural models inside a 32 GB VRAM envelope (RTX 5090, Radeon AI PRO R9700, RTX PRO 6000 under a 32 GB cap).

Every number reported below is reproduced from saved benchmark runs under [`benchmarks/results/`](benchmarks/results/). Copy-pasteable 32 GB serving, Multi-LoRA, context-evolution, quantized-KV, and neural-symbolic recipes live in [`docs/32gb_serving_and_adaptation_recipes.md`](docs/32gb_serving_and_adaptation_recipes.md).

## Architecture

SlideRule is organized into five self-contained subsystems:

```text
sliderule/
  bench/
    engines.py                  # 0K-128K depth, prefix cache, bs=1/4/8, 32 GB cap, Multi-LoRA, DSpark, Suffix, XGrammar CLI
    lora_convert.py             # Unsloth/PEFT -> BF16 vLLM Punica attention-only LoRA converter with post-hoc slice guard
    vllm_inkling_kv_fix.py      # Drop-in vLLM plugin (VLLM_PLUGINS=inkling_kv_fix), 32 GB simulator, & 8-file upstream diff
  kernels/
    triton_symbolic_residual.py # Portable CUDA/ROCm fused Triton + torch.compile SymbolicResidualLayer + --bench CLI
    uint32_hadamard_kv.py       # Portable vectorized uint32 Split-K Hadamard-K4/V4 FlashDecode Triton kernel + PyTorch fallback
  symbolic/
    simplex_gate.py             # SymbolicSuffixIndex, InDocSuffixCopier, convex SimplexLogitMixer, CPU speculative drafter
    typed_memory.py             # TypedEntityMemoryLayer (0.898 ms zero-retrain hot_reload_table) & StreamingStateAtoms
    inline_probes.py            # Collision-safe [[probe:...]]> streaming InlineProbeSession & EBNF/JSON/Suffix compiler
  optim/
    actgra.py                   # Pure-PyTorch CUDA/ROCm ActGRA optimizer + packed 4-bit BF16 stochastic-rounding remainder
  quant/
    looped_sensitivity.py       # 3-pass looped-MoE sensitivity profiler, (K+1)-bucket KL, & Pareto-hull MCKP allocator
docs/
  32gb_serving_and_adaptation_recipes.md
```

## Quickstart

```bash
# Editable install (core numpy + stdlib bench/symbolic stack + vLLM plugin entry point)
pip install -e .

# Optional PyTorch / Triton extras for kernels, ActGRA, and quantization simulation
pip install -e ".[torch]"
pip install -e ".[triton]"

# Run the full offline unit test + public firewall audit suite
python -m unittest discover -s tests -v
```

### Common CLI Workflows

```bash
# 1. Unlock 423K-635K Inkling-2-Mini context on 32 GB vLLM (drop-in plugin, simulator, & 8-file upstream diff)
sliderule-vllm-inkling-fix --simulate
sliderule-vllm-inkling-fix --emit-git-patch > inkling_kv_fix.patch
VLLM_PLUGINS=inkling_kv_fix VLLM_KV_CACHE_LAYOUT=BLNHC vllm serve ./models/Inkling-2-Mini --kv-cache-dtype fp8 --max-num-seqs 8 --max-model-len 131072 --enable-prefix-caching

# 2. Benchmark vectorized uint32 Split-K Hadamard-K4/V4 FlashDecode (191x Blackwell / 78x A100 at 128K)
sliderule-hadamard-kv --device auto --seq-lens 8192,32768,65536,131072

# 3. Benchmark a live OpenAI-compatible vLLM / SGLang / llama.cpp endpoint (0K-128K + prefix cache + concurrency)
sliderule-bench \
  --url http://127.0.0.1:8080 \
  --label vllm_qwen36_35b_32gb \
  --depths 0K,8K,32K,64K,128K \
  --batch-sizes 1,4,8 \
  --probe-grammar \
  --probe-speculative suffix \
  --out run.json \
  --md-out run.md

# 4. Compare multiple engine JSON reports against a baseline
sliderule-bench --compare llamacpp_base.json vllm_dspark.json vllm_qwen36.json --md-out compare.md --json-out compare.json

# 5. Benchmark portable fused Triton vs torch.compile vs eager SymbolicResidualLayer
sliderule-triton-bench --bench --configs B_Small_16K,B_Large_131K

# 6. Solve a 32 GB looped-MoE mixed-precision GGUF allocation at 3.8 bpw
sliderule-quant --target-bpw 3.8 --mock-sensitivity --print-table

# 7. Convert a trained-from-scratch attention-only r=64 LoRA into BF16 vLLM Punica format (~66.78 MiB)
sliderule-lora-convert ./adapters/domain_attn_r64 ./adapters/domain_attn_r64_vllm
```

## Verified Hardware Results

### 1. Drop-In `vllm_inkling_kv_fix` (`47.4x` Context Unlock Inside `30.52 GiB`) & RTX PRO 6000 Blackwell Shootout

Full data: [`benchmarks/results/blackwell_a100_vllm_inkling_kv_fix.md`](benchmarks/results/blackwell_a100_vllm_inkling_kv_fix.md), [`blackwell_a100_vllm_inkling_kv_fix.json`](benchmarks/results/blackwell_a100_vllm_inkling_kv_fix.json), [`blackwell_rtx_pro_6000_engine_shootout.md`](benchmarks/results/blackwell_rtx_pro_6000_engine_shootout.md), and [`blackwell_rtx_pro_6000_engine_shootout.json`](benchmarks/results/blackwell_rtx_pro_6000_engine_shootout.json).

#### Solving the `vLLM 0.35.0` Looped Short-Conv Wall & `350%` Draft Padding Regression

On unpatched `vLLM 0.35.0`, `Inkling-2-Mini` reserves `12.012 GiB` (`12,300` blocks) for 48 virtual short-conv layers (`SlidingWindowManager` over `max_in_flight_tokens=16,384`), capping 32 GB GPUs at **`13,408` tokens**, while enabling DSpark triggers literal **`350.00%` padding** (BF16) or **`99` fragmented single-layer groups** (FP8).

[`sliderule/bench/vllm_inkling_kv_fix.py`](sliderule/bench/vllm_inkling_kv_fix.py) registers the `vllm.general_plugins` entry point `inkling_kv_fix` (`InklingSconvTailManager` with `alignment_tokens=64` for `100%` multi-turn prefix alignment, `_conv`/`_fused_sconv_kernel` null-block store guards, zero-sync SM90/SM100/SM120 `_guarded_conv_mix`, and zero-pad `BLNHC` draft block-size scaling) plus an 8-file zero-fuzz upstream unified diff (`sliderule-vllm-inkling-fix --emit-git-patch`):

| 32 GB Cap Config (`RTX PRO 6000 @ util=0.33`, `32,303 MiB` cap) | Unpatched Max Ctx | Patched Max Ctx | Gain | Padding Waste | Live `128K` KV Pool | Live Speed / Parity |
|---|---:|---:|---:|---:|---:|---|
| Base FP8 (`LBNHC`) | 13,408 tok | **635,456 tok** | **47.39x** | 0.0% | **345,978 tok** (`2.64x`) | `4/4` bit-exact **`0.00000000`** uncached logit parity across `>8K` chunks |
| DSpark `k=7` + 2x LoRA BF16 (`BLNHC`) | 9,360 tok | **200,128 tok** | **21.38x** | `350.0%` -> **0.0%** | n/a (ceiling probe) | Kills all `18` padding layers cleanly |
| **DSpark `k=7` + 2x `66.78 MiB` LoRAs FP8 (`BLNHC`)** | 11,776 tok (`99` grp) | **423,936 tok** (`14` grp) | **36.00x** | **0.0%** | **239,461 tok** (`1.83x`, **`30.52 GiB`** peak) | **`300.9`** (`0K`) -> **`234.9 tok/s`** (`127,847` obs tok / `84000` flag; `223.7-238.5` @ `124K`), **`404.6 tok/s`** burst, **`23.27x`** prefix reuse (`3,996.7 -> 171.77 ms`), `3.1 ms` swap |

- **A100-SXM4-80GB simultaneous 3x `66.78 MiB` Punica Multi-LoRA:** **`1,217,097` KV tokens (`9.29x` @ `128K`)**, `0` padding warnings, **`4.4 ms`** (`4.42 ms`) mean swap overhead, and **`93.33%` (`42/45`, `0` critical errors)** live alert-triage adapter fidelity.
- **Exact parity note:** Comparing unpatched (`10,240`) vs patched (`131,072`) across 4 chunk-crossing prompts (`13` to `9,469` tokens), both `unp_nocache vs pat_nocache` and `unp_nocache vs pat_cache` matched **`4/4` tokens with `max_logprob_diff = 0.00000000`** (while upstream `unp_cache vs unp_nocache` itself differed by `0.4990` under vLLM's FP8 prefix-cache replay).

#### 32 GB VRAM Cap Verification (`--gpu-memory-utilization 0.33 --kv-cache-dtype fp8 --max-num-seqs 8`)

Pinning `--max-num-seqs 8` alongside `--kv-cache-dtype fp8` (and `VLLM_PLUGINS=inkling_kv_fix` for `Inkling-2-Mini`) unlocks full `128K` serving across all three 32 GB architectures with zero decode slowdown:

| Model | Engine | Peak VRAM | Live FP8 KV Capacity | 0K | 32K | 64K | 124K-128K |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Inkling-2-Mini` + DSpark `k=7` + 2x LoRA** | vLLM 0.35.0 + `inkling_kv_fix` | **31,257 MiB (`30.52 GiB`)** | **239,461 tok** (`423.9K` max) | **300.9** | **286.2** | **270.1** (`23.27x` MT) | **234.9** (`127.8K` obs) / `223.7-238.5` (`124K`) |
| `Qwen3.6-35B-A3B-NVFP4` | vLLM 0.35.0 | 32,287 MiB | **716,578 tok** | 268.7 | 247.8 | 227.4 (15.5x) | 143.1 (96 GB ref) |
| `Qwen3.8-27B-NVFP4` | vLLM 0.35.0 | 32,315 MiB | **186,185 tok** | 63.3 | 59.5 | 55.5 (45.9x) | 48.8 (`121.8x`, 96 GB ref) |

#### Full 96 GB Single-Stream (`bs=1`) Depth Sweep & Concurrency Reference (`0K-128K`)

| Engine / Model | 0K (tok/s) | 8K (tok/s) | 32K (tok/s) | 64K (tok/s) | 128K (tok/s) | 0K bs=4 / bs=8 agg | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp sm_120a` Inkling-2-Mini NVFP4 | 117.7 (1.75x) | 113.5 (8.67x) | 106.6 (28.76x) | 97.9 (63.12x) | n/a | 287.1 / n/a | 21.3 GiB |
| `vLLM 0.35.0` Inkling-2-Mini NVFP4 (base) | 160.9 (32.0x) | 152.2 (6.57x) | 135.7 (2.52x) | 118.8 (8.79x) | 95.8 | 306.6 / 264.9 | 93.3 GiB |
| `vLLM 0.35.0` Inkling-2-Mini + **DSpark (`k=7`)** | **325.8** (2.77x) | **311.9** | **264.9** (17.7x) | **246.5** (**27.6x**) | **176.0** | **426.5** / 149.9 (spec **418.1**) | 86.6 GiB |
| `vLLM 0.35.0` Inkling-2-Mini + **SuffixDecoding** | 194.1 | 205.4 | **288.1** (17.8x) | n/a | n/a | 212.0 / n/a | 85.8 GiB |
| `vLLM 0.35.0` **Qwen3.6-35B-A3B-NVFP4** | 268.6 | 256.7 | 218.2 | 186.6 (26.7x) | 143.1 (37.2x) | **667.0 / 1,161.4** | 91.7 GiB |
| `vLLM 0.35.0` **Qwen3.8-27B-NVFP4** | 63.1 | 62.8 | 59.4 (21.0x) | 55.3 (44.7x) | 48.8 (**121.8x**) | 220.6 / 433.0 | 92.3 GiB |

#### Remaining Upstream Engine Audits

1. **SGLang PR `#51926` `sm_120` FA4 graph capture hang:** Weights load in `2.10 s` (`17.87 GB`), but `--attention-backend triton` raises `AssertionError: Inkling2 requires FA4 attention` while `--attention-backend fa4` hangs `>240 s` during `bs=8` decode CUDA graph capture (`sm_100` `tcgen05`/TMEM target vs workstation `sm_120`).
2. **`GeoRefine / Selenite` `.glcu` empirical audit (`Selenite-Qwen3.8-27B-Facet`):** Full data in [`benchmarks/results/blackwell_selenite_glcu_audit.json`](benchmarks/results/blackwell_selenite_glcu_audit.json) and [`a100_splitk_kv_and_bw16_6bit_csr.md`](benchmarks/results/a100_splitk_kv_and_bw16_6bit_csr.md). Unpacked `int8` `bw16_gsr64` overflows 32 GB (`32.51 GB` text / `33.43 GB` multimodal); Huffman `bw16_huff_splitk` stalls at `5.4 tok/s`; `6-bit + CSR` fits inside `25.22 GB` text-only (`99.83%` in-range, `cos=0.999993` with `scales_f16` outside row-`H_w`), yet post-hoc KL scale tuning confirmed retiring `BW16` weights in favor of `Q4_K_XL` / `NVFP4` while keeping the `191x` vectorized Hadamard 4-bit KV kernel below.

---

### 2. Vectorized `uint32` Split-K Hadamard-K4/V4 FlashDecode (`191x` Blackwell / `78x` A100)

Full data: [`benchmarks/results/blackwell_a100_uint32_hadamard_kv.md`](benchmarks/results/blackwell_a100_uint32_hadamard_kv.md) and [`blackwell_a100_uint32_hadamard_kv.json`](benchmarks/results/blackwell_a100_uint32_hadamard_kv.json).

[`sliderule/kernels/uint32_hadamard_kv.py`](sliderule/kernels/uint32_hadamard_kv.py) eliminates the `1.71 GB/s` scalar nibble-unpack bottleneck (`88.32 ms/layer` scalar Triton / `112.74 ms/layer` upstream CUDA at `128K`) by packing 8 symmetric 4-bit nibbles per `uint32` word (`4.0x` fewer loads, `9.0x` fewer total unpack ops, **`2.42 GB`** across 16 full-attention layers at `128K`, `3.56x` compression vs BF16) and executing a register-lean 2D 8-lane unrolled Triton Split-K kernel (`unrolled`, zero 3D register spills, zero `tl.reshape`) with optional device-cached orthogonal `H_32` Walsh-Hadamard group rotation:

| GPU (`128K` = `131,072`, `Hq=24, Hkv=4, D=256`, `151.02 MB/L`) | `H_32` | 1L Median | 16L Total | Eff. BW | vs Scalar Triton (`88.32 ms`) | vs Upstream CUDA (`112.74 ms`) |
|---|---|---:|---:|---:|---:|---:|
| **RTX PRO 6000 Blackwell (`sm_120`)** | off | **0.5899 ms** | **9.439 ms** | **256.0 GB/s** | **149.72x** | **191.11x** |
| **RTX PRO 6000 Blackwell (`sm_120`)** | on | **0.6220 ms** | **9.952 ms** | **242.8 GB/s** | **142.00x** | **181.26x** |
| **NVIDIA A100-SXM4-80GB (`sm_80`)** | off | **1.4408 ms** | **23.052 ms** | **104.82 GB/s** | **61.30x** | **78.25x** |
| **NVIDIA A100-SXM4-80GB (`sm_80`)** | on | **1.5534 ms** | **24.855 ms** | **97.22 GB/s** | **56.86x** | **72.58x** |

- **Non-multiple parity (`131`, `4097`, `65537` x `H_32` off/on x 3 variants):** **`18/18` passed** on both GPUs (`max_abs_diff <= 6e-7` Blackwell / `<= 5e-7` A100).
- **Outlier protection:** Orthogonal `H_32` cuts channel-outlier relative L2 error **`2.63x`** (Blackwell) to **`2.73x`** (A100) (`cos = 0.999998`) at only `~5%-8%` latency overhead at `128K`.

---

### 3. Compiled Differential GDN RAM + Exact `bf16` SwiGLU Guards & Honest Falsification Ledger

Full data: [`benchmarks/results/a100_compiled_gdn_ram_and_falsifications.md`](benchmarks/results/a100_compiled_gdn_ram_and_falsifications.md) and [`a100_compiled_gdn_ram_and_falsifications.json`](benchmarks/results/a100_compiled_gdn_ram_and_falsifications.json).

#### PROMOTED: Structured Differential `(12,4)` GDN Associative RAM + Exact `bf16` SwiGLU Guards (`PASS 7/7`)

Evaluated live on `Qwen/Qwen3.5-0.8B` (layer `12`, **`92,141` trainable params**, **`0.3478 MiB`** VRAM, `50` disjoint unseen hot-swap keys):

| Arm (`Qwen/Qwen3.5-0.8B`) | Unseen 50-Binding Recall | Binomial `p` | Infer-Scrambled | Compiled `bf16` Guards | Step-0 Diff | OOD KL | Reload |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Compiled Differential `(12,4)` GDN RAM** | **`50/50 (100.0%)`** | **`6.22e-61`** | `5/50 (10.0%)` | **`16/16 (100.0%)`** (`0` crit) | **`0.0`** | **`0.000804`** | **`63.34 ms`** |
| Matched-Param Randomized-RAM Control | `2/50 (4.0%)` | `0.828` | `2/50 (4.0%)` | `16/16 (100.0%)` (`0` crit) | `0.0` | `0.000901` | `63.61 ms` |

#### Honest Negative & Hold Ledger (What Did NOT Clear Matched Controls)

| Experiment (Live A100-80GB) | Measured Result | Engineering Verdict |
|---|---|---|
| **Unstructured mid-network hash-embedding residual under counterfactual SFT** (`Inkling-2-Mini` `blk.6`, `96` unseen tables) | `19/96 (19.8%)` vs `19/96 (19.8%)` static LoRA (`p=1.0`) vs `17/96 (17.7%)` random-hash (`p=0.804`) | **RETIRE:** Structured differential binary GDN RAM (`50/50 = 100.0%`) beats unstructured hash residuals |
| **Continual pretraining (CPT) crammed into `0.13%` (`66.78 MiB`) attn-only LoRA** vs full MoE `MXFP8` (`29.08 GB`) | Attn-only CPT collapsed CLI tool-use to **`11.1%` (`9/81`)** vs full MoE `MXFP8` **`87.7%` (`71/81`)** CLI / **`88.6%` (`31/35`)** topology QA | **LAW:** Put factual CPT in full MoE weights (`MXFP8`/GGUF); keep `66.78 MiB` Punica LoRAs task-pure (**`93.3%`** alert triage) |
| **Post-hoc KL scale tuning on locked `BW16` lattice weights** (`383M` scale/GSR params, `Selenite-Qwen3.8-27B`) | Held-out rare-domain KL stayed **`0.0846`**; live CLI tied untuned at **`77.8%`** (`63/81`) vs **`85.2%`** `Q4_K_XL` | **RETIRE `BW16` weights:** Keep vectorized Hadamard 4-bit KV (`191x`), serve `Q4_K_XL` / `NVFP4` weights |
| **Zero-init recurrent Loop Adapter (`T=1..3`) at 100-step SFT** (`Qwen3.6-35B-A3B` NF4, `0.0` Loop-1 diff, `0.0013%` param parity, `69.7` vs `68.2 GB` peak) | `T=2` cut blind NLL `2.4132 -> 1.5285` (`-0.8848`), yet matched-param flat `T=1` LoRA beat it on all splits (**`1.3992` NLL / `77.26%` top-1**, **`1.35x` faster**, zero plugin) | **HOLD FOR RLVR:** Mechanical retrofit verified (`0.0` identity), but short SFT favors flat LoRA |
| **Canonical BPE structural mask + `Floor-PoE` 5-expert mixing** (`Qwen3.8-27B` & `Qwen3.6-35B-A3B` live streams) | **`0` BPE violations** across all live streams (`38`, `743`, `13` masked); `Floor-PoE` cut NLL **`-1.94%`** over plain suffix+simplex on `4,031` disjoint tokens (`2.6693 -> 2.6175`) | **PROMOTE** `CanonicalBPEMask` & `Floor-PoE`; hold 5-expert CPU mix unless rare-ID shift is severe |

---

### 4. Portable Fused Triton `SymbolicResidualLayer` (`sm_120` & `A100-80GB`)

Full data: [`benchmarks/results/blackwell_triton_symbolic_residual.json`](benchmarks/results/blackwell_triton_symbolic_residual.json) and [`a100_symbolic_residual_autograd.json`](benchmarks/results/a100_symbolic_residual_autograd.json).

Written in pure Triton (no CUDA-only PTX or `libdevice` assembly, portable across NVIDIA CUDA and AMD ROCm `gfx1201`/`gfx942`) with bit-exact overflow-free `mod 2^31 - 1` causal multi-head N-gram hashing, RMSNorm, pass-aware zero-initialized residual gates (`d_model=2304`, `num_passes=3`), and hot-swappable typed adapter projections.

| Config | Mode | Dtype | Step-0 Diff | Eager 3-Pass | `torch.compile` 3-Pass | Fused Triton + CG 3-Pass | Per-Pass (CG) | Speedup vs Eager |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `B_Small_16K` | `prefill_2048` | BF16 | `0.0` | 2.878 ms | 0.435 ms | **0.146 ms** | **0.049 ms** | **19.73x** |
| `B_Large_131K` | `prefill_2048` | BF16 | `0.0` | 2.869 ms | 0.442 ms | **0.146 ms** | **0.049 ms** | **19.66x** |
| `B_Small_16K` | `decode_1tok` | BF16 | `0.0` | 2.753 ms | 0.391 ms | **0.168 ms** | **0.057 ms** | **16.42x** |
| `B_Large_131K` | `decode_1tok` | BF16 | `0.0` | 2.799 ms | 0.390 ms | **0.167 ms** | **0.057 ms** | **16.72x** |
| `B_Large_131K` | `decode_1tok` | FP32 | `0.0` | 2.661 ms | 0.389 ms | **0.234 ms** | **0.080 ms** | **11.39x** |

- **Exact `0.0` step-0 identity** across all 8 cells (`FP32` max abs diff vs eager: `2.38e-7` to `4.77e-7`); `O(1)` table-size scaling (`16K == 131K`); `0.0` gradient discrepancy across `checkpoint(use_reentrant=False)` 3-pass backward on A100.

---

### 5. Symbolic-Accelerated Inference, Task-Pure Multi-LoRA Law & Evolutionary Context

| Technique | Module | Measured Impact on Live Blackwell / A100 |
|---|---|---|
| **Domain-Seeded `SuffixDecoding`** | `sliderule.symbolic.inline_probes` | **`2.09x` avg speedup** (`172.4 -> 360.5 tok/s`), peaking at **`631.5 tok/s`** on structured document-graph links and `314.8 tok/s` on CLI commands; `288.1 tok/s` (`2.12x`) on 32K repetitive logs |
| **Compiled `XGrammar` (EBNF + JSON)** | `sliderule.symbolic.inline_probes` | **`0.00 ms` (`0.0%`) TPOT overhead** (`6.22 ms` vs `6.22 ms`), `8/8 (100%)` valid compiled CLI/JSON outputs |
| **Collision-Safe Inline Micro-Probes** | `sliderule.symbolic.inline_probes` | **`0.148 ms`** mean probe execution (`15/15` fired), lifting grounded accuracy from `7/12 (58.3%)` to **`12/12 (100.0%, +41.7 pp)`**; `[[probe:...]]>` + `stop=["]]>"]` eliminates native `<|content_thinking|>` `|>` collisions |
| **Convex Simplex Logit Mixing** | `sliderule.symbolic.simplex_gate` | **`100.0%` needle retrieval** across `32K` (`36.0 ms`), `64K` (`69.1 ms`), and `128K` (`132.8 ms`) on `Qwen3.8-27B-NVFP4` (from `91.7%` neural); cuts live next-token NLL by `-1.82 nats` (`73.8% -> 94.8%` top-1, KKT residual `< 2e-13`) |
| **Task-Pure Attention-Only `r=64` Multi-LoRA Law** | `sliderule.bench.lora_convert` | **`46.3x` smaller (`66.78 MiB` vs `3.02 GiB`)**, retaining **`96.7%-97.7%`** of full MoE+attn quality (`29/45` document ops, `42/45 = 93.3%` alert triage, McNemar `p=1.000`; [`a100_attn_only_multilora_law.md`](benchmarks/results/a100_attn_only_multilora_law.md)) |
| **Hardened Evolutionary Context Optimization** | Zero weight training | **`+10.90` pt** dev lift (`57.63 -> 84.741`, `1,889` tok, `35.7%` conformal early exit, `0` audit FNR), yielding **`+3.28` pts (`87.69 -> 90.97`, `+4/-0`)** on blind held-out looped MoE and `0.9525` cross-architecture transfer ([`a100_evolutionary_context_opt.md`](benchmarks/results/a100_evolutionary_context_opt.md)) |

---

### 6. 32 GB Single-GPU Training (`ActGRA`) & Looped-MoE Quantization

#### Full-BF16 7B RLVR (GSPO) on a Single RTX 5090 (32 GB, Zero CPU Offload)

Full data: [`benchmarks/results/rtx5090_actgra_7b_rlvr.json`](benchmarks/results/rtx5090_actgra_7b_rlvr.json).

`sliderule/optim/actgra.py` adapts PocketRL's Activation-fitted Gradient Projection (`ActGRA`) and packed 4-bit stochastic-rounding BF16 remainder (`2.5 B/param` weights + remainder; `2.60 B/param` total persistent state) into a pure-PyTorch CUDA/ROCm-portable `torch.optim.Optimizer`:

| Optimizer (`Qwen2.5-7B-Instruct`, Full BF16, No LoRA, No CPU Offload) | Batch / Seq | Status | Peak Allocated VRAM | Notes |
|---|---:|---|---:|---|
| **`ActGRA` (`r=128`, 4-bit remainder)** | `bs=8, g=8` | **PASS (20/20 steps)** | **20.94 GiB** (`26.49 GiB` nvidia-smi) | **`83.75%`** persistent memory cut vs FP32 AdamW; **`59.97x`** live gradient retention lift (`72.5%` vs `2.1%` random) |
| `adamw8bit` (bitsandbytes) | `bs=1, seq=256` | **OOM** (step) | 30.54 GiB | Fails even at `bs=1` |
| `adamw_torch` | `bs=1, seq=256` | **OOM** (step) | 29.52 GiB | Fails even at `bs=1` |

#### 3-Pass Looped-MoE Sensitivity Profiling & Pareto Quantization (`Inkling-2-Mini`)

Full data: [`benchmarks/results/looped_moe_quant_pareto.md`](benchmarks/results/looped_moe_quant_pareto.md) and [`looped_moe_quant_pareto.json`](benchmarks/results/looped_moe_quant_pareto.json).

| Build | Size (GB) | BPW | 32 GB KV Headroom | OOD KL | Top-1 (%) | Decode (tok/s) | Prompt (tok/s) | Pareto 3D |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`looped-3.8bpw-tuned`** | 12.30 | 3.77 | 19.2 GB | **0.14581** | **88.67** | 76.35 | 2,352.9 | **YES** |
| **`looped-3.2bpw-scale`** | 10.35 | 3.17 | 21.1 GB | 0.20605 | 86.19 | 76.68 | 2,463.0 | **YES** |
| **`looped-2.6bpw-init`** | 8.39 | 2.58 | 23.1 GB | 1.49394 | 70.48 | **79.19** | 2,416.2 | **YES** |

## Open Roadmap

1. **Upstream PR & ROCm `gfx1201` validation for `vllm_inkling_kv_fix` and `uint32_hadamard_kv`:** Submit the verified 8-file zero-fuzz vLLM diff upstream and benchmark both Triton kernels natively on RDNA 4 (`gfx1201`) 32 GB workstations.
2. **Non-FA4 Triton looped-MoE attention backend:** Ship a portable Triton attention kernel for looped MoEs on workstation Blackwell (`sm_120`) and AMD RDNA 4 (`gfx1201`), removing the datacenter `sm_100` FA4/`tcgen05` blocker in SGLang.
3. **Cascaded `SuffixAutomaton + DSpark / MTP` speculator:** Combine zero-VRAM domain-seeded CPU suffix drafting (`>600 tok/s` on structured tokens) with neural block/MTP drafting on open prose within one parallel verification step.
4. **Scale compiled differential GDN RAM + exact `bf16` SwiGLU guards to 27B/35B serving:** Wire the `< 1 MiB` (`0.48-0.86 MiB`) compiled coprocessor proven at `50/50 (100%)` on `Qwen3.5-0.8B` into live `Qwen3.6-35B-A3B` and `Qwen3.8-27B` inference.
5. **RLVR test-time compute scaling for recurrent loop adapters:** Evaluate zero-init recurrent loop adapters under verifiable-reward RLVR (where extra loop passes can explore reasoning paths that short SFT cannot incentivize).

## License & Attribution

Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full third-party notices, including PocketRL (Apache-2.0) attribution for `sliderule/optim/actgra.py` and EpistemicEvolution (MIT).
