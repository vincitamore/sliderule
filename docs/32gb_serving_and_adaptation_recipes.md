# 32 GB Single-GPU Serving & Adaptation Recipes

Verified engineering recipes distilled from live hardware runs on `RTX PRO 6000 Blackwell (sm_120)` under a strict 32 GB VRAM cap (`32,303 MiB`) and `NVIDIA A100-SXM4-80GB`. Every number below traces back to saved benchmark artifacts under [`benchmarks/results/`](../benchmarks/results/).

---

## Recipe 1: 32 GB Workstation vLLM Serving (Hybrid & Looped-MoE Models)

### 1A. Unlocking `Inkling-2-Mini` (`47.4x` Base / `36.0x` DSpark + Multi-LoRA Inside `30.52 GiB`)

On unpatched `vLLM 0.35.0`, `Inkling-2-Mini`'s 48 virtual short-conv layers reserve `12,300` blocks (`12.012 GiB`), capping 32 GB GPUs at **`13,408` tokens**, while enabling DSpark adds **`350.00%` padding** (BF16) or **`99` fragmented groups** (FP8).

Install SlideRule (`pip install -e .`) to register the `vllm.general_plugins` entry point `inkling_kv_fix` ([`sliderule/bench/vllm_inkling_kv_fix.py`](../sliderule/bench/vllm_inkling_kv_fix.py)), which replaces plain `SlidingWindowManager` on short-conv layers with `InklingSconvTailManager` (`alignment_tokens=64` for `100%` multi-turn prefix-hit alignment across all prompt lengths `L >= 64`), guards `_conv` / `_fused_sconv_kernel` against writes to physical `null_block` 0, adds zero-sync SM90/SM100/SM120 `_guarded_conv_mix`, and packs DSpark draft layers under `BLNHC` with **`0.0%` padding**:

```bash
# Full-stack Inkling-2-Mini + DSpark k=7 + 2x 66.78 MiB Punica LoRAs inside 30.52 GiB (31,257 MiB):
# -> 423,936 max tokens (36.00x), 239,461 live KV tokens @ 128K, 0.0% padding
# -> 300.9 tok/s (0K) -> 234.9 tok/s (127,847 obs tok), 404.6 tok/s burst, 23.27x prefix reuse
VLLM_PLUGINS=inkling_kv_fix \
VLLM_KV_CACHE_LAYOUT=BLNHC \
vllm serve ./models/Inkling-2-Mini \
  --served-model-name inkling-2-mini \
  --kv-cache-dtype fp8 \
  --max-num-seqs 8 \
  --max-model-len 131072 \
  --enable-prefix-caching \
  --reasoning-parser inkling \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' \
  --enable-lora --max-loras 4 --max-lora-rank 64 \
  --lora-modules \
    alert_triage=./adapters/triage_attn_r64_vllm \
    doc_ops=./adapters/doc_ops_attn_r64_vllm

# Prefer an in-tree build? Emit the verified 8-file zero-fuzz unified diff against vllm@1b7ddf0ef:
sliderule-vllm-inkling-fix --emit-git-patch | git -C /path/to/vllm apply
```

- **Base FP8 capacity (`LBNHC`):** `13,408 -> 635,456` max tokens (**`47.39x`**), booting `128K` cleanly with `345,978` KV tokens (`2.64x`).
- **Bit-exact logit parity:** Across 4 chunk-crossing (`>8,192`-token) prompts, unpatched (`10,240`) vs patched (`131,072`) achieved **`4/4` exact token match and `max_logprob_diff = 0.00000000`** (both `unp_nocache vs pat_nocache` and `unp_nocache vs pat_cache`).

### 1B. Hybrid Attention + Recurrent (`GatedDeltaNet` / Mamba) 32 GB Cap Rule

vLLM's default `--max-num-seqs 1024` reserves 1,024 recurrent state slots at startup, exhausting 32 GB VRAM before KV allocation begins. Pinning `--max-num-seqs 8` with `--kv-cache-dtype fp8` unlocks large FP8 KV pools with zero decode slowdown:

```bash
# 35B-A3B hybrid MoE inside 32 GB VRAM -> 716,578 FP8 KV tokens, 268.7 tok/s (0K) / 227.4 tok/s (64K)
vllm serve ./models/Qwen3.6-35B-A3B-NVFP4 \
  --served-model-name qwen3.6-35b-a3b \
  --max-num-seqs 8 \
  --kv-cache-dtype fp8 \
  --max-model-len 131072 \
  --enable-prefix-caching

# 27B hybrid dense inside 32 GB VRAM -> 186,185 FP8 KV tokens, 63.3 tok/s (0K) / 55.5 tok/s (64K), 121.8x 128K prefix speedup
vllm serve ./models/Qwen3.8-27B-NVFP4 \
  --served-model-name qwen3.8-27b \
  --max-num-seqs 8 \
  --kv-cache-dtype fp8 \
  --max-model-len 131072 \
  --enable-prefix-caching
```

### 1C. Zero-Overhead Structured Decoding, Suffix Speculation & Collision-Safe Inline Probes

Pair the 32 GB serving stack with SlideRule's symbolic-decoding primitives ([`sliderule/symbolic/inline_probes.py`](../sliderule/symbolic/inline_probes.py)):

1. **Compiled `XGrammar` (EBNF + JSON):** **`0.00 ms` (`0.0%`) TPOT overhead** (`6.22 ms` guided vs `6.22 ms` plain), `8/8 (100%)` valid CLI/JSON outputs.
2. **Domain-Seeded `SuffixDecoding`:** Pre-seed the suffix tree with structured reference schemas, path graphs, or CLI manuals (`2.09x` mean speedup, `172.4 -> 360.5 tok/s`, peaking at **`631.5 tok/s`** on document-graph links and `314.8 tok/s` on structured CLI commands).
3. **Collision-Safe Inline Micro-Probes (`[[probe:...]]>`):** Never use `stop=["|>"]` on models whose native chat template contains `<|content_thinking|>` tokens ending in `|>`. Use `[[probe:<kind> <args>]]>` with `stop=["]]>"]`: **`0.148 ms`** mean probe latency (`15/15` fired), lifting grounded accuracy from **`58.3%` (`7/12`) to `100.0%` (`12/12`, `+41.7 pp`)**.

Evidence: [`benchmarks/results/blackwell_a100_vllm_inkling_kv_fix.md`](../benchmarks/results/blackwell_a100_vllm_inkling_kv_fix.md) and [`benchmarks/results/blackwell_rtx_pro_6000_engine_shootout.md`](../benchmarks/results/blackwell_rtx_pro_6000_engine_shootout.md).

---

## Recipe 2: The CPT-in-MoE vs Task-Pure `66.78 MiB` Attention-Only Multi-LoRA Law

Three verified rules govern multi-tenant LoRA adaptation on quantized MoE models:

1. **NEVER post-hoc slice a joint MoE+attention LoRA.** In a jointly trained `r=32` MoE+attention LoRA (`3.02 GiB`), ~97.8% of adapter capacity lives in routed experts; dropping expert weights post-hoc scores **below the unadapted base model** (`7/45 -> 6/45` bare document ops; `37/45 -> 36/45` compact triage).
2. **Put factual continual pretraining (CPT) in full MoE weights (`MXFP8` / GGUF), NEVER in `0.13%` attention-only LoRA.** Cramming raw factual CPT + SFT into a `66.78 MiB` (`0.13%`) attention-only `r=64` adapter collapsed CLI tool-calling to **`9/81 (11.1%)`** (topology QA `25/35 = 71.4%`). Running CPT -> SFT in full MoE+attention `r=32` and exporting losslessly (`0.0` diff) to native vLLM `MXFP8` (`29.08 GB`, `993,838` KV tokens) achieved **`71/81 (87.7%)`** CLI tool-use (`59/81 = 72.8%` bare) and **`31/35 (88.6%, 93.3% recall)`** infrastructure topology QA.
3. **Keep `66.78 MiB` attention-only `r=64` (`alpha=128`) Punica LoRAs strictly task-pure.** Trained from scratch on clean behavioral/triage tasks without raw CPT, they are **`46.3x` smaller (`66.78 MiB`)**, retain **`96.7%-97.7%`** of full LoRA quality (`42/45 = 93.3%` live alert triage with `0` critical errors, `29/45 = 64.4%` structured document ops, McNemar `p=1.000`), and hot-swap in **`3.1-4.4 ms`** (or `-5.7 ms` baseline) across simultaneous adapters (`1,217,097` KV tokens @ `128K` on A100).

```bash
# Convert a task-pure attention-only r=64 adapter safely (blocks joint MoE+attn checkpoints by default)
sliderule-lora-convert ./adapters/triage_attn_r64 ./adapters/triage_attn_r64_vllm
```

Evidence: [`benchmarks/results/a100_attn_only_multilora_law.md`](../benchmarks/results/a100_attn_only_multilora_law.md), [`benchmarks/results/a100_compiled_gdn_ram_and_falsifications.md`](../benchmarks/results/a100_compiled_gdn_ram_and_falsifications.md), and [`sliderule/bench/lora_convert.py`](../sliderule/bench/lora_convert.py).

---

## Recipe 3: Hardened Evolutionary Context Optimization (Zero Weight Training)

When domain conventions evolve faster than weight retraining (or when serving a shared quantized base model), optimize a bounded `<= 2,000`-token orientation context brief using a strict leak-free protocol:

1. **Strict Dev / Blind-Test Separation:** Evolve strictly on a dedicated dev split (`4` stratified shards) and reserve the full held-out suites for a single one-shot blind test.
2. **Mutator Validation & Length Hardening:** Require schema-valid complete briefs with explicit compression retries (`Qwen3.8-27B` mutator at `T=0.7`, `max_tokens=4400`: `13/13` valid calls, `0` fallbacks, `0` truncation rejections).
3. **Conformal Early-Exit Screening (`alpha=0.05`):** Reject dominated candidates early (`35.71%` early-exit rate, `0` audit FNR, `1.309x` speedup, `23.61%` cost saved).
4. **Measured Outcome:** Monotonic dev lift **`+10.90` pts** (`57.63 -> 84.741`, `1,889` tok) yielding **`+3.28` pts (`87.69 -> 90.97`, `+4/-0`, `0` truncations)** on blind held-out `Inkling-2-Mini` and `0.9525` cross-architecture transfer on `Qwen3.8-27B`.

Evidence: [`benchmarks/results/a100_evolutionary_context_opt.md`](../benchmarks/results/a100_evolutionary_context_opt.md).

---

## Recipe 4: Vectorized `uint32` Hadamard-K4/V4 FlashDecode (`191x`) & `BW16` Weight Retirement

1. **Use Register-Lean 2D Unrolled `uint32` Split-K Hadamard-K4/V4 for Quantized KV (`PROMOTE`):**
   - [`sliderule/kernels/uint32_hadamard_kv.py`](../sliderule/kernels/uint32_hadamard_kv.py) packs 8 symmetric 4-bit nibbles per `uint32` word (`4.0x` fewer loads, `9.0x` fewer unpack ops, **`2.42 GB`** across 16 layers at `128K`) and unpacks in 2D `[BLOCK_N, N_WORDS]` tiles with per-group FP16 scale factored outside the inner dot product (zero 3D register spills, zero `tl.reshape`).
   - Measured at `128K` (`Hq=24, Hkv=4, D=256`): **`0.5899 ms/layer` (`256.0 GB/s`, `149.72x` vs scalar Triton / `191.11x` vs upstream CUDA)** on Blackwell `sm_120`, and **`1.4408 ms/layer` (`104.82 GB/s`, `61.30x` / `78.25x`)** on A100 `sm_80`, with `18/18` non-multiple parity checks (`131`, `4097`, `65537`) `max_abs_diff <= 6e-7`.
   - Enabling orthogonal device-cached `H_32` Walsh-Hadamard rotation cuts channel-outlier rel-L2 quantization error **`2.63x-2.73x`** (`cos = 0.999998`) for only `~5%-8%` latency cost (`0.6220 ms/L` Blackwell, `1.5534 ms/L` A100).
   ```bash
   sliderule-hadamard-kv --device auto --seq-lens 8192,32768,65536,131072
   ```
2. **Retire `BW16` Lattice Weights on 27B Class Models (`RETIRE`):**
   - While placing `scales_f16` outside row-`H_w` (`(H_w @ lat @ H_w) * scales_f16 * s_out * s_in / gsr_diag`) and `6-bit + CSR` (`99.83%` in-range -> `25.22 GB` text-only) fix decoding fidelity and VRAM overflow, live A100 post-hoc KL scale tuning across all `400` `BW16` layers (`383M` scale/GSR params) still left held-out rare-domain KL at **`0.0846`** and tied untuned CLI tool-use at **`77.8%` (`63/81`)** vs **`85.2%`** for smaller, faster `Q4_K_XL`. Keep the 4-bit Hadamard KV kernel; serve `NVFP4` / `Q4_K_XL` weights.

Evidence: [`benchmarks/results/blackwell_a100_uint32_hadamard_kv.md`](../benchmarks/results/blackwell_a100_uint32_hadamard_kv.md) and [`benchmarks/results/a100_splitk_kv_and_bw16_6bit_csr.md`](../benchmarks/results/a100_splitk_kv_and_bw16_6bit_csr.md).

---

## Recipe 5: Zero-Retrain Symbolic Recall (Compiled GDN RAM) & What Not to Waste Compute On

1. **Use Structured Differential `(12,4)` GDN Associative RAM + Exact `bf16` SwiGLU Guards for Zero-Retrain Hot-Swaps (`PROMOTE`):**
   - Verified on live `Qwen/Qwen3.5-0.8B` (`92,141` trainable params, **`0.3478 MiB`** VRAM): **`50/50 (100.0%)`** unseen 50-binding zero-retrain multi-digit recall (`p=6.22e-61`, `63.34 ms` reload) vs **`2/50 (4.0%)`** matched-param trained randomized-RAM control and `5/50 (10.0%)` inference-scrambled control, **`16/16 (100.0%)`** exact `bf16` guard compliance (`0` critical violations), `0.0` step-0 diff, and `ood_kl=0.000804`.
   - Contrast with unstructured single-layer mid-network hash-embedding residuals under counterfactual SFT (`19/96 = 19.8%` vs `19/96` static LoRA, `p=1.0`, `RETIRE`): structured differential binary addressing is the difference between `19.8%` chance-level memorization and `100.0%` zero-retrain recall.
2. **Use Flat LoRA for Short SFT Budgets; Hold Recurrent Loop Adapters for RLVR:**
   - A zero-init recurrent Loop Adapter (`T=1..3` on `Qwen/Qwen3.6-35B-A3B` NF4, `0.0` Loop-1 identity, `0.0013%` param parity, `69.7` vs `68.2 GB` peak VRAM) cut blind NLL from `2.4132 -> 1.5285` (`T=2`), yet matched-parameter flat `T=1` LoRA beat it on every split (**`1.3992` NLL / `77.26%` top-1**) at **`1.35x` faster decode** (`4.05` vs `2.99 tok/s`) with zero serving plugin.
3. **Use Zero-Violation Canonical BPE Structural Masking + `Floor-PoE`:**
   - Segment-scoped canonical BPE masking achieved **`0` violations** across live `Qwen3.8-27B` and `Qwen3.6-35B-A3B` streams (`38`, `743`, and `13` illegal tokens masked) while `Floor-PoE` cut NLL **`-1.94%`** over plain suffix+simplex on `4,031` disjoint tokens (`2.6693 -> 2.6175`).

Evidence: [`benchmarks/results/a100_compiled_gdn_ram_and_falsifications.md`](../benchmarks/results/a100_compiled_gdn_ram_and_falsifications.md).
