# 32 GB Single-GPU Serving & Adaptation Recipes

Verified engineering recipes distilled from live hardware runs on `RTX PRO 6000 Blackwell (sm_120)` under a strict 32 GB VRAM cap and `NVIDIA A100-SXM4-80GB`. Every number below traces back to saved benchmark artifacts under [`benchmarks/results/`](../benchmarks/results/).

---

## Recipe 1: 32 GB Workstation vLLM Hybrid-Model Serving (`--max-num-seqs 8 --kv-cache-dtype fp8`)

### Root Cause of Hybrid-Model OOMs on 32 GB GPUs

Hybrid attention + recurrent (`GatedDeltaNet` / Mamba) models allocate per-sequence recurrent state slots proportional to `--max-num-seqs`. vLLM's default `--max-num-seqs 1024` reserves 1,024 recurrent state slots at startup, exhausting 32 GB VRAM before KV-cache allocation begins.

Pinning `--max-num-seqs 8` alongside `--kv-cache-dtype fp8` eliminates recurrent-state OOMs and unlocks large FP8 KV pools with zero decode slowdown vs 96 GB:

```bash
# 35B-A3B hybrid MoE inside 32 GB VRAM -> 716,578 FP8 KV tokens, 268.7 tok/s (0K) / 227.4 tok/s (64K)
vllm serve <path-or-hf-id/Qwen3.6-35B-A3B-NVFP4> \
  --served-model-name qwen3.6-35b-a3b \
  --max-num-seqs 8 \
  --kv-cache-dtype fp8 \
  --max-model-len 131072 \
  --enable-prefix-caching

# 27B hybrid dense inside 32 GB VRAM -> 186,185 FP8 KV tokens, 63.3 tok/s (0K) / 55.5 tok/s (64K), 121.8x 128K prefix speedup
vllm serve <path-or-hf-id/Qwen3.8-27B-NVFP4> \
  --served-model-name qwen3.8-27b \
  --max-num-seqs 8 \
  --kv-cache-dtype fp8 \
  --max-model-len 131072 \
  --enable-prefix-caching
```

> **Looped-MoE engine split note:** On `vLLM 0.35.0`, `Inkling-2-Mini` hits a 48-layer looped KV-group padding bug (`350%` KV overhead, capping 32 GB VRAM to `13,408` tokens). Until that KV-group padding bug is patched upstream, serve `Inkling-2-Mini` (`3.8 bpw` Pareto build from `sliderule-quant`) via `llama-server` for `64K-128K` context (`20.8 GiB` at `64K`), and use `vLLM` with `--max-num-seqs 8 --kv-cache-dtype fp8` for `Qwen3.6-35B-A3B` and `Qwen3.8-27B`.

### Zero-Overhead Structured Decoding, Suffix Speculation & Collision-Safe Inline Probes

Pair the 32 GB serving stack with SlideRule's symbolic-decoding primitives ([`sliderule/symbolic/inline_probes.py`](../sliderule/symbolic/inline_probes.py)):

1. **Compiled `XGrammar` (EBNF + JSON):** **`0.00 ms` (`0.0%`) TPOT overhead** (`6.22 ms` guided vs `6.22 ms` plain), `8/8 (100%)` valid CLI/JSON outputs (`154.5` EBNF / `152.8` JSON vs `154.9 tok/s` unconstrained).
2. **Domain-Seeded `SuffixDecoding`:** Pre-seed the suffix tree with structured reference schemas, path graphs, or CLI manuals (`2.09x` mean speedup, `172.4 -> 360.5 tok/s`, peaking at **`631.5 tok/s`** on document-graph links and `314.8 tok/s` on structured CLI commands).
3. **Collision-Safe Inline Micro-Probes (`[[probe:...]]>`):** Never use `stop=["|>"]` on models whose native chat template contains `<|content_thinking|>` tokens ending in `|>` (vLLM terminates immediately with `0/12` probes fired). Use SlideRule's collision-safe `[[probe:<kind> <args>]]>` delimiter with `stop=["]]>"]`: **`0.148 ms`** mean probe latency (`15/15` fired), lifting grounded accuracy from **`58.3%` (`7/12`) to `100.0%` (`12/12`, `+41.7 pp`)**.

Evidence: [`benchmarks/results/blackwell_rtx_pro_6000_engine_shootout.md`](../benchmarks/results/blackwell_rtx_pro_6000_engine_shootout.md).

---

## Recipe 2: Attention-Only `r=64` Multi-LoRA Serving Law (`66.78 MiB` BF16 Punica)

### The Serving Law

1. **NEVER post-hoc slice a joint MoE+attention LoRA.** In a jointly trained `r=32` MoE+attention LoRA (`3,090.80 MiB` / `3.02 GiB` safetensors), ~97.8% of adapter parameters sit in the routed experts. Dropping expert weights post-hoc leaves an unbalanced attention residual that scores **below the unadapted base model** (`7/45 -> 6/45` bare document-graph/governance; `37/45 -> 36/45` compact infrastructure triage).
2. **Train attention-only `r=64` (`alpha=128`) from scratch.** Targeting only the 5 Punica-supported attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_attn`) forces the full task update into attention layers, trains **`1.23x-1.35x` faster**, produces **`46.3x` smaller BF16 adapters (`66.78 MiB`)**, and retains **`96.7%-97.7%`** of full MoE+attention quality across primary held-out tool/triage suites (paired McNemar `p=1.000`; `88.0%` / `p=0.250` on secondary CLI ops; `102.6%` bare triage).

### Conversion & Multi-LoRA Serving Workflow

```bash
# 1. Convert trained-from-scratch attention-only r=64 adapter to BF16 vLLM Punica format
#    (Refuses joint MoE+attention checkpoints by default to prevent silent post-hoc slice collapse)
sliderule-lora-convert ./adapters/domain_attn_r64 ./adapters/domain_attn_r64_vllm

# 2. Serve quantized base + multiple 66.78 MiB Punica adapters with zero-stall hot-swap (-5.7 ms mean overhead)
vllm serve <quantized-base-model> \
  --enable-lora \
  --max-loras 4 \
  --max-lora-rank 64 \
  --lora-modules \
    cli_ops=./adapters/cli_ops_attn_r64_vllm \
    incident_triage=./adapters/triage_attn_r64_vllm \
    graph_audit=./adapters/graph_audit_attn_r64_vllm
```

Evidence: [`benchmarks/results/a100_attn_only_multilora_law.md`](../benchmarks/results/a100_attn_only_multilora_law.md) and [`sliderule/bench/lora_convert.py`](../sliderule/bench/lora_convert.py).

---

## Recipe 3: Hardened Evolutionary Context Optimization (Zero Weight Training)

When domain conventions evolve faster than weight retraining (or when serving a shared quantized base model), optimize a bounded `<= 2,000`-token orientation context brief using a strict leak-free protocol:

1. **Strict Dev / Blind-Test Separation:** Evolve strictly on a dedicated dev split (`4` stratified shards) and reserve the full held-out suites for a single one-shot blind test.
2. **Mutator Validation & Length Hardening:** Require schema-valid complete briefs with explicit compression retries and token-cap trims (`Qwen3.8-27B` mutator at `T=0.7`, `max_tokens=4400` achieved `13/13` valid calls, `0` fallbacks, `0` truncation rejections).
3. **Conformal Early-Exit Screening (`alpha=0.05`):** Reject dominated candidates after shard 1-3 whenever the conformal UCB falls below the current frontier threshold (`35.71%` early-exit rate, `0` audit false negatives, `1.309x` speedup, `23.61%` eval cost saved).
4. **Measured Outcome:** Monotonic dev lift **`+10.90` pts** (`bare 57.63 -> compact 73.84 -> evolved 84.741`, `1,889` tokens) yielding **`+3.28` pts (`87.69 -> 90.97`, `+4/-0` zero regressions, `0` truncations)** on the blind held-out looped MoE (`Inkling-2-Mini`) and **`0.9525`** cross-architecture transfer retention on dense `Qwen3.8-27B` (`86.65 / 90.97`).

Evidence: [`benchmarks/results/a100_evolutionary_context_opt.md`](../benchmarks/results/a100_evolutionary_context_opt.md).

---

## Recipe 4: Quantized KV (`K4/V4`) Split-K FlashDecode & `6-bit + CSR` Walsh-Hadamard `BW16` Findings

Empirical rules from auditing and benchmarking `Selenite-Qwen3.8-27B-Facet` (`400/400` real `BW16` tensors, `24.33B` weights) on `A100-SXM4-80GB`:

1. **Exact Scale Placement in Double-Sided Walsh-Hadamard Reconstruction:** Apply per-row `scales_f16` **outside** the row Walsh-Hadamard transform:
   ```text
   W_hat = (H_w @ lat @ H_w) * scales_f16 * s_out * s_in / gsr_diag
   ```
   Multiplying `scales_f16` inside `H_w` smears per-row scales across 64-row blocks; placing it outside cuts real `v_proj` max reconstruction error `3.75x` (`cos 0.9975 -> 0.9990`). Also reshape decoded dense non-2D tensors (such as `conv1d.weight` `[10240, 1, 4]`) to their canonical index shapes rather than flat archive frame headers.
2. **`6-bit + CSR` Eliminates Serial Huffman Inside 32 GB:** Across all 400 real `BW16` tensors (`std=8.694`, `5.1588 bpw` entropy), signed 6-bit (`[-31..+31]`) covers **`99.83%`** (`99.827%`) of `z_codes` with just `0.173%` CSR outliers, cutting total text-only VRAM from `32.51 GB` (unpacked `int8`, overflows 32 GB) to **`25.22 GB`** (`26.14 GB` multimodal) while keeping GEMV cosine at **`0.999992-0.999993`**.
3. **Split-K Quantized KV FlashDecode Needs Vectorized `uint32` Nibble Unpack:** Triton Split-K (`64` splits) beats unsplit Triton by **`3.26x`** (`88.32 ms` vs `288.11 ms` per layer at `128K`) and single-group CUDA (`<<<24, 256>>>`) by **`1.28x`** (`112.74 ms`) with **`0.0` FP32 max error**. Yet effective bandwidth plateaus at **`1.71 GB/s`** because scalar byte/nibble unpacking saturates integer ALU issue slots. Any production `K4/V4` kernel must pack and unpack **8 nibbles per `uint32` word** with vectorized bit shifts to approach HBM bandwidth.
4. **Domain-Weighted KL Calibration:** Real end-to-end exact full-vocab Forward KL vs BF16 `Qwen/Qwen3.8-27B` is `0.0426` overall (`0.0230` general prose, `0.0292` code), but **`0.0794` (`3.45x` general)** on rare domain identifiers (IPs, hostnames, CLI flags), motivating rare-token-weighted block-scale KL tuning.

Evidence: [`benchmarks/results/a100_splitk_kv_and_bw16_6bit_csr.md`](../benchmarks/results/a100_splitk_kv_and_bw16_6bit_csr.md) and [`benchmarks/results/blackwell_selenite_glcu_audit.json`](../benchmarks/results/blackwell_selenite_glcu_audit.json).
