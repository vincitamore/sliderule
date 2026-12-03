# A100-SXM4-80GB Compiled GDN Associative RAM, Exact `bf16` SwiGLU Guards & Honest Falsification Ledger

Live A100-SXM4-80GB proofs separating what genuinely delivers zero-retrain recall and serving efficiency from appealing hypotheses that fail matched-parameter controls.

## 1. PROMOTED: Structured Differential `(12,4)` GDN Associative RAM + Exact `bf16` SwiGLU Guards (`PASS 7/7`)

Evaluated on live `Qwen/Qwen3.5-0.8B` (hooked at layer `12`, `d_base=1024`, `d_sym=128`, `bridge_rank=32`, **`92,141` trainable params**, `8,284` frozen compiled params, **`0.3478 MiB`** VRAM, `400` training steps across `20` counterfactual tables with `50` train keys and `50` strictly disjoint unseen eval keys):

| Arm (`Qwen/Qwen3.5-0.8B`) | Trainable Params | Step-0 Diff | Unseen 50-Key Hot-Swap Recall | Binomial `p` | Infer-Scrambled Control | Compiled `bf16` Guards | Critical Safety Errors | OOD KL | Reload Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Compiled Differential `(12,4)` GDN RAM** | **92,141** | **`0.0`** | **`50/50 (100.0%)`** | **`6.22e-61`** | `5/50 (10.0%)` | **`16/16 (100.0%)`** | **`0`** | **`0.000804`** | **`63.34 ms`** |
| Matched-Param Trained Randomized-RAM Control | 92,141 | `0.0` | `2/50 (4.0%)` | `0.828` | `2/50 (4.0%)` | `16/16 (100.0%)` | `0` | `0.000901` | `63.61 ms` |

- **All `7/7` promotion gates passed:** exact `0.0` step-0 identity, `100.0%` unseen zero-retrain multi-digit hot-swap recall vs `4.0%` matched-param trained control and `10.0%` inference-scrambled control, `16/16` exact `bf16` SwiGLU guard compliance (`0` critical violations), and `ood_kl = 0.000804 <= 0.01`.
- **Sub-1 MiB footprint across model scales (CUDA audit):** `0.3478 MiB` (`Qwen3.5-0.8B`), `0.4767 MiB` (`Qwen3.6-35B-A3B`, `d_base=2048`), and `0.8634 MiB` (`Qwen3.8-27B`, `d_base=5120`), with exact `0.0` step-0 diff on all `6/6` fp32/bf16 presets.

---

## 2. Honest Negative & Hold Ledger (Preventing Wasted Compute)

Every row below ran live on A100-80GB with leak-free fences and matched controls:

### 1. Unstructured Mid-Network Hash-Embedding Residual Injection (`RETIRE`)

- **Setup:** Live `Inkling-2-Mini` (`blk.6`), `240` train / `96` unseen swapped-table counterfactual SFT episodes (`120` steps, `1.72 ms` hot-reload).
- **Measured Result:** Typed hash residual **`19/96 (19.79%)`** vs matched static LoRA **`19/96 (19.79%)`** (paired McNemar `9 vs 9, p=1.000`) vs random-hash negative control **`17/96 (17.71%)`** (`9 vs 7, p=0.8036`).
- **Takeaway:** Unstructured single-layer mid-network hash residuals do not break static memorization under full-sentence SFT. Use structured differential binary encoding + compiled GDN associative RAM (`50/50 = 100.0%` above) instead.

### 2. Continual Pretraining (CPT) Capacity Boundary: Full MoE `MXFP8` vs `0.13%` Attention-Only LoRA (`ESTABLISHED LAW`)

| Adaptation Strategy (`Inkling-2-Mini`) | Footprint | CLI Tool-Use (Compact / Bare) | Infrastructure Topology QA | Alert Triage | Cross-Tool Recovery |
|---|---:|---:|---:|---:|---:|
| Attention-Only `r=64` LoRA crammed with raw CPT+SFT | `66.78 MiB` (`0.13%`) | **`9/81 (11.1%)`** / `6/81 (7.4%)` | `25/35 (71.4%)` | n/a | `15/45 (33.3%)` |
| **Full MoE+Attn `r=32` CPT -> SFT exported to `MXFP8`** | `29.08 GB` (`993,838` KV tok) | **`71/81 (87.7%)`** / `59/81 (72.8%)` | **`31/35 (88.6%)`** (`93.3%` recall) | n/a | `18/45 (40.0%)` |
| **Task-Pure Attention-Only `r=64` Punica LoRA (no CPT)** | **`66.78 MiB`** (`0.13%`) | n/a | n/a | **`42/45 (93.3%)`** (`0` crit) | n/a |

- **Takeaway:** Raw factual continual pretraining requires full MoE FFN weight capacity (`+76.5 pp` on CLI tool-use and `+17.1 pp` on topology QA over cramming CPT into `0.13%` attention-only weights). Put factual CPT in full MoE weights (`MXFP8` / GGUF) and keep `66.78 MiB` attention-only Punica LoRAs strictly task-pure (`93.3%` alert triage at `3.1-4.4 ms` hot-swap).

### 3. Post-Hoc Domain-Weighted KL Scale Tuning on Locked `BW16` Lattice Weights (`RETIRE`)

- **Setup:** Differentiable tuning of all `400` `BW16` projections (`383,008,768` continuous `scales_f16` + `gsr_diag` parameters, discrete lattice frozen, non-simultaneous teacher `55.12 GB` / student `82.89 GB` VRAM, strict FP16 scale re-snap before evaluation) on `Selenite-Qwen3.8-27B-Facet`.
- **Measured Result:** `lr=1e-2` (`80` steps) diverged (`overall KL 0.0319 -> 0.5832`, `rare-domain KL 0.0816 -> 0.9316`). Converged `lr=3e-4` (`48` steps, train loss `0.0386 -> 0.0244`, top-1 `92.42% -> 93.37%`) still failed held-out KL (**`rare-domain KL = 0.0846`**, `general KL = 0.0282 > 0.025`) and tied untuned `BW16` on live vLLM CLI tool-use (**`63/81 = 77.8%`**, `54/81 = 66.7%` bare; topology QA `32/34 valid = 94.1%`), trailing smaller and faster `Q4_K_XL` (**`85.2%`**).
- **Takeaway:** Keep the vectorized `uint32` Hadamard 4-bit KV kernel (`191x`), and retire `BW16` lattice weights on `Qwen3.8-27B`.

### 4. Zero-Init Recurrent Loop Adapter Retrofit (`T=1..3`) at Short SFT Budgets (`HOLD FOR RLVR`)

- **Setup:** Live A100 showdown on `Qwen/Qwen3.6-35B-A3B` NF4 (`layers [16..27]` recurrent core, `100` SFT steps, `27` unseen blind-eval items / `1,539` tokens, peak VRAM **`69.66 GB`** loop vs **`68.18 GB`** flat control, `74.33` vs `73.41 MiB` checkpoint).
- **Mechanical Pass:** Exact **`0.0`** pre- and post-training Loop-1 (`T=1`) identity, **`0.0013%`** parameter parity (`19,210,241` loop vs `19,209,984` flat control), and pass-isolated hybrid KV/GDN cache `top1_exact_match=true` across `T=1/2/3`.
- **Quality Outcome:** `T=2` cut blind NLL from `2.4132 -> 1.5285` (`-0.8848` nats, top-1 `63.61% -> 75.37%`; `T=3` `1.5608`, adaptive exit `1.8494` at `1.81` passes), **yet matched-parameter flat `T=1` LoRA beat it on every split** (**`1.3992` NLL / `77.26%` top-1**: `multi_hop 0.0554 vs 0.1781`, `domain_ops 2.5604 vs 2.6782`, `general_replay 1.8009 vs 1.9699`) while decoding **`1.35x` faster (`4.05` vs `2.99 tok/s`)** with zero serving plugin.
- **Takeaway:** Short SFT budgets favor flat LoRA; hold recurrent loop retrofits for RLVR / test-time compute scaling.

### 5. Canonical BPE Structural Mask + Compact `Floor-PoE` Decoding (`PROMOTE MASK + COMBINER / HOLD 5-EXPERT MIX`)

- **Canonical BPE Structural Mask:** **`0` violations** across every live model stream tested: `Qwen3.8-27B` held-out (`38` masked illegal tokens, `0.308 ms/tok`), `Qwen3.8-27B` disjoint corpus (`743` masked tokens across `4,031` tokens), and `Qwen3.6-35B-A3B` live JSON/CLI generation (`13` masked tokens across `57` tokens).
- **Compact `Floor-PoE` 5-Expert Mixing (`4,031` disjoint tokens):** Reduced overall NLL **`-1.94%`** over plain suffix+simplex (`2.6693 -> 2.6175`; rare-ID NLL `2.0402 -> 2.0098`, `-1.49%`, `z=+2.046`), but missed the `>= 15%` rare-ID bar (`+0.0030` general drift, `0.840 ms/tok` CPU). Promote zero-violation BPE masking and `Floor-PoE`; hold 5-expert CPU mixing unless rare-ID domain shift is severe.
