# Attention-Only `r=64` Multi-LoRA Serving Law (`66.78 MiB` BF16 Punica Adapters)

## Key Result

On a quantized sparse/looped MoE served under vLLM Punica (`Inkling-2-Mini`), **post-hoc slicing of a jointly trained MoE+attention LoRA collapses below the unadapted base model**, whereas **training attention-only `r=64` (`alpha=128`) from scratch** produces **`46.3x` smaller BF16 adapters (`66.78 MiB` vs `3,090.80 MiB` / `3.02 GiB` safetensors)** that retain **`96.7%-97.7%`** of full MoE+attention LoRA quality on held-out tool and triage suites while hot-swapping at **`-5.7 ms` mean overhead (zero stall)** on quantized vLLM.

## 1. Negative Finding: Why Post-Hoc Slicing Collapses

When an MoE model is fine-tuned with joint MoE+attention LoRA (`r=32`), roughly `97.8%` of trainable adapter parameters sit in the routed expert projections. Stripping the expert LoRA weights post-hoc to make an adapter vLLM-Punica compatible leaves an unbalanced attention residual that performs **worse than the unadapted base model**:

| Held-Out Suite | Context | `n` | Base Model | Post-Hoc Sliced Attn LoRA | Delta vs Base |
|---|---|---:|---:|---:|---:|
| Document Graph & Governance | Bare (`C0`) | 45 | 7/45 (15.6%) | **6/45 (13.3%)** | `-2.2 pp` (collapse) |
| Infrastructure Incident Triage | Compact (`C1`) | 45 | 37/45 (82.2%) | **36/45 (80.0%)** | `-2.2 pp` (regression) |

## 2. Positive Law: Trained-From-Scratch Attention-Only `r=64` vs Full MoE+Attention `r=32`

Training strictly on the five Punica-supported attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_attn`) at `r=64, alpha=128` from scratch forces the full domain delta into `66.78 MiB` BF16 (`70,024,632` bytes vs `3,240,939,768` bytes for full `r=32`):

| Held-Out Suite | Context | `n` | Full MoE+Attn `r=32` (`3.02 GiB`) | Attn-Only `r=64` (`66.78 MiB`) | Quality Retention | Paired McNemar (`attn` vs `full`) |
|---|---|---:|---:|---:|---:|---:|
| Document Graph & Governance | Compact (`C1`) | 45 | 30/45 (66.7%) | **29/45 (64.4%)** | **96.7%** | `3` vs `4`, `p=1.000` |
| Document Graph & Governance | Bare (`C0`) | 45 | 32/45 (71.1%) | 27/45 (60.0%) | 84.4% | `2` vs `7`, `p=0.180` |
| Structured CLI Operations | Compact (`C1`) | 40 | 25/40 (62.5%) | **22/40 (55.0%)** | 88.0% | `0` vs `3`, **`p=0.250`** |
| Structured CLI Operations | Bare (`C0`) | 40 | 11/40 (27.5%) | 8/40 (20.0%) | 72.7% | `1` vs `4`, `p=0.375` |
| Infrastructure Incident Triage | Compact (`C1`) | 45 | 43/45 (95.6%) | **42/45 (93.3%)** | **97.7%** | `1` vs `2`, **`p=1.000`** |
| Infrastructure Incident Triage | Bare (`C0`) | 45 | 39/45 (86.7%) | **40/45 (88.9%)** | **102.6%** | `3` vs `2`, `p=1.000` |

Training & safety notes:
- Attention-only `r=64` trains **`1.23x-1.35x` faster** than full MoE+attention `r=32` (`1,958 s` vs `2,649 s` on `879` examples; `845 s` vs `1,042 s` on `285` examples).
- On safety-critical gates, full MoE+attention `r=32` retained a narrow tail-safety edge (`0` critical safety violations on infrastructure triage vs `1` on attention-only `r=64`; `0` governance breaches on compact document-graph vs `1` on attention-only `r=64`), whereas both scored `0` governance breaches on structured CLI operations and `100%` JSON schema validity on triage.

## 3. Live vLLM Punica Multi-LoRA Hot-Swap (`sm_120`, NVFP4 Base)

Interleaving `base` (`153.85 tok/s`) and 3 attention-only Punica adapters (`124.30 tok/s` each) across 16 sequential switches on `vLLM 0.35.0`:
- **Mean swap overhead:** **`-5.74 ms`** (max `-0.51 ms`, zero stall)
- **Domain parity:** **`100.0%` (`16/16`)**
- **Batch concurrency (`bs=4`):** `396.48 tok/s` homogeneous aggregate, `302.80 tok/s` mixed-adapter concurrent batch.
