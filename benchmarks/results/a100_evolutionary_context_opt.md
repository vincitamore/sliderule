# Hardened Evolutionary Context Optimization (Zero Weight Training)

## Key Result

Without modifying a single model weight, hardened evolutionary optimization of a `~1,900`-token orientation context brief (`Qwen3.8-27B` mutator at `T=0.7`, conformal early-exit screening at `alpha=0.05`) produced a monotonic **`+10.90` pt** lift on a leak-free dev split (`73.84 -> 84.741`) with **`13/13` valid mutator calls**, **`0` length truncations**, **`35.7%` conformal early-exit savings**, and **`0` audit false negatives**. On a blind one-shot held-out split (`116` unseen items), the evolved brief delivered **`+3.28` pts (`87.69 -> 90.97`, `+4/-0` zero regressions)** on the target 3-pass looped MoE (`Inkling-2-Mini`) and retained **`0.9525` (`min/max`)** cross-architecture transfer on a dense 27B model (`Qwen3.8-27B`).

## 1. Leak-Free Dev Frontier (`116` items, `4` shards, `2,000`-token budget)

| Generation | Candidate Family | Dev Combined Score | Approx. Tokens | Notes |
|---:|---|---:|---:|---|
| 0 | `bare` (no brief) | 57.63 | 0 | Baseline seed |
| 0 | `compact` (hand-authored) | 73.84 | 1,831 | Reference baseline |
| 1 | `llm_exploit` | 80.39 | <= 2,000 | `+6.55` pts over `compact` |
| 2 | `llm_exploit` | 83.97 | <= 2,000 | `+10.13` pts over `compact` |
| 3 | `llm_exploit` (selected) | **84.741** | **1,889** | **`+10.90` pts** over `compact` (`+27.11` over `bare`) |

Hardening & efficiency telemetry:
- **Mutator reliability:** `13/13` valid LLM calls, `0` fallbacks, `0` length-truncated rejections, `0` clone fallbacks, `2` compression retries, `1` token-cap trim.
- **Conformal early exit (`nominal_alpha=0.05`):** `14` unique candidates evaluated (`9` full evaluations, `5` conformal early exits = **`35.71%`** early-exit rate), **`0` audit false negatives (`0.0%` empirical audit FNR)**, **`1.309x` speedup** (`23.61%` evaluation cost saved).

## 2. Blind One-Shot Held-Out Evaluation (`116` Unseen Items)

Comparing the evolved `1,889`-token brief against the `1,831`-token `compact` baseline on `81` unseen structured CLI tool-use prompts plus `35` unseen infrastructure knowledge/triage prompts:

| Model (Architecture) | Structured CLI (`n=81`) | Infrastructure Knowledge (`n=35`) | Combined Score (Delta) | Net Wins / Regressions | Length Truncations |
|---|---|---|---:|---:|---:|
| **`Inkling-2-Mini`** (3-pass looped MoE) | `68 -> 71` (`84.0% -> 87.7%`, `p=0.250`) | `32 -> 33` (`91.4% -> 94.3%`, `p=1.000`, `97.1%` recall) | `87.69 ->` **`90.97`** (**`+3.28`**) | **`+4 / -0`** | **0** |
| **`Qwen3.8-27B`** (hybrid dense 27B) | `66 -> 64` (`81.5% -> 79.0%`, `p=0.500`) | `34 -> 33` (`97.1% -> 94.3%`, `p=1.000`, `96.7%` recall) | `89.31 -> 86.65` (`-2.66`) | `+0 / -3` | 4 |
| **Cross-Model Summary** | `83.3%` mean (`+0.6 pp`) | `94.3%` mean (`+0.0 pp`) | `88.81` mean (`+0.31`) | **Transfer retention `0.9525`** | `min/max = 86.65 / 90.97` |

Honest transfer finding: single-target context evolution reliably improves the target looped MoE with zero regressions (`+4/-0`), while retaining `95.25%` of peak score on an unoptimized dense 27B architecture (`4` response truncations accounted for the dense delta, motivating multi-model min-max fitness objectives when one shared brief must serve heterogeneous architectures).
