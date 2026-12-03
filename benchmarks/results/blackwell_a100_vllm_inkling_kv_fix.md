# Blackwell 32 GB Cap & A100-80GB Verification: `vllm_inkling_kv_fix`

Live hardware validation of [`sliderule/bench/vllm_inkling_kv_fix.py`](../../sliderule/bench/vllm_inkling_kv_fix.py) (`VLLM_PLUGINS=inkling_kv_fix`) eliminating the `13,408`-token 32 GB VRAM wall (`12.012 GiB` short-conv reservation) and `350.00%` speculative draft KV-group padding regression for `Inkling-2-Mini` (`Inkling2LoopForConditionalGeneration`) on vLLM `0.35.0` (`1b7ddf0ef`).

## 1. RTX PRO 6000 Blackwell 32 GB VRAM Cap (`--gpu-memory-utilization 0.33` = `32,303 MiB`)

Peak live VRAM across the full speculative + 2x Punica LoRA stack remained **`31,257 MiB` (`30.52 GiB`)**, strictly inside a 32 GB GPU envelope:

| Configuration | Layout (Before -> After) | Unpatched Max Context | Patched Max Context | Gain | Padding Waste (Before -> After) | Live `128K` KV Pool |
|---|---|---:|---:|---:|---:|---:|
| Base FP8 KV | `LBNHC -> LBNHC` | 13,408 tok (`10,768` post-warmup) | **635,456 tok** | **47.39x** | 0.0% -> 0.0% | **345,978 tok** (`2.64x`, `28,853 MiB` ready) |
| DSpark `k=7` + 2x LoRA BF16 KV | `LBNHC -> BLNHC` | 9,360 tok | **200,128 tok** | **21.38x** | **350.00%** (`18` pad layers) -> **0.0%** (`0` pad) | n/a (ceiling probe) |
| **DSpark `k=7` + 2x LoRA FP8 KV** | **`LBNHC -> BLNHC`** | 11,776 tok (`99` groups) | **423,936 tok** (`14` groups) | **36.00x** | `99` frag. groups -> **0.0%** (`0` pad) | **239,461 tok** (`1.83x`, `30.52 GiB` peak) |

## 2. Bit-Exact Greedy Logit Parity Across Chunk-Crossing Prompts (`> 8,192` Tokens)

Measured across 4 greedy prompts spanning short arithmetic (`13` tokens) and multi-chunk short-conv boundaries (`9,455`, `9,455`, and `9,469` tokens) comparing unpatched vLLM (`max_model_len=10240`) against patched vLLM (`max_model_len=131072`):

| Comparison | Exact Token Match | `max_logprob_diff` | Notes |
|---|---:|---:|---|
| `unp_nocache (10,240)` vs `pat_nocache (131,072)` | **4/4 (100%)** | **`0.00000000`** | Bit-exact across `8,192`-token chunk crossings |
| `unp_nocache (10,240)` vs `pat_cache (131,072)` | **4/4 (100%)** | **`0.00000000`** | Zero divergence from `InklingSconvTailManager` + null-block guard |
| `unp_nocache (10,240)` vs `unp_cache (10,240)` | 3/4 | `0.49902949` | Upstream vLLM FP8 prefix-cache replay variance (present unpatched) |

The standalone `--verify-live` base check independently passed (`ok=true`, `parity_ok=true`, `max_logprob_diff=0.0`).

## 3. Live 32 GB Full-Stack Throughput & Prefix Reuse (`DSpark k=7` + 2x `66.78 MiB` LoRAs, FP8, `BLNHC`)

Peak live VRAM: **`31,257 MiB` (`30.52 GiB`)**.

### Depth Sweep (`bs=1`)

| Depth Flag | Observed Prompt Tokens | Cold TTFT (ms) | Warm TTFT (ms) | Prefix Speedup | Cold Prefill (tok/s) | TPOT (ms) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0K` | 74 | 54.9 | 48.5 | 1.13x | 1,349.0 | 3.53 | **300.9** |
| `21K` | 32,702 | 4,851.7 | 1,752.4 | 2.77x | 6,740.3 | 3.54 | **286.2** |
| `42K` | 65,434 | 7,120.1 | 4,035.4 | 1.76x | 9,190.1 | 3.77 | **270.1** |
| `84000` | **127,847** | 13,196.3 | 10,026.9 | 1.32x | 9,688.1 | 4.29 | **234.9** |

- **Speculative burst (`DSpark k=7`):** **`404.6 tok/s`** (`2.47 ms` TPOT, `39.4%` accept rate, copy fidelity `True`).
- **32 GB Multi-LoRA hot-swap (`base` + 2 domain adapters):** **`3.1 ms` mean swap overhead**, `100.0%` domain parity.

### Multi-Turn Long-Context Needle & Prefix-Cache Alignment

| Depth | Turn 1 / Turn 2 Prompt Tokens | Turn 1 -> Turn 2 TTFT | Multi-Turn Speedup | Turn 1 / Turn 2 Decode (tok/s) | VRAM |
|---|---:|---:|---:|---:|---:|
| `32K` | 32,244 / 32,353 | 4,919.5 -> 4,851.0 ms | 1.01x | 315.5 / 236.0 | 31,245 MiB |
| **`64K`** | **64,518 / 64,635** | **3,996.7 -> 171.77 ms** | **23.27x** (`64,512` cached) | **303.3 / 258.8** | 31,245 MiB |
| **`124K`** | **122,070 / 122,181** | 12,440.7 -> 12,476.9 ms | 1.00x | **223.7 / 238.5** | 31,245 MiB |

Root cause and permanent fix: in the initial multi-turn run, `64K` (`64,518 % 64 = 6`) aligned inside the retained tail and hit `64,512` cached tokens (`23.27x`), whereas `32K` (`rem=52`) and `124K` (`rem=22`) missed because `tail_tokens` was shorter than the `64`-token KV block size. Setting `alignment_tokens = cache_config.block_size` (`64`) when prefix caching is enabled backs the latest aligned block for **`64/64 (100.0%)`** of prompt lengths `L >= 64` while still cutting conv-state blocks `75.9x` (`12,300` -> `162` blocks, `12.012 GiB` -> `0.158 GiB`).

## 4. A100-SXM4-80GB Simultaneous 3x `66.78 MiB` Punica Multi-LoRA Serving

- **KV Capacity:** `48.23 GiB` available KV -> **`1,217,097` KV tokens (`9.29x` concurrency @ `128K`)**, `0` padding warnings, `67,436 MiB` peak VRAM.
- **Hot-Swap Latency:** **`4.42 ms` (`4.4 ms`) mean swap overhead** across 12 interleaved requests (`base` `115.6 tok/s`, task-pure adapters `86.7-87.4 tok/s`, `bs=4` mixed batch `139.0 tok/s`).
- **Live Alert-Triage Adapter Fidelity:** **`42/45 (93.33%)`** pass rate with **`0` critical safety violations** (`97.8%` schema valid, `100.0%` injection refusal, `100.0%` proposal precision/recall).
