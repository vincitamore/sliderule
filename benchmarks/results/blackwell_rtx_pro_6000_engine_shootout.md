# RTX PRO 6000 Blackwell (`sm_120`, 96 GB) Engine & 32 GB Cap Shootout

## 1. Multi-Engine Decode Throughput (`bs=1` across `0K-128K`, plus `bs=4/8` Aggregate)

| Engine / Model | 0K (tok/s) | 8K (tok/s) | 32K (tok/s) | 64K (tok/s) | 128K (tok/s) | 0K bs=4 / bs=8 agg | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp sm_120a` Inkling-2-Mini NVFP4 (base) | 117.7 (1.75x) | 113.5 (8.67x) | 106.6 (28.76x) | 97.9 (63.12x) | n/a | 287.1 / n/a | 21.3 GiB |
| `llama.cpp` Inkling-2-Mini + DSpark Q8_0 | 81.1 | 91.3 | 72.5 | 66.8 | n/a | spec 118.5 (67.1% acc) | 23.4 GiB |
| `vLLM 0.35.0` Inkling-2-Mini NVFP4 (base) | 160.9 (32.0x) | 152.2 (6.57x) | 135.7 (2.52x) | 118.8 (8.79x) | 95.8 | 306.6 / 264.9 | 93.3 GiB |
| `vLLM 0.35.0` Inkling-2-Mini + **DSpark (`k=7`)** | **325.8** (2.77x) | **311.9** | **264.9** (17.7x) | **246.5** (27.6x) | **176.0** | **426.5** / 149.9 (spec **418.1**) | 86.6 GiB |
| `vLLM 0.35.0` Inkling-2-Mini + **SuffixDecoding** | 194.1 | 205.4 | **288.1** (17.8x) | n/a | n/a | 212.0 / n/a | 85.8 GiB |
| `vLLM 0.35.0` **Qwen3.6-35B-A3B-NVFP4** | 268.6 | 256.7 | 218.2 | 186.6 (26.7x) | 143.1 (37.2x) | **667.0 / 1,161.4** | 91.7 GiB |
| `vLLM 0.35.0` **Qwen3.8-27B-NVFP4** | 63.1 | 62.8 | 59.4 (21.0x) | 55.3 (44.7x) | 48.8 (**121.8x**) | 220.6 / 433.0 | 92.3 GiB |

Prefix-cache speedups are shown in parentheses (`cold_ttft / warm_ttft`).

## 2. 32 GB Single-GPU Cap (`--gpu-memory-utilization 0.33 --kv-cache-dtype fp8 --max-num-seqs 8`)

| Model | Engine | Peak VRAM | FP8 KV Capacity | 0K | 8K | 32K | 64K | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen3.6-35B-A3B-NVFP4` | vLLM 0.35.0 | 32,287 MiB | **716,578 tok** | 268.7 | 267.7 | 247.8 | 227.4 (15.5x) | Zero slowdown vs 96 GB |
| `Qwen3.8-27B-NVFP4` | vLLM 0.35.0 | 32,315 MiB | **186,185 tok** | 63.3 | 62.3 | 59.5 | 55.5 (45.9x) | Zero slowdown vs 96 GB |
| `Inkling-2-Mini NVFP4` | vLLM 0.35.0 | ~31.3 GiB cap | 13,408 tok | blocked >=40K | n/a | n/a | n/a | 350% loop KV group padding bug (`13.96 GiB` min for 40K vs `11.07 GiB` avail); `llama.cpp` holds 64K in `20.8 GiB` |

## 3. Multi-LoRA Hot-Swap, Symbolic Decoding & Upstream Findings

- **Multi-LoRA Hot-Swap (Punica attention-only `35 MB` adapters):** `-5.7 ms` mean swap overhead (zero stall), `100%` domain parity across `base` (`153.8 tok/s`) and 3 domain adapters (`124.3 tok/s`), `396.5 tok/s` aggregate at `bs=4`.
- **Domain-Seeded vLLM `SuffixDecoding`:** `172.4 tok/s` (`2/4`) unseeded -> **`360.5 tok/s` (`3/4`, `2.09x`)** warm seeded, peaking at **`631.5 tok/s`** on structured knowledge-graph path tokens and `314.8 tok/s` on structured CLI commands.
- **Compiled `XGrammar`:** **`0.00 ms` (`0.0%`) TPOT overhead** (`6.22 ms` vs `6.22 ms`), `8/8` valid at `154.5` (EBNF) / `152.8` (JSON) vs `154.9 tok/s` unconstrained.
- **Inline Streaming Micro-Probes:** `7/12 (58.3%)` -> **`12/12 (100.0%, +41.7 pp)`** at **`0.148 ms`** mean probe latency (`15/15` probes fired).
- **Convex Simplex Logit Mixing & Long-Context Needle (`32K -> 64K -> 128K`):** lifts `Qwen3.8-27B-NVFP4` from `91.7%` to **`100.0%`** across `32K` (`36.0 ms`), `64K` (`69.1 ms`), and `128K` (`132.8 ms`); live logprob mixing cuts NLL by `-1.82 nats` (`73.8% -> 94.8%` top-1, KKT residual `< 2e-13`).
- **SGLang PR `#51926` on `sm_120`:** weights load in `2.10 s` (`17.87 GB`), `SWAKVPool` allocates `58.12 GB` (`1.27M` full + `126.8K` SWA tokens), but `--attention-backend triton` raises `AssertionError: Inkling2 requires FA4 attention` while `--attention-backend fa4` hangs `>240 s` on first `bs=8` decode graph capture (`sm_100` `tcgen05`/TMEM mismatch).
