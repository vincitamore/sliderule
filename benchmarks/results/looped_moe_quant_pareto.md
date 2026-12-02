# Looped-MoE Quantization Speed-vs-KL-vs-Size Pareto Frontier (`Inkling-2-Mini`)

| Build | Size (GB) | BPW | 32 GB KV Headroom | OOD KL | Top-1 (%) | Decode (tok/s) | Prompt (tok/s) | Pareto 3D |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`looped-3.8bpw-tuned`** | 12.30 | 3.77 | 19.2 GB | **0.14581** | **88.67** | 76.35 | 2,352.9 | **YES** |
| **`looped-3.2bpw-scale`** | 10.35 | 3.17 | 21.1 GB | 0.20605 | 86.19 | 76.68 | 2,463.0 | **YES** |
| `looped-3.2bpw-pv` | 10.35 | 3.17 | 21.1 GB | 0.20919 | 85.94 | 74.96 | 2,110.9 | no |
| **`looped-2.6bpw-init`** | 8.39 | 2.58 | 23.1 GB | 1.49394 | 70.48 | **79.19** | 2,416.2 | **YES** |

Key result: sensitivity-guided MCKP allocation at `3.8 bpw` (`12.30 GB`, leaving `19.2 GB` VRAM headroom on a 32 GB GPU) cuts OOD KL by **`-30.3%`** vs `3.2 bpw` PV (`-29.2%` vs `3.2 bpw` scale-tuned) at only `-0.33` (`-0.4`) `tok/s` decode cost while enforcing the `ncols=1152` `QK <= 64` invariant on `ffn_down_exps.weight` and protecting `attn_sink_proj`/`conv_proj` in BF16.
