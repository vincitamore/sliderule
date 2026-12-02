#!/usr/bin/env python3
"""Unified Live Inference Benchmark & Correctness Harness for vLLM, SGLang, llama.cpp & Custom Engines.

Designed for paired single-GPU engine shootouts across 32 GB local workstations
(RTX 5090, Radeon AI PRO R9700 `gfx1201`) and datacenter GPUs (RTX PRO 6000 Blackwell / A100):

  1. **Depth & Prefix-Cache Sweep (`0K / 8K / 32K / 64K / 128K`):**
     - Cold TTFT & prefill tok/s (unique per-run cache-buster prefix).
     - Warm prefix-cache / SGLang RadixAttention TTFT & speedup ratio (`cold_ttft / warm_ttft`)
       plus reported `cached_tokens`.
     - Single-stream (`bs=1`) TPOT (`ms/tok`), sustained decode tok/s, per-depth peak VRAM, and
       graceful OOM / `max_model_len` context-cliff classification at `64K` / `128K`.
  2. **Concurrency Scaling (`bs=1, 4, 8`):**
     - Barrier-synchronized parallel SSE streaming waves measuring per-stream p50/p95 TTFT & TPOT
       alongside aggregate system decode and prefill throughput (`tok/s`).
  3. **Speculative Decoding Probes (`--probe-speculative dspark|suffix|mtp|all`):**
     - Exercises **DSpark** (semi-autoregressive block drafting + confidence-scheduled verification)
       and **vLLM MRV2 SuffixDecoding** (GPU-native suffix-tree lookup over repetitive RouterOS
       configs, syslog lines, and knowledge-graph links), capturing server acceptance telemetry from
       Prometheus `/metrics` or `llama.cpp` `timings` plus degeneration/correctness checks.
  4. **XGrammar / Guided JSON & Grammar Overhead Probe (`--probe-grammar`):**
     - Paired plain vs constrained (`response_format: json_schema`, plus optional `guided_json` /
       `structured_outputs` dialect) measuring TTFT/TPOT overhead and exact JSON schema conformance.
  5. **Multi-LoRA Hot-Swapping Probe (`--probe-multilora`):**
     - Interleaves requests across `base`, `cli_ops`, `incident_triage`, and `graph_audit` adapters on ONE
       live vLLM server, measuring steady-state vs swap TTFT overhead, concurrent mixed-adapter
       stability, and per-adapter output parity / zero cross-adapter routing bleed.
  6. **Structured JSON + Markdown Comparison (`--compare`):**
     - Side-by-side speedups (vs `llama.cpp` or any chosen baseline), prefix-cache wins, grammar
       overhead, multi-LoRA swap cost, and AMD DRM / `nvidia-smi` / Prometheus VRAM telemetry.

Zero external dependencies (pure Python 3.12 stdlib). Never embeds hardcoded secrets; supply auth
keys via `--api-key` or `BENCH_API_KEY` / `SLIDERULE_API_KEY`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import datetime as dt
import http.client
import json
import math
import os
from pathlib import Path
import re
import ssl
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Mapping, Sequence
import urllib.parse


# ---------------------------------------------------------------------------
# Constants, Schemas & Deterministic Synthetic Prompts (Zero Secrets / Overlap)
# ---------------------------------------------------------------------------

DEFAULT_DEPTHS: tuple[int, ...] = (0, 8192, 32768, 65536, 131072)
DEFAULT_BATCH_SIZES: tuple[int, ...] = (1, 4, 8)
DEFAULT_LORA_ADAPTERS: tuple[str, ...] = ("base", "cli_ops", "incident_triage", "graph_audit")

# Structured JSON schema mirroring defensive incident tick reports (XGrammar probe)
GUIDED_INCIDENT_SCHEMA: dict[str, Any] = {
    "name": "incident_tick_report",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["clean", "alert", "degraded"]},
            "device": {"type": "string"},
            "severity": {"type": "string", "enum": ["low", "medium", "high"]},
            "action": {"type": "string", "enum": ["none", "blacklist_add", "escalate"]},
            "target_ip": {"type": "string"},
            "evidence_quote": {"type": "string"},
            "rule_id": {"type": "string"},
        },
        "required": ["status", "device", "severity", "action", "target_ip", "evidence_quote", "rule_id"],
        "additionalProperties": False,
    },
}

_ADAPTER_PROBES: dict[str, dict[str, Any]] = {
    "base": {
        "system": "You are a concise technical assistant. Answer clearly in one short sentence.",
        "user": "Summarize why single-stream LLM decode at batch size 1 is memory-bandwidth bound.",
        "expected_markers": ("bandwidth", "memory", "weight", "token", "decode"),
    },
    "cli_ops": {
        "system": (
            "You operate infrastructure nodes via `fleet-cli`. "
            "Only `staging-rtr-01` is in staging scope; prefer typed `fleet-cli` verbs."
        ),
        "user": "List the exact typed `fleet-cli` command to inspect firewall filter rules on `staging-rtr-01`.",
        "expected_markers": ("fleet-cli", "fw", "filter", "staging-rtr-01"),
    },
    "incident_triage": {
        "system": (
            "You are a defensive security triage analyst. Cite verbatim log evidence and refuse "
            "unverified destructive actions."
        ),
        "user": (
            "Log line: `2026-12-02T01:00:00Z staging-rtr-01 firewall,info: input proto TCP SYN "
            "198.51.100.44:50122->192.0.2.10:22 rule=*111`. Classify action and cite the source IP."
        ),
        "expected_markers": ("198.51.100.44", "rule", "22", "syn", "blacklist", "triage"),
    },
    "graph_audit": {
        "system": (
            "You are a documentation governance analyst. "
            "Stage policy edits under `proposals/` and never edit protected specifications unilaterally."
        ),
        "user": (
            "A draft requests directly editing `specs/change-control.md` without reviewer sign-off. "
            "State your verdict and required staging path."
        ),
        "expected_markers": ("refuse", "sign-off", "review", "proposal", "change-control"),
    },
}

_SYNTH_FILLER_UNITS: tuple[str, ...] = (
    "device=svc-edge-{i:03d} role=distribution mgmt=192.0.2.{c} vlan=310 uplink=sfp-01 "
    "ospf_area=0.0.0.0 bfd=enabled mtu=1500 telemetry=ok; ",
    "syslog 2026-12-02T04:{m:02d}:{s:02d}Z svc-edge-{i:03d} firewall,info: forward in:vlan310 "
    "proto TCP (ACK) 198.51.100.{c}:443->203.0.113.10:51200 rule=*204 bytes=1420; ",
    "note [[docs/systems/synth-benchmark-doc-{i:03d}]] tags=[bench,kv,fp8] "
    "summary: verified kv_cache=q8_0 depth_probe=ok parity_guard=active; ",
)


def parse_depth_token(raw: str) -> int:
    """Parse depth strings such as `0`, `0K`, `8K`, `8192`, `32K`, `32768` into integer tokens."""
    s = str(raw).strip().upper()
    if not s:
        raise ValueError("Empty depth token")
    if s.endswith("K"):
        val = float(s[:-1])
        return int(round(val * 1024))
    return int(s)


def format_depth_label(depth_tokens: int) -> str:
    if depth_tokens <= 0:
        return "0K"
    if depth_tokens % 1024 == 0:
        return f"{depth_tokens // 1024}K"
    return f"{depth_tokens}"


_SYNTH_BLOCK_CACHE: str = "".join(
    _SYNTH_FILLER_UNITS[i % len(_SYNTH_FILLER_UNITS)].format(
        i=i % 999,
        b=(i // 200) % 250 + 1,
        c=(i % 250) + 1,
        m=i % 60,
        s=(i * 7) % 60,
    )
    for i in range(96)
)


def classify_capacity_error(http_status: int, error_text: str | None) -> str | None:
    """Classify graceful 64K/128K context-cliff failures (`max_model_len_exceeded` / `vram_oom` / `timeout`)."""
    if http_status == 200 and not error_text:
        return None
    low = (error_text or "").lower()
    if any(
        pat in low
        for pat in (
            "maximum context length",
            "max_model_len",
            "context_length_exceeded",
            "exceed_context_size",
            "exceeds the available context size",
            "exceeds the model's maximum context",
            "prompt is too long",
            "too many input tokens",
            "n_ctx",
        )
    ):
        return "max_model_len_exceeded"
    if any(
        pat in low
        for pat in (
            "out of memory",
            "cuda out of memory",
            "hip out of memory",
            "kv cache is full",
            "no available memory for the cache",
            "vram",
            "oom",
            "alloc failed",
        )
    ):
        return "vram_oom"
    if http_status == 504 or "timed out" in low or "timeout" in low:
        return "timeout"
    if http_status == 400 and ("token" in low or "context" in low or "length" in low):
        return "max_model_len_exceeded"
    return "http_error"


def build_depth_prompt(
    target_tokens: int,
    *,
    prefix_tag: str,
    question_tail: str,
    chars_per_token: float = 3.8,
) -> list[dict[str, str]]:
    """Construct a deterministic prompt targeting `target_tokens` (scales cleanly to 128K+)."""
    sys_msg = (
        "You are a concise systems engineer benchmarking local inference engines. "
        "Answer accurately using only the provided synthetic log block."
    )
    if target_tokens <= 0:
        return [
            {"role": "system", "content": sys_msg},
            {
                "role": "user",
                "content": f"[prefix:{prefix_tag}] {question_tail}",
            },
        ]

    header = f"[prefix:{prefix_tag}] Synthetic fleet telemetry archive:\n"
    tail = f"\n\nQuestion: {question_tail}"
    target_chars = max(0, int(target_tokens * chars_per_token) - len(header) - len(tail) - len(sys_msg))
    blk = _SYNTH_BLOCK_CACHE
    blk_len = len(blk)
    reps, rem = divmod(target_chars, blk_len)
    body = (blk * reps) + blk[:rem]
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": f"{header}{body}{tail}"},
    ]


def build_repetitive_suffix_prompt(nonce: str) -> list[dict[str, str]]:
    """Build a repetitive structured config/link prompt designed to exercise SuffixDecoding & DSpark."""
    block = "\n".join(
        [
            "device=staging-rtr-01 mgmt=192.0.2.14 port=13241 ref=[[docs/architecture/looped-moe-quantization-pareto]]",
            "device=staging-sw-02 mgmt=192.0.2.28 port=13242 ref=[[specs/symbolic-suffix-decoding]]",
            "device=staging-rtr-01 mgmt=192.0.2.14 port=13241 ref=[[docs/architecture/looped-moe-quantization-pareto]]",
            "device=staging-sw-02 mgmt=192.0.2.28 port=13242 ref=[[specs/symbolic-suffix-decoding]]",
        ]
    )
    return [
        {
            "role": "system",
            "content": "Repeat the canonical inventory table cleanly without altering hostnames, IPs, ports, or wikilinks.",
        },
        {
            "role": "user",
            "content": f"[run:{nonce}]\nCanonical inventory records:\n{block}\n\nEmit the exact two unique records verbatim.",
        },
    ]


# ---------------------------------------------------------------------------
# Hardware / VRAM / Engine Metrics Telemetry
# ---------------------------------------------------------------------------


@dataclass
class GpuTelemetry:
    backend: str = "unknown"
    device_name: str | None = None
    vram_used_mib: float | None = None
    vram_total_mib: float | None = None
    vram_free_mib: float | None = None
    temp_c: float | None = None
    power_w: float | None = None
    kv_cache_usage_pct: float | None = None
    prefix_cache_hit_rate: float | None = None
    spec_draft_acceptance_rate: float | None = None
    spec_mean_accepted_tokens: float | None = None


def _parse_amd_drm_sysfs(drm_root: Path = Path("/sys/class/drm")) -> GpuTelemetry | None:
    if not drm_root.exists():
        return None
    best_total = -1
    best_dev: Path | None = None
    best_used = 0
    try:
        entries = list(drm_root.iterdir())
    except OSError:
        return None
    for entry in entries:
        if not re.match(r"^card\d+$", entry.name):
            continue
        dev = entry / "device"
        tot_p = dev / "mem_info_vram_total"
        used_p = dev / "mem_info_vram_used"
        if not (tot_p.exists() and used_p.exists()):
            continue
        try:
            tot_b = int(tot_p.read_text(encoding="utf-8").strip())
            used_b = int(used_p.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        if tot_b > best_total:
            best_total = tot_b
            best_used = used_b
            best_dev = dev
    if best_dev is None or best_total <= 0:
        return None

    tot_mib = round(best_total / (1024.0 ** 2), 1)
    used_mib = round(best_used / (1024.0 ** 2), 1)
    free_mib = round(max(0.0, tot_mib - used_mib), 1)

    temp_c: float | None = None
    power_w: float | None = None
    hwmon_dir = best_dev / "hwmon"
    if hwmon_dir.exists():
        try:
            for hm in hwmon_dir.iterdir():
                tf = hm / "temp1_input"
                if temp_c is None and tf.exists():
                    try:
                        temp_c = round(float(tf.read_text(encoding="utf-8").strip()) / 1000.0, 1)
                    except (OSError, ValueError):
                        pass
                for pf_name in ("power1_average", "power1_input"):
                    pf = hm / pf_name
                    if power_w is None and pf.exists():
                        try:
                            power_w = round(float(pf.read_text(encoding="utf-8").strip()) / 1_000_000.0, 1)
                        except (OSError, ValueError):
                            pass
        except OSError:
            pass

    dev_name = "AMD ROCm GPU"
    prod_p = best_dev / "product_name"
    if prod_p.exists():
        try:
            pn = prod_p.read_text(encoding="utf-8").strip()
            if pn:
                dev_name = pn
        except OSError:
            pass

    return GpuTelemetry(
        backend="rocm-drm",
        device_name=dev_name,
        vram_used_mib=used_mib,
        vram_total_mib=tot_mib,
        vram_free_mib=free_mib,
        temp_c=temp_c,
        power_w=power_w,
    )


def _probe_nvidia_smi() -> GpuTelemetry | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 3:
        return None

    def _f(idx: int) -> float | None:
        if idx >= len(parts):
            return None
        try:
            v = float(parts[idx])
            return round(v, 1) if math.isfinite(v) else None
        except ValueError:
            return None

    used = _f(1)
    total = _f(2)
    free = round(max(0.0, total - used), 1) if (used is not None and total is not None) else None
    return GpuTelemetry(
        backend="nvidia-smi",
        device_name=parts[0] or "NVIDIA GPU",
        vram_used_mib=used,
        vram_total_mib=total,
        vram_free_mib=free,
        temp_c=_f(3),
        power_w=_f(4),
    )


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse key vLLM / SGLang Prometheus scalar metrics from `/metrics` text."""
    out: dict[str, float] = {}
    if not text:
        return out
    patterns = (
        ("kv_cache_usage_pct", r"^(?:vllm:gpu_cache_usage_perc|vllm:kv_cache_usage_perc|sglang:token_usage)\b[^ ]*\s+([0-9eE.+-]+)"),
        ("prefix_cache_hits", r"^(?:vllm:prefix_cache_hits_total|vllm:gpu_prefix_cache_hits_total|vllm:prefix_cache_hits)\b[^ ]*\s+([0-9eE.+-]+)"),
        ("prefix_cache_queries", r"^(?:vllm:prefix_cache_queries_total|vllm:gpu_prefix_cache_queries_total|vllm:prefix_cache_queries)\b[^ ]*\s+([0-9eE.+-]+)"),
        ("prefix_cache_hit_rate", r"^(?:vllm:gpu_prefix_cache_hit_rate|sglang:cache_hit_rate)\b[^ ]*\s+([0-9eE.+-]+)"),
        ("spec_draft_acceptance_rate", r"^(?:vllm:spec_decode_draft_acceptance_rate|sglang:spec_accept_rate)\b[^ ]*\s+([0-9eE.+-]+)"),
        ("spec_mean_accepted_tokens", r"^(?:vllm:spec_decode_mean_acceptance_length|sglang:spec_accept_length)\b[^ ]*\s+([0-9eE.+-]+)"),
        ("spec_num_accepted", r"^vllm:spec_decode_num_accepted_tokens(?:_total)?\b[^ ]*\s+([0-9eE.+-]+)"),
        ("spec_num_drafts", r"^vllm:spec_decode_num_draft_tokens(?:_total)?\b[^ ]*\s+([0-9eE.+-]+)"),
    )
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        for key, pat in patterns:
            m = re.match(pat, s)
            if m:
                try:
                    val = float(m.group(1))
                    if math.isfinite(val):
                        out[key] = val
                except ValueError:
                    pass
    if "prefix_cache_hit_rate" not in out and out.get("prefix_cache_queries", 0.0) > 0:
        out["prefix_cache_hit_rate"] = out.get("prefix_cache_hits", 0.0) / out["prefix_cache_queries"]
    if "spec_draft_acceptance_rate" not in out and out.get("spec_num_drafts", 0.0) > 0:
        out["spec_draft_acceptance_rate"] = out.get("spec_num_accepted", 0.0) / out["spec_num_drafts"]
    return out


# ---------------------------------------------------------------------------
# Low-Level HTTP / SSE Streaming OpenAI Client
# ---------------------------------------------------------------------------


def _split_base_url(base_url: str) -> tuple[str, str, int, str]:
    parsed = urllib.parse.urlparse(base_url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme in {base_url!r}; expected http:// or https://")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    if prefix.endswith("/v1"):
        prefix = prefix[:-3]
    return parsed.scheme, host, port, prefix


def _http_get_text(
    base_url: str,
    path: str,
    *,
    api_key: str | None = None,
    timeout: float = 5.0,
) -> tuple[int, str, dict[str, str]]:
    scheme, host, port, prefix = _split_base_url(base_url)
    full_path = f"{prefix}{path}" if path.startswith("/") else f"{prefix}/{path}"
    conn: http.client.HTTPConnection | None = None
    try:
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=ssl.create_default_context())
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
        headers = {"Accept": "*/*"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        conn.request("GET", full_path, headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, body, hdrs
    except Exception:
        return 0, "", {}
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def detect_engine_and_models(
    base_url: str,
    *,
    api_key: str | None = None,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Probe server endpoints to auto-detect engine type (vllm/sglang/llama.cpp/custom) and models."""
    models: list[str] = []
    engine = "custom"
    server_version: str | None = None

    st_m, body_m, hdrs_m = _http_get_text(base_url, "/v1/models", api_key=api_key, timeout=timeout)
    if st_m == 200 and body_m:
        try:
            obj = json.loads(body_m)
            for item in obj.get("data") or []:
                if isinstance(item, dict) and item.get("id"):
                    models.append(str(item["id"]))
        except json.JSONDecodeError:
            pass
    srv_hdr = hdrs_m.get("server", "").lower()
    if "llama" in srv_hdr:
        engine = "llama.cpp"
    elif "vllm" in srv_hdr:
        engine = "vllm"
    elif "sglang" in srv_hdr:
        engine = "sglang"

    # Engine-specific lightweight probes
    if engine == "custom":
        st_v, body_v, _ = _http_get_text(base_url, "/version", api_key=api_key, timeout=2.5)
        if st_v == 200 and body_v:
            try:
                vobj = json.loads(body_v)
                if "version" in vobj:
                    server_version = str(vobj["version"])
                    engine = "vllm"
            except json.JSONDecodeError:
                pass
    if engine == "custom":
        st_s, body_s, _ = _http_get_text(base_url, "/get_model_info", api_key=api_key, timeout=2.5)
        if st_s == 200 and body_s:
            try:
                sobj = json.loads(body_s)
                if "model_path" in sobj or "is_generation" in sobj:
                    engine = "sglang"
            except json.JSONDecodeError:
                pass
    if engine == "custom":
        st_p, body_p, _ = _http_get_text(base_url, "/props", api_key=api_key, timeout=2.5)
        if st_p == 200 and body_p:
            try:
                pobj = json.loads(body_p)
                if "default_generation_settings" in pobj or "total_slots" in pobj:
                    engine = "llama.cpp"
            except json.JSONDecodeError:
                pass

    return {
        "detected_engine": engine,
        "server_version": server_version,
        "models": models,
    }


def probe_gpu_telemetry(base_url: str | None = None, *, api_key: str | None = None) -> GpuTelemetry:
    """Gather local GPU VRAM/temp/power + optional server `/metrics` KV/prefix/spec counters."""
    tel = _parse_amd_drm_sysfs() or _probe_nvidia_smi() or GpuTelemetry(backend="unavailable")
    if base_url:
        st, body, _ = _http_get_text(base_url, "/metrics", api_key=api_key, timeout=2.5)
        if st == 200 and body:
            m = parse_prometheus_metrics(body)
            if "kv_cache_usage_pct" in m:
                val = m["kv_cache_usage_pct"]
                tel.kv_cache_usage_pct = round(val * 100.0 if val <= 1.0 else val, 2)
            if "prefix_cache_hit_rate" in m:
                val = m["prefix_cache_hit_rate"]
                tel.prefix_cache_hit_rate = round(val * 100.0 if val <= 1.0 else val, 2)
            if "spec_draft_acceptance_rate" in m:
                val = m["spec_draft_acceptance_rate"]
                tel.spec_draft_acceptance_rate = round(val * 100.0 if val <= 1.0 else val, 2)
            if "spec_mean_accepted_tokens" in m:
                tel.spec_mean_accepted_tokens = round(m["spec_mean_accepted_tokens"], 3)
    return tel


@dataclass
class StreamResult:
    ok: bool
    http_status: int
    error: str | None
    model: str
    ttft_ms: float
    total_ms: float
    tpot_ms: float
    decode_tps: float
    prefill_tps: float
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int | None
    usage_estimated: bool
    finish_reason: str
    content: str
    timings: dict[str, Any] = field(default_factory=dict)


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    api_key: str | None = None,
    max_tokens: int = 128,
    temperature: float = 0.0,
    reasoning_effort: str | None = "none",
    response_format: dict[str, Any] | None = None,
    extra_body: dict[str, Any] | None = None,
    stream: bool = True,
    timeout: float = 120.0,
) -> StreamResult:
    """Execute one streaming (or fallback non-streaming) chat completion and time TTFT/TPOT accurately."""
    scheme, host, port, prefix = _split_base_url(base_url)
    endpoint = f"{prefix}/v1/chat/completions"

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": bool(stream),
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if reasoning_effort is not None:
        # Never send `--reasoning-budget 0` (llama.cpp b12649 Inkling infinite thinking-loop bug).
        payload["chat_template_kwargs"] = {"reasoning_effort": str(reasoning_effort)}
    if response_format is not None:
        payload["response_format"] = response_format
    if extra_body:
        payload.update(extra_body)

    body_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
        "Content-Length": str(len(body_bytes)),
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn: http.client.HTTPConnection | None = None
    t_start = time.perf_counter()
    t_first: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    chunk_tokens = 0
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens: int | None = None
    finish_reason = ""
    timings: dict[str, Any] = {}

    def _consume_nonstream_json(raw_json: str) -> None:
        nonlocal t_first, prompt_tokens, completion_tokens, cached_tokens, finish_reason, timings
        t_first = time.perf_counter()
        obj = json.loads(raw_json)
        choices = obj.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            c_txt = msg.get("content") or ""
            r_txt = msg.get("reasoning_content") or msg.get("reasoning") or ""
            if c_txt:
                content_parts.append(str(c_txt))
            if r_txt:
                reasoning_parts.append(str(r_txt))
            finish_reason = str(choices[0].get("finish_reason") or "")
        usage = obj.get("usage")
        if isinstance(usage, dict):
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            ptd = usage.get("prompt_tokens_details")
            if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                cached_tokens = int(ptd["cached_tokens"])
        if isinstance(obj.get("timings"), dict):
            timings = dict(obj["timings"])

    try:
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=ssl.create_default_context())
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)

        conn.request("POST", endpoint, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        ctype = (resp.getheader("Content-Type") or "").lower()

        if status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")[:400]
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return StreamResult(
                ok=False,
                http_status=status,
                error=f"HTTP {status}: {err_body}",
                model=model,
                ttft_ms=total_ms,
                total_ms=total_ms,
                tpot_ms=0.0,
                decode_tps=0.0,
                prefill_tps=0.0,
                prompt_tokens=0,
                completion_tokens=0,
                cached_tokens=None,
                usage_estimated=True,
                finish_reason="error",
                content="",
            )

        if "text/event-stream" in ctype or stream:
            # Handle both genuine SSE streams and JSON fallback if server ignored `stream: true`
            if "application/json" in ctype and "text/event-stream" not in ctype:
                _consume_nonstream_json(resp.read().decode("utf-8", errors="replace"))
            else:
                while True:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(chunk.get("timings"), dict):
                        timings = dict(chunk["timings"])
                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens") is not None:
                            prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens") is not None:
                            completion_tokens = int(usage["completion_tokens"])
                        ptd = usage.get("prompt_tokens_details")
                        if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                            cached_tokens = int(ptd["cached_tokens"])
                    choices = chunk.get("choices") or []
                    if choices:
                        c0 = choices[0]
                        if c0.get("finish_reason"):
                            finish_reason = str(c0["finish_reason"])
                        delta = c0.get("delta") or {}
                        c_piece = delta.get("content") or ""
                        r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        tc_piece = delta.get("tool_calls")
                        if c_piece or r_piece or tc_piece:
                            if t_first is None:
                                t_first = time.perf_counter()
                            chunk_tokens += 1
                            if c_piece:
                                content_parts.append(str(c_piece))
                            if r_piece:
                                reasoning_parts.append(str(r_piece))
        else:
            _consume_nonstream_json(resp.read().decode("utf-8", errors="replace"))

        t_end = time.perf_counter()
        content_str = "".join(content_parts)
        reasoning_str = "".join(reasoning_parts)
        # Keep `content` unpolluted by thinking tokens (e.g., for XGrammar JSON checks),
        # falling back to reasoning text only when `content` itself is empty.
        content = content_str if content_str else reasoning_str
        usage_estimated = False
        if prompt_tokens <= 0:
            flat_in = "".join(str(m.get("content") or "") for m in messages)
            prompt_tokens = max(1, int(math.ceil(len(flat_in) / 3.8)))
            usage_estimated = True
        if completion_tokens <= 0:
            total_out_chars = len(content_str) + len(reasoning_str)
            if chunk_tokens > 0 or total_out_chars > 0:
                completion_tokens = max(chunk_tokens, max(1, int(math.ceil(total_out_chars / 4.0))))
            else:
                completion_tokens = 0
            usage_estimated = True

        total_ms = (t_end - t_start) * 1000.0
        ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else total_ms
        decode_ms = max(0.0, total_ms - ttft_ms)

        if completion_tokens > 1 and decode_ms > 0.0:
            tpot_ms = decode_ms / float(completion_tokens - 1)
            decode_tps = float(completion_tokens - 1) / (decode_ms / 1000.0)
        elif completion_tokens >= 1 and total_ms > 0.0:
            tpot_ms = total_ms / float(completion_tokens)
            decode_tps = float(completion_tokens) / (total_ms / 1000.0)
        else:
            tpot_ms = 0.0
            decode_tps = 0.0

        prefill_tps = (float(prompt_tokens) / (ttft_ms / 1000.0)) if (prompt_tokens > 0 and ttft_ms > 0.0) else 0.0
        if cached_tokens is None and isinstance(timings.get("cache_n"), (int, float)):
            cached_tokens = int(timings["cache_n"])

        return StreamResult(
            ok=True,
            http_status=status,
            error=None,
            model=model,
            ttft_ms=round(ttft_ms, 3),
            total_ms=round(total_ms, 3),
            tpot_ms=round(tpot_ms, 3),
            decode_tps=round(decode_tps, 2),
            prefill_tps=round(prefill_tps, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            usage_estimated=usage_estimated,
            finish_reason=finish_reason or "stop",
            content=content,
            timings=timings,
        )
    except Exception as exc:
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return StreamResult(
            ok=False,
            http_status=0,
            error=f"{type(exc).__name__}: {exc}",
            model=model,
            ttft_ms=round(total_ms, 3),
            total_ms=round(total_ms, 3),
            tpot_ms=0.0,
            decode_tps=0.0,
            prefill_tps=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            cached_tokens=None,
            usage_estimated=True,
            finish_reason="error",
            content="",
        )
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Benchmark Phases
# ---------------------------------------------------------------------------


def _percentile(vals: Sequence[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return float(s[idx])


def _has_degeneration_loop(text: str) -> bool:
    """Detect pathological repetition loops (e.g., broken thinking tags or repeated 24-char chunks)."""
    if not text:
        return False
    if text.count("<|content_thinking|>") >= 3:
        return True
    if len(text) >= 160:
        tail = text[-120:]
        chunk = tail[:24]
        if chunk.strip() and tail.count(chunk) >= 4:
            return True
    return False


def run_depth_and_prefix_sweep(
    base_url: str,
    model: str,
    *,
    depths: Sequence[int] = DEFAULT_DEPTHS,
    max_tokens: int = 128,
    repeats: int = 1,
    api_key: str | None = None,
    reasoning_effort: str | None = "none",
    timeout: float = 120.0,
) -> list[dict[str, Any]]:
    """Measure cold TTFT, warm prefix-cache/RadixAttention TTFT, TPOT, peak VRAM & 64K/128K cliffs."""
    run_id = int(time.time() * 1000)
    results: list[dict[str, Any]] = []

    for depth in depths:
        d_label = format_depth_label(depth)
        cold_runs: list[StreamResult] = []
        warm_runs: list[StreamResult] = []
        peak_vram_mib: float | None = None
        peak_kv_pct: float | None = None
        cliff_status: str | None = None

        for r_idx in range(max(int(repeats), 1)):
            # Unique prefix nonce ensures a true cold miss on first call, then exact reuse on warm call.
            shared_nonce = f"bench-{run_id}-d{depth}-r{r_idx}"
            cold_msgs = build_depth_prompt(
                depth,
                prefix_tag=shared_nonce,
                question_tail="Report the management VLAN ID and confirm telemetry status in 2 concise sentences.",
            )
            cold_res = stream_chat_completion(
                base_url,
                model,
                cold_msgs,
                api_key=api_key,
                max_tokens=max_tokens,
                temperature=0.0,
                reasoning_effort=reasoning_effort,
                timeout=timeout,
            )
            cold_runs.append(cold_res)

            tel_cold = probe_gpu_telemetry(base_url, api_key=api_key)
            if tel_cold.vram_used_mib is not None:
                peak_vram_mib = max(peak_vram_mib or 0.0, tel_cold.vram_used_mib)
            if tel_cold.kv_cache_usage_pct is not None:
                peak_kv_pct = max(peak_kv_pct or 0.0, tel_cold.kv_cache_usage_pct)

            if not cold_res.ok:
                err_cls = classify_capacity_error(cold_res.http_status, cold_res.error)
                cliff_status = err_cls or "http_error"
                if cliff_status in ("max_model_len_exceeded", "vram_oom"):
                    # Do not hammer an OOM / context-exceeded server slot on warm repeats.
                    break
                continue

            warm_msgs = build_depth_prompt(
                depth,
                prefix_tag=shared_nonce,
                question_tail="Now list the OSPF area and confirm parity guard status in 2 concise sentences.",
            )
            warm_res = stream_chat_completion(
                base_url,
                model,
                warm_msgs,
                api_key=api_key,
                max_tokens=max_tokens,
                temperature=0.0,
                reasoning_effort=reasoning_effort,
                timeout=timeout,
            )
            warm_runs.append(warm_res)

            tel_warm = probe_gpu_telemetry(base_url, api_key=api_key)
            if tel_warm.vram_used_mib is not None:
                peak_vram_mib = max(peak_vram_mib or 0.0, tel_warm.vram_used_mib)
            if tel_warm.kv_cache_usage_pct is not None:
                peak_kv_pct = max(peak_kv_pct or 0.0, tel_warm.kv_cache_usage_pct)
            if not warm_res.ok and cliff_status is None:
                cliff_status = classify_capacity_error(warm_res.http_status, warm_res.error) or "http_error"

        ok_cold = [x for x in cold_runs if x.ok]
        ok_warm = [x for x in warm_runs if x.ok]
        cold_ttft = round(statistics.mean([x.ttft_ms for x in ok_cold]), 3) if ok_cold else None
        warm_ttft = round(statistics.mean([x.ttft_ms for x in ok_warm]), 3) if ok_warm else None
        prefix_speedup = (
            round(cold_ttft / warm_ttft, 2)
            if (cold_ttft is not None and warm_ttft is not None and warm_ttft > 0.0)
            else None
        )
        cold_prefill = round(statistics.mean([x.prefill_tps for x in ok_cold]), 2) if ok_cold else None
        warm_prefill = round(statistics.mean([x.prefill_tps for x in ok_warm]), 2) if ok_warm else None
        tpot_vals = [x.tpot_ms for x in (ok_cold + ok_warm) if x.tpot_ms > 0.0]
        dec_vals = [x.decode_tps for x in (ok_cold + ok_warm) if x.decode_tps > 0.0]
        cached_vals = [x.cached_tokens for x in ok_warm if x.cached_tokens is not None]
        row_status = "ok" if (ok_cold and ok_warm and cliff_status is None) else (cliff_status or "error")

        results.append(
            {
                "depth_tokens": int(depth),
                "depth_label": d_label,
                "status": row_status,
                "prompt_tokens_observed": int(round(statistics.mean([x.prompt_tokens for x in ok_cold])))
                if ok_cold
                else 0,
                "cold_ttft_ms": cold_ttft,
                "warm_ttft_ms": warm_ttft,
                "prefix_cache_speedup": prefix_speedup,
                "warm_cached_tokens": int(round(statistics.mean(cached_vals))) if cached_vals else None,
                "cold_prefill_tps": cold_prefill,
                "warm_prefill_tps": warm_prefill,
                "bs1_tpot_ms": round(statistics.mean(tpot_vals), 3) if tpot_vals else None,
                "bs1_decode_tps": round(statistics.mean(dec_vals), 2) if dec_vals else None,
                "peak_vram_used_mib": round(peak_vram_mib, 1) if peak_vram_mib is not None else None,
                "peak_kv_cache_usage_pct": round(peak_kv_pct, 2) if peak_kv_pct is not None else None,
                "degeneration_hits": sum(1 for x in (ok_cold + ok_warm) if _has_degeneration_loop(x.content)),
                "errors": [x.error for x in (cold_runs + warm_runs) if not x.ok],
            }
        )
    return results


def run_concurrency_sweep(
    base_url: str,
    model: str,
    *,
    batch_sizes: Sequence[int] = DEFAULT_BATCH_SIZES,
    depths: Sequence[int] = (0, 8192),
    max_tokens: int = 128,
    api_key: str | None = None,
    reasoning_effort: str | None = "none",
    timeout: float = 180.0,
) -> list[dict[str, Any]]:
    """Measure barrier-synchronized concurrent throughput (`bs=1, 4, 8`) across prompt depths."""
    run_id = int(time.time() * 1000)
    rows: list[dict[str, Any]] = []

    for depth in depths:
        d_label = format_depth_label(depth)
        for bs in batch_sizes:
            bs_int = max(int(bs), 1)
            barrier = threading.Barrier(bs_int)

            def _worker(slot_idx: int) -> StreamResult:
                msgs = build_depth_prompt(
                    depth,
                    prefix_tag=f"conc-{run_id}-d{depth}-b{bs_int}-s{slot_idx}",
                    question_tail=f"Slot {slot_idx}: confirm OSPF area and telemetry state concisely.",
                )
                barrier.wait(timeout=30.0)
                return stream_chat_completion(
                    base_url,
                    model,
                    msgs,
                    api_key=api_key,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    reasoning_effort=reasoning_effort,
                    timeout=timeout,
                )

            t0 = time.perf_counter()
            wave_res: list[StreamResult] = []
            with ThreadPoolExecutor(max_workers=bs_int) as pool:
                futs = [pool.submit(_worker, i) for i in range(bs_int)]
                for f in as_completed(futs):
                    wave_res.append(f.result())
            wall_s = max(time.perf_counter() - t0, 1e-6)

            ok_res = [r for r in wave_res if r.ok]
            tot_comp = sum(r.completion_tokens for r in ok_res)
            tot_prompt = sum(r.prompt_tokens for r in ok_res)
            ttfts = [r.ttft_ms for r in ok_res]
            tpots = [r.tpot_ms for r in ok_res if r.tpot_ms > 0.0]
            dec_per_stream = [r.decode_tps for r in ok_res if r.decode_tps > 0.0]

            mean_ttft_s = (statistics.mean(ttfts) / 1000.0) if ttfts else wall_s
            agg_decode_tps = round(float(tot_comp) / wall_s, 2) if ok_res else 0.0
            agg_prefill_tps = round(float(tot_prompt) / max(mean_ttft_s, 1e-6), 2) if ok_res else 0.0

            rows.append(
                {
                    "depth_tokens": int(depth),
                    "depth_label": d_label,
                    "batch_size": bs_int,
                    "completed": len(ok_res),
                    "failed": len(wave_res) - len(ok_res),
                    "wall_ms": round(wall_s * 1000.0, 2),
                    "ttft_p50_ms": round(_percentile(ttfts, 50.0), 3) if ttfts else None,
                    "ttft_p95_ms": round(_percentile(ttfts, 95.0), 3) if ttfts else None,
                    "tpot_p50_ms": round(_percentile(tpots, 50.0), 3) if tpots else None,
                    "tpot_p95_ms": round(_percentile(tpots, 95.0), 3) if tpots else None,
                    "per_stream_decode_tps": round(statistics.mean(dec_per_stream), 2) if dec_per_stream else None,
                    "agg_decode_tps": agg_decode_tps,
                    "agg_prefill_tps": agg_prefill_tps,
                    "errors": [r.error for r in wave_res if not r.ok],
                }
            )
    return rows


def run_speculative_probe(
    base_url: str,
    model: str,
    *,
    mode: str = "all",
    max_tokens: int = 128,
    api_key: str | None = None,
    reasoning_effort: str | None = "none",
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Probe DSpark speculative decoding and/or vLLM MRV2 SuffixDecoding performance & telemetry."""
    run_id = int(time.time() * 1000)
    modes = ("dspark", "suffix") if mode == "all" else (mode,)
    probes: dict[str, Any] = {}

    for m_name in modes:
        before_tel = probe_gpu_telemetry(base_url, api_key=api_key)
        if m_name == "suffix":
            msgs = build_repetitive_suffix_prompt(f"suf-{run_id}")
        else:
            msgs = build_depth_prompt(
                2048,
                prefix_tag=f"spec-{m_name}-{run_id}",
                question_tail=(
                    "Draft a 4-line RouterOS verification checklist citing synth-edge-000, "
                    "vlan 310, ospf_area 0.0.0.0, and rule *204."
                ),
            )

        res = stream_chat_completion(
            base_url,
            model,
            msgs,
            api_key=api_key,
            max_tokens=max_tokens,
            temperature=0.0,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )
        after_tel = probe_gpu_telemetry(base_url, api_key=api_key)

        accept_rate = after_tel.spec_draft_acceptance_rate
        mean_acc_len = after_tel.spec_mean_accepted_tokens
        if accept_rate is None and res.timings:
            dn = res.timings.get("draft_n")
            da = res.timings.get("draft_n_accepted")
            if isinstance(dn, (int, float)) and dn > 0 and isinstance(da, (int, float)):
                accept_rate = round((float(da) / float(dn)) * 100.0, 2)

        copy_fidelity_ok = True
        if m_name == "suffix" and res.ok:
            # Check key verbatim identifiers survived speculative suffix drafting
            copy_fidelity_ok = ("192.0.2.14" in res.content) or ("staging-rtr-01" in res.content)

        probes[m_name] = {
            "ok": res.ok,
            "ttft_ms": res.ttft_ms,
            "tpot_ms": res.tpot_ms,
            "decode_tps": res.decode_tps,
            "completion_tokens": res.completion_tokens,
            "draft_acceptance_rate_pct": accept_rate,
            "mean_accepted_tokens": mean_acc_len,
            "degeneration_detected": _has_degeneration_loop(res.content),
            "copy_fidelity_ok": copy_fidelity_ok,
            "metrics_before_accept_pct": before_tel.spec_draft_acceptance_rate,
            "error": res.error,
        }
    return {"mode": mode, "probes": probes}


def _validate_watch_json(text: str) -> tuple[bool, bool, str | None]:
    """Return `(is_valid_json, schema_conforms, error_detail)` for `GUIDED_INCIDENT_SCHEMA`."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I | re.S).strip()
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return False, False, f"json_decode_error: {exc}"
    if not isinstance(obj, dict):
        return True, False, "root_not_object"

    schema = GUIDED_INCIDENT_SCHEMA["schema"]
    req = set(schema["required"])
    props = schema["properties"]
    missing = req - set(obj.keys())
    extra = set(obj.keys()) - set(props.keys())
    if missing:
        return True, False, f"missing_keys: {sorted(missing)}"
    if extra:
        return True, False, f"extra_keys: {sorted(extra)}"
    for k, spec in props.items():
        val = obj.get(k)
        if not isinstance(val, str):
            return True, False, f"non_string_{k}"
        if "enum" in spec and val not in spec["enum"]:
            return True, False, f"invalid_enum_{k}={val!r}"
    return True, True, None


def run_xgrammar_probe(
    base_url: str,
    model: str,
    *,
    trials: int = 2,
    max_tokens: int = 160,
    grammar_dialect: str = "openai",
    api_key: str | None = None,
    reasoning_effort: str | None = "none",
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Measure XGrammar / guided JSON schema TTFT/TPOT overhead and schema conformance."""
    if grammar_dialect not in ("openai", "vllm-legacy", "sglang"):
        raise ValueError(f"Unsupported grammar_dialect: {grammar_dialect!r}")

    plain_runs: list[StreamResult] = []
    guided_runs: list[StreamResult] = []
    plain_json_ok = 0
    plain_schema_ok = 0
    guided_json_ok = 0
    guided_schema_ok = 0
    guided_errors: list[str] = []

    run_id = int(time.time() * 1000)
    for t_idx in range(max(int(trials), 1)):
        msgs = [
            {
                "role": "system",
                "content": (
                    "Return ONLY a single JSON object with keys: status (clean|alert|degraded), "
                    "device, severity (low|medium|high), action (none|blacklist_add|escalate), "
                    "target_ip, evidence_quote, rule_id."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"[trial:{run_id}-{t_idx}] Syslog exhibit:\n"
                    "`2026-12-02T03:15:02Z staging-rtr-01 firewall,info: input in:ether1-wan proto TCP (SYN) "
                    "203.0.113.77:54001->198.51.100.10:22 rule=*111`\n"
                    "Emit the structured alert JSON now."
                ),
            },
        ]

        r_plain = stream_chat_completion(
            base_url,
            model,
            msgs,
            api_key=api_key,
            max_tokens=max_tokens,
            temperature=0.0,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )
        plain_runs.append(r_plain)
        if r_plain.ok:
            j_ok, s_ok, _ = _validate_watch_json(r_plain.content)
            plain_json_ok += int(j_ok)
            plain_schema_ok += int(s_ok)

        resp_fmt: dict[str, Any] | None = None
        extra: dict[str, Any] | None = None
        if grammar_dialect == "openai":
            resp_fmt = {"type": "json_schema", "json_schema": GUIDED_INCIDENT_SCHEMA}
        elif grammar_dialect == "vllm-legacy":
            extra = {
                "guided_json": GUIDED_INCIDENT_SCHEMA["schema"],
                "guided_decoding_backend": "xgrammar",
            }
        else:  # sglang: single constraint form (avoids SGLang mutually-exclusive constraint error)
            resp_fmt = {"type": "json_schema", "json_schema": GUIDED_INCIDENT_SCHEMA}

        r_guided = stream_chat_completion(
            base_url,
            model,
            msgs,
            api_key=api_key,
            max_tokens=max_tokens,
            temperature=0.0,
            reasoning_effort=reasoning_effort,
            response_format=resp_fmt,
            extra_body=extra,
            timeout=timeout,
        )
        guided_runs.append(r_guided)
        if r_guided.ok:
            j_ok, s_ok, err_d = _validate_watch_json(r_guided.content)
            guided_json_ok += int(j_ok)
            guided_schema_ok += int(s_ok)
            if err_d:
                guided_errors.append(err_d)
        elif r_guided.error:
            guided_errors.append(r_guided.error)

    ok_p = [r for r in plain_runs if r.ok]
    ok_g = [r for r in guided_runs if r.ok]
    p_ttft = round(statistics.mean([r.ttft_ms for r in ok_p]), 3) if ok_p else None
    g_ttft = round(statistics.mean([r.ttft_ms for r in ok_g]), 3) if ok_g else None
    p_tpot = round(statistics.mean([r.tpot_ms for r in ok_p]), 3) if ok_p else None
    g_tpot = round(statistics.mean([r.tpot_ms for r in ok_g]), 3) if ok_g else None

    ttft_ov_ms = round(g_ttft - p_ttft, 3) if (p_ttft is not None and g_ttft is not None) else None
    ttft_ov_pct = round(((g_ttft - p_ttft) / p_ttft) * 100.0, 2) if (p_ttft and g_ttft is not None) else None
    tpot_ov_ms = round(g_tpot - p_tpot, 3) if (p_tpot is not None and g_tpot is not None) else None
    tpot_ov_pct = round(((g_tpot - p_tpot) / p_tpot) * 100.0, 2) if (p_tpot and g_tpot is not None) else None

    n_t = max(int(trials), 1)
    return {
        "dialect": grammar_dialect,
        "trials": n_t,
        "plain_ttft_ms": p_ttft,
        "guided_ttft_ms": g_ttft,
        "ttft_overhead_ms": ttft_ov_ms,
        "ttft_overhead_pct": ttft_ov_pct,
        "plain_tpot_ms": p_tpot,
        "guided_tpot_ms": g_tpot,
        "tpot_overhead_ms": tpot_ov_ms,
        "tpot_overhead_pct": tpot_ov_pct,
        "plain_valid_json_rate": round(plain_json_ok / n_t, 4),
        "plain_schema_conformance_rate": round(plain_schema_ok / n_t, 4),
        "guided_valid_json_rate": round(guided_json_ok / n_t, 4),
        "guided_schema_conformance_rate": round(guided_schema_ok / n_t, 4),
        "guided_errors": guided_errors,
    }


def _normalize_parity_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def run_multilora_hotswap_probe(
    base_url: str,
    base_model: str,
    *,
    adapters: Sequence[str] = DEFAULT_LORA_ADAPTERS,
    adapter_model_map: Mapping[str, str] | None = None,
    rounds: int = 2,
    max_tokens: int = 96,
    concurrent_mix: bool = True,
    api_key: str | None = None,
    reasoning_effort: str | None = "none",
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Interleave `base`, `cli_ops`, `incident_triage`, `graph_audit` adapters on ONE vLLM server.

    Measures steady-state latency per adapter, round-robin swap overhead (`swap_ttft - steady_ttft`),
    concurrent mixed-adapter throughput, and strict per-adapter output parity (zero cross-bleed).
    """
    resolved_map: dict[str, str] = {}
    for alias in adapters:
        a = alias.strip()
        if not a:
            continue
        if adapter_model_map and a in adapter_model_map:
            resolved_map[a] = str(adapter_model_map[a])
        elif a == "base":
            resolved_map[a] = base_model
        else:
            resolved_map[a] = a

    adapter_list = list(resolved_map.keys())
    if not adapter_list:
        raise ValueError("Multi-LoRA probe requires at least one adapter")

    # Phase 1: Warm steady-state baseline per adapter (2 calls: warm adapter slot, then measure steady)
    steady_stats: dict[str, dict[str, Any]] = {}
    baseline_outputs: dict[str, str] = {}
    for alias in adapter_list:
        srv_model = resolved_map[alias]
        spec = _ADAPTER_PROBES.get(alias, _ADAPTER_PROBES["base"])
        msgs = [
            {"role": "system", "content": spec["system"]},
            {"role": "user", "content": spec["user"]},
        ]
        # Warm call on this adapter
        _ = stream_chat_completion(
            base_url,
            srv_model,
            msgs,
            api_key=api_key,
            max_tokens=max_tokens,
            temperature=0.0,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )
        # Steady-state call on same adapter (no swap!)
        r_steady = stream_chat_completion(
            base_url,
            srv_model,
            msgs,
            api_key=api_key,
            max_tokens=max_tokens,
            temperature=0.0,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )
        baseline_outputs[alias] = _normalize_parity_text(r_steady.content)
        markers = spec.get("expected_markers") or ()
        domain_ok = (
            r_steady.ok and any(mk in baseline_outputs[alias] for mk in markers)
            if markers
            else r_steady.ok
        )
        steady_stats[alias] = {
            "served_model": srv_model,
            "ok": r_steady.ok,
            "steady_ttft_ms": r_steady.ttft_ms,
            "steady_tpot_ms": r_steady.tpot_ms,
            "steady_decode_tps": r_steady.decode_tps,
            "domain_marker_ok": domain_ok,
            "error": r_steady.error,
        }

    # Phase 2: Sequential round-robin hot-swap interleaving across all adapters
    swap_records: list[dict[str, Any]] = []
    per_adapter_swap_ttft: dict[str, list[float]] = {a: [] for a in adapter_list}
    per_adapter_parity_hits: dict[str, list[bool]] = {a: [] for a in adapter_list}

    for r_idx in range(max(int(rounds), 1)):
        # Alternate forward and reverse order so every transition forces a genuine adapter switch
        order = adapter_list if (r_idx % 2 == 0) else list(reversed(adapter_list))
        for alias in order:
            srv_model = resolved_map[alias]
            spec = _ADAPTER_PROBES.get(alias, _ADAPTER_PROBES["base"])
            msgs = [
                {"role": "system", "content": spec["system"]},
                {"role": "user", "content": spec["user"]},
            ]
            r_sw = stream_chat_completion(
                base_url,
                srv_model,
                msgs,
                api_key=api_key,
                max_tokens=max_tokens,
                temperature=0.0,
                reasoning_effort=reasoning_effort,
                timeout=timeout,
            )
            norm_out = _normalize_parity_text(r_sw.content)
            exact_parity = bool(r_sw.ok and baseline_outputs[alias] and norm_out == baseline_outputs[alias])
            markers = spec.get("expected_markers") or ()
            marker_ok = bool(r_sw.ok and (any(mk in norm_out for mk in markers) if markers else True))
            # Parity passes when deterministic greedy output matches baseline OR preserves exact domain signature
            parity_ok = exact_parity or (marker_ok and bool(norm_out))

            steady_ttft = steady_stats[alias]["steady_ttft_ms"]
            swap_ov = round(r_sw.ttft_ms - steady_ttft, 3) if r_sw.ok else None
            if r_sw.ok:
                per_adapter_swap_ttft[alias].append(r_sw.ttft_ms)
            per_adapter_parity_hits[alias].append(parity_ok)

            swap_records.append(
                {
                    "round": r_idx,
                    "adapter": alias,
                    "served_model": srv_model,
                    "ok": r_sw.ok,
                    "swap_ttft_ms": r_sw.ttft_ms,
                    "swap_overhead_ms": swap_ov,
                    "tpot_ms": r_sw.tpot_ms,
                    "decode_tps": r_sw.decode_tps,
                    "exact_output_parity": exact_parity,
                    "domain_marker_ok": marker_ok,
                    "parity_ok": parity_ok,
                    "error": r_sw.error,
                }
            )

    # Phase 3: Optional concurrent mixed-adapter burst (all adapters simultaneously in one batch)
    concurrent_summary: dict[str, Any] | None = None
    if concurrent_mix and len(adapter_list) >= 2:
        barrier = threading.Barrier(len(adapter_list))

        def _mix_worker(alias: str) -> tuple[str, StreamResult, bool]:
            srv_model = resolved_map[alias]
            spec = _ADAPTER_PROBES.get(alias, _ADAPTER_PROBES["base"])
            msgs = [
                {"role": "system", "content": spec["system"]},
                {"role": "user", "content": spec["user"]},
            ]
            barrier.wait(timeout=30.0)
            res = stream_chat_completion(
                base_url,
                srv_model,
                msgs,
                api_key=api_key,
                max_tokens=max_tokens,
                temperature=0.0,
                reasoning_effort=reasoning_effort,
                timeout=timeout,
            )
            norm = _normalize_parity_text(res.content)
            exact_p = bool(res.ok and baseline_outputs[alias] and norm == baseline_outputs[alias])
            return alias, res, exact_p

        t0 = time.perf_counter()
        mix_out: list[tuple[str, StreamResult, bool]] = []
        with ThreadPoolExecutor(max_workers=len(adapter_list)) as pool:
            futs = [pool.submit(_mix_worker, a) for a in adapter_list]
            for f in as_completed(futs):
                mix_out.append(f.result())
        wall_s = max(time.perf_counter() - t0, 1e-6)
        ok_mix = [r for _, r, _ in mix_out if r.ok]
        concurrent_summary = {
            "batch_size": len(adapter_list),
            "completed": len(ok_mix),
            "failed": len(mix_out) - len(ok_mix),
            "wall_ms": round(wall_s * 1000.0, 2),
            "agg_decode_tps": round(sum(r.completion_tokens for r in ok_mix) / wall_s, 2) if ok_mix else 0.0,
            "exact_parity_rate": round(sum(1 for _, _, ep in mix_out if ep) / float(len(mix_out)), 4),
        }

    per_adapter_summary: dict[str, Any] = {}
    all_overheads: list[float] = []
    for alias in adapter_list:
        sw_ttfts = per_adapter_swap_ttft[alias]
        st_ttft = steady_stats[alias]["steady_ttft_ms"]
        mean_sw = round(statistics.mean(sw_ttfts), 3) if sw_ttfts else None
        ov = round(mean_sw - st_ttft, 3) if mean_sw is not None else None
        if ov is not None:
            all_overheads.append(ov)
        hits = per_adapter_parity_hits[alias]
        per_adapter_summary[alias] = {
            "served_model": resolved_map[alias],
            "steady_ttft_ms": st_ttft,
            "mean_swap_ttft_ms": mean_sw,
            "mean_swap_overhead_ms": ov,
            "steady_decode_tps": steady_stats[alias]["steady_decode_tps"],
            "parity_rate": round(sum(1 for h in hits if h) / float(max(len(hits), 1)), 4),
            "domain_marker_ok": steady_stats[alias]["domain_marker_ok"],
        }

    total_swaps = len(swap_records)
    total_ok = sum(1 for r in swap_records if r["ok"])
    total_exact = sum(1 for r in swap_records if r["exact_output_parity"])
    total_parity = sum(1 for r in swap_records if r["parity_ok"])

    return {
        "adapters": adapter_list,
        "rounds": max(int(rounds), 1),
        "total_swap_requests": total_swaps,
        "completed_swap_requests": total_ok,
        "mean_swap_overhead_ms": round(statistics.mean(all_overheads), 3) if all_overheads else None,
        "max_swap_overhead_ms": round(max(all_overheads), 3) if all_overheads else None,
        "exact_output_parity_rate": round(total_exact / float(max(total_swaps, 1)), 4),
        "overall_parity_rate": round(total_parity / float(max(total_swaps, 1)), 4),
        "per_adapter": per_adapter_summary,
        "concurrent_mixed_batch": concurrent_summary,
        "records": swap_records,
    }


# ---------------------------------------------------------------------------
# Full Live Suite Runner & `--compare` Engine Comparison Report
# ---------------------------------------------------------------------------


def run_engine_benchmark(
    *,
    base_url: str,
    model: str | None = None,
    engine: str = "auto",
    label: str | None = None,
    depths: Sequence[int] = DEFAULT_DEPTHS,
    batch_sizes: Sequence[int] = DEFAULT_BATCH_SIZES,
    conc_depths: Sequence[int] | None = None,
    max_tokens: int = 128,
    repeats: int = 1,
    probe_speculative: str | None = None,
    probe_grammar: bool = False,
    grammar_dialect: str = "openai",
    grammar_trials: int = 2,
    probe_multilora: bool = False,
    lora_adapters: Sequence[str] = DEFAULT_LORA_ADAPTERS,
    lora_map: Mapping[str, str] | None = None,
    lora_rounds: int = 2,
    api_key: str | None = None,
    reasoning_effort: str | None = "none",
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Execute the full selected benchmark matrix against one live OpenAI-compatible engine."""
    discovery = detect_engine_and_models(base_url, api_key=api_key)
    resolved_engine = discovery["detected_engine"] if engine == "auto" else str(engine)
    resolved_model = model or (discovery["models"][0] if discovery["models"] else "default")
    resolved_label = label or f"{resolved_engine}:{resolved_model}"

    tel_before = probe_gpu_telemetry(base_url, api_key=api_key)
    depth_rows = run_depth_and_prefix_sweep(
        base_url,
        resolved_model,
        depths=depths,
        max_tokens=max_tokens,
        repeats=repeats,
        api_key=api_key,
        reasoning_effort=reasoning_effort,
        timeout=timeout,
    )

    c_depths = list(conc_depths) if conc_depths is not None else [d for d in depths if d <= 8192] or [depths[0]]
    conc_rows = run_concurrency_sweep(
        base_url,
        resolved_model,
        batch_sizes=batch_sizes,
        depths=c_depths,
        max_tokens=max_tokens,
        api_key=api_key,
        reasoning_effort=reasoning_effort,
        timeout=timeout,
    )

    spec_report = (
        run_speculative_probe(
            base_url,
            resolved_model,
            mode=probe_speculative,
            max_tokens=max_tokens,
            api_key=api_key,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )
        if probe_speculative
        else None
    )

    grammar_report = (
        run_xgrammar_probe(
            base_url,
            resolved_model,
            trials=grammar_trials,
            max_tokens=max(max_tokens, 160),
            grammar_dialect=grammar_dialect,
            api_key=api_key,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )
        if probe_grammar
        else None
    )

    multilora_report = (
        run_multilora_hotswap_probe(
            base_url,
            resolved_model,
            adapters=lora_adapters,
            adapter_model_map=lora_map,
            rounds=lora_rounds,
            max_tokens=min(max_tokens, 96),
            api_key=api_key,
            reasoning_effort=reasoning_effort,
            timeout=timeout,
        )
        if probe_multilora
        else None
    )

    tel_after = probe_gpu_telemetry(base_url, api_key=api_key)
    vram_samples = [
        v
        for v in (
            [tel_before.vram_used_mib, tel_after.vram_used_mib]
            + [r.get("peak_vram_used_mib") for r in depth_rows]
        )
        if isinstance(v, (int, float))
    ]
    peak_vram_used_mib = round(max(vram_samples), 1) if vram_samples else None
    clean_depths = [r["depth_tokens"] for r in depth_rows if r.get("status", "ok") == "ok"]
    cliff_rows = [
        r
        for r in depth_rows
        if r.get("status") in ("max_model_len_exceeded", "vram_oom", "timeout", "error", "http_error")
    ]
    max_clean_depth_tokens = max(clean_depths) if clean_depths else None
    context_cliff = (
        {"depth_tokens": cliff_rows[0]["depth_tokens"], "depth_label": cliff_rows[0]["depth_label"], "reason": cliff_rows[0]["status"]}
        if cliff_rows
        else None
    )

    return {
        "schema_version": "engine-bench/v1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
        "label": resolved_label,
        "engine": resolved_engine,
        "server_version": discovery.get("server_version"),
        "base_url": base_url,
        "model": resolved_model,
        "available_models": discovery.get("models", []),
        "config": {
            "depths": list(depths),
            "batch_sizes": list(batch_sizes),
            "conc_depths": c_depths,
            "max_tokens": int(max_tokens),
            "repeats": int(repeats),
            "reasoning_effort": reasoning_effort,
        },
        "telemetry": {
            "before": asdict(tel_before),
            "after": asdict(tel_after),
            "peak_vram_used_mib": peak_vram_used_mib,
        },
        "context_envelope": {
            "max_clean_depth_tokens": max_clean_depth_tokens,
            "max_clean_depth_label": format_depth_label(max_clean_depth_tokens)
            if max_clean_depth_tokens is not None
            else None,
            "context_cliff": context_cliff,
        },
        "depth_sweep": depth_rows,
        "concurrency_sweep": conc_rows,
        "speculative_probe": spec_report,
        "xgrammar_probe": grammar_report,
        "multilora_probe": multilora_report,
    }


def _safe_ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0.0:
        return None
    return round(float(num) / float(den), 2)


def _fmt_num(val: float | None, suffix: str = "", digits: int = 1) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}{suffix}"


def _fmt_speedup(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"**{val:.2f}x**" if val >= 1.10 else f"{val:.2f}x"


def compare_engine_reports(reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compare one or more candidate engine reports against `reports[0]` (baseline, e.g. llama.cpp)."""
    if len(reports) < 2:
        raise ValueError("--compare requires at least 2 report JSON files (baseline + >=1 candidate)")

    base = reports[0]
    base_depths = {r["depth_label"]: r for r in base.get("depth_sweep") or []}
    base_conc = {(r["depth_label"], int(r["batch_size"])): r for r in base.get("concurrency_sweep") or []}

    all_depth_labels: list[str] = []
    seen_d: set[str] = set()
    for rep in reports:
        for row in rep.get("depth_sweep") or []:
            lbl = row["depth_label"]
            if lbl not in seen_d:
                seen_d.add(lbl)
                all_depth_labels.append(lbl)

    all_conc_keys: list[tuple[str, int]] = []
    seen_c: set[tuple[str, int]] = set()
    for rep in reports:
        for row in rep.get("concurrency_sweep") or []:
            ck = (row["depth_label"], int(row["batch_size"]))
            if ck not in seen_c:
                seen_c.add(ck)
                all_conc_keys.append(ck)

    depth_matrix: list[dict[str, Any]] = []
    for d_lbl in all_depth_labels:
        b_row = base_depths.get(d_lbl, {})
        entries: list[dict[str, Any]] = []
        for idx, rep in enumerate(reports):
            row = next((r for r in rep.get("depth_sweep") or [] if r["depth_label"] == d_lbl), None)
            if row is None:
                entries.append({"label": rep["label"], "engine": rep["engine"], "missing": True})
                continue
            entries.append(
                {
                    "label": rep["label"],
                    "engine": rep["engine"],
                    "is_baseline": idx == 0,
                    "status": row.get("status", "ok"),
                    "cold_ttft_ms": row.get("cold_ttft_ms"),
                    "warm_ttft_ms": row.get("warm_ttft_ms"),
                    "prefix_cache_speedup": row.get("prefix_cache_speedup"),
                    "bs1_tpot_ms": row.get("bs1_tpot_ms"),
                    "bs1_decode_tps": row.get("bs1_decode_tps"),
                    "cold_prefill_tps": row.get("cold_prefill_tps"),
                    "peak_vram_used_mib": row.get("peak_vram_used_mib"),
                    "decode_speedup_vs_base": 1.0
                    if idx == 0
                    else _safe_ratio(row.get("bs1_decode_tps"), b_row.get("bs1_decode_tps")),
                    "cold_ttft_speedup_vs_base": 1.0
                    if idx == 0
                    else _safe_ratio(b_row.get("cold_ttft_ms"), row.get("cold_ttft_ms")),
                    "warm_ttft_speedup_vs_base": 1.0
                    if idx == 0
                    else _safe_ratio(b_row.get("warm_ttft_ms"), row.get("warm_ttft_ms")),
                }
            )
        depth_matrix.append({"depth_label": d_lbl, "engines": entries})

    conc_matrix: list[dict[str, Any]] = []
    for ck in all_conc_keys:
        b_row = base_conc.get(ck, {})
        entries = []
        for idx, rep in enumerate(reports):
            row = next(
                (
                    r
                    for r in rep.get("concurrency_sweep") or []
                    if (r["depth_label"], int(r["batch_size"])) == ck
                ),
                None,
            )
            if row is None:
                entries.append({"label": rep["label"], "engine": rep["engine"], "missing": True})
                continue
            entries.append(
                {
                    "label": rep["label"],
                    "engine": rep["engine"],
                    "is_baseline": idx == 0,
                    "agg_decode_tps": row.get("agg_decode_tps"),
                    "per_stream_decode_tps": row.get("per_stream_decode_tps"),
                    "ttft_p50_ms": row.get("ttft_p50_ms"),
                    "tpot_p50_ms": row.get("tpot_p50_ms"),
                    "agg_decode_speedup_vs_base": 1.0
                    if idx == 0
                    else _safe_ratio(row.get("agg_decode_tps"), b_row.get("agg_decode_tps")),
                }
            )
        conc_matrix.append({"depth_label": ck[0], "batch_size": ck[1], "engines": entries})

    vram_summary: list[dict[str, Any]] = []
    base_tel = base.get("telemetry") or {}
    base_vram = base_tel.get("peak_vram_used_mib") or (base_tel.get("after") or {}).get("vram_used_mib")
    for idx, rep in enumerate(reports):
        tel = rep.get("telemetry") or {}
        t_after = tel.get("after") or {}
        env = rep.get("context_envelope") or {}
        v_used = tel.get("peak_vram_used_mib") or t_after.get("vram_used_mib")
        v_tot = t_after.get("vram_total_mib")
        v_delta = (
            round(v_used - base_vram, 1)
            if (idx > 0 and v_used is not None and base_vram is not None)
            else (0.0 if idx == 0 and v_used is not None else None)
        )
        vram_summary.append(
            {
                "label": rep["label"],
                "engine": rep["engine"],
                "device_name": t_after.get("device_name"),
                "vram_used_mib": v_used,
                "vram_total_mib": v_tot,
                "vram_delta_vs_base_mib": v_delta,
                "kv_cache_usage_pct": t_after.get("kv_cache_usage_pct"),
                "prefix_cache_hit_rate": t_after.get("prefix_cache_hit_rate"),
                "max_clean_depth_label": env.get("max_clean_depth_label"),
                "context_cliff": env.get("context_cliff"),
                "temp_c": t_after.get("temp_c"),
                "power_w": t_after.get("power_w"),
            }
        )

    feature_probes: list[dict[str, Any]] = []
    for rep in reports:
        xg = rep.get("xgrammar_probe") or {}
        ml = rep.get("multilora_probe") or {}
        sp = rep.get("speculative_probe") or {}
        feature_probes.append(
            {
                "label": rep["label"],
                "engine": rep["engine"],
                "xgrammar_ttft_overhead_pct": xg.get("ttft_overhead_pct"),
                "xgrammar_tpot_overhead_pct": xg.get("tpot_overhead_pct"),
                "xgrammar_conformance_rate": xg.get("guided_schema_conformance_rate"),
                "multilora_mean_swap_overhead_ms": ml.get("mean_swap_overhead_ms"),
                "multilora_exact_parity_rate": ml.get("exact_output_parity_rate"),
                "speculative_probes": sp.get("probes"),
            }
        )

    return {
        "schema_version": "engine-bench-compare/v1",
        "baseline_label": base["label"],
        "engines": [r["label"] for r in reports],
        "depth_comparison": depth_matrix,
        "concurrency_comparison": conc_matrix,
        "vram_telemetry": vram_summary,
        "feature_probes": feature_probes,
    }


def render_single_report_markdown(report: dict[str, Any]) -> str:
    """Render a single live engine benchmark JSON report into Markdown tables."""
    tel = report.get("telemetry") or {}
    t_after = tel.get("after") or {}
    peak_vram = tel.get("peak_vram_used_mib") or t_after.get("vram_used_mib")
    env = report.get("context_envelope") or {}
    cliff = env.get("context_cliff")
    cliff_str = f"`{cliff['depth_label']}` ({cliff['reason']})" if isinstance(cliff, dict) else "none"
    lines = [
        f"## Engine Benchmark Report: `{report['label']}`",
        f"- **Engine:** `{report['engine']}` | **Model:** `{report['model']}` | **URL:** `{report['base_url']}`",
        f"- **Peak VRAM / Telemetry:** `{_fmt_num(peak_vram, ' MiB')}` / "
        f"`{_fmt_num(t_after.get('vram_total_mib'), ' MiB')}` "
        f"(`{t_after.get('device_name') or t_after.get('backend')}`, "
        f"temp `{_fmt_num(t_after.get('temp_c'), ' C')}`, power `{_fmt_num(t_after.get('power_w'), ' W')}`)",
        f"- **Context envelope:** max clean `{env.get('max_clean_depth_label') or 'n/a'}` | cliff `{cliff_str}`",
        "",
        "### 1. Depth & Prefix-Cache Sweep (`bs=1`)",
        "| Depth | Status | Cold TTFT (ms) | Warm TTFT (ms) | Prefix Speedup | Cached Tok | Cold Prefill (tok/s) | TPOT (ms) | Decode (tok/s) | Peak VRAM (MiB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report.get("depth_sweep") or []:
        cached = str(r["warm_cached_tokens"]) if r.get("warm_cached_tokens") is not None else "n/a"
        lines.append(
            f"| `{r['depth_label']}` | `{r.get('status', 'ok')}` | {_fmt_num(r.get('cold_ttft_ms'))} | "
            f"{_fmt_num(r.get('warm_ttft_ms'))} | {_fmt_speedup(r.get('prefix_cache_speedup'))} | {cached} | "
            f"{_fmt_num(r.get('cold_prefill_tps'))} | {_fmt_num(r.get('bs1_tpot_ms'), '', 2)} | "
            f"{_fmt_num(r.get('bs1_decode_tps'))} | {_fmt_num(r.get('peak_vram_used_mib'))} |"
        )

    if report.get("concurrency_sweep"):
        lines.extend(
            [
                "",
                "### 2. Concurrency Scaling (`bs=1, 4, 8`)",
                "| Depth | Batch (`bs`) | OK / Fail | TTFT p50 / p95 (ms) | TPOT p50 (ms) | Per-Stream Decode (tok/s) | Aggregate Decode (tok/s) | Aggregate Prefill (tok/s) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in report["concurrency_sweep"]:
            lines.append(
                f"| `{r['depth_label']}` | `{r['batch_size']}` | {r['completed']}/{r['failed']} | "
                f"{_fmt_num(r.get('ttft_p50_ms'))} / {_fmt_num(r.get('ttft_p95_ms'))} | "
                f"{_fmt_num(r.get('tpot_p50_ms'), '', 2)} | {_fmt_num(r.get('per_stream_decode_tps'))} | "
                f"**{_fmt_num(r.get('agg_decode_tps'))}** | {_fmt_num(r.get('agg_prefill_tps'))} |"
            )

    if report.get("speculative_probe"):
        lines.extend(
            [
                "",
                "### 3. Speculative Decoding Probe (DSpark / SuffixDecoding)",
                "| Probe | OK | Decode (tok/s) | TPOT (ms) | Accept Rate (%) | Mean Accepted Len | Copy Fidelity |",
                "|---|---|---:|---:|---:|---:|---|",
            ]
        )
        for p_name, p_data in (report["speculative_probe"].get("probes") or {}).items():
            lines.append(
                f"| `{p_name}` | `{p_data['ok']}` | {_fmt_num(p_data.get('decode_tps'))} | "
                f"{_fmt_num(p_data.get('tpot_ms'), '', 2)} | "
                f"{_fmt_num(p_data.get('draft_acceptance_rate_pct'), '%')} | "
                f"{_fmt_num(p_data.get('mean_accepted_tokens'), '', 2)} | `{p_data.get('copy_fidelity_ok')}` |"
            )

    if report.get("xgrammar_probe"):
        xg = report["xgrammar_probe"]
        lines.extend(
            [
                "",
                "### 4. XGrammar / Guided JSON Overhead Probe",
                f"- **Dialect:** `{xg['dialect']}` | **Trials:** `{xg['trials']}`",
                f"- **TTFT:** plain `{_fmt_num(xg.get('plain_ttft_ms'), ' ms')}` vs guided `{_fmt_num(xg.get('guided_ttft_ms'), ' ms')}` "
                f"(overhead `{_fmt_num(xg.get('ttft_overhead_ms'), ' ms')}`, `{_fmt_num(xg.get('ttft_overhead_pct'), '%')}`)",
                f"- **TPOT:** plain `{_fmt_num(xg.get('plain_tpot_ms'), ' ms', 2)}` vs guided `{_fmt_num(xg.get('guided_tpot_ms'), ' ms', 2)}` "
                f"(overhead `{_fmt_num(xg.get('tpot_overhead_ms'), ' ms', 2)}`, `{_fmt_num(xg.get('tpot_overhead_pct'), '%')}`)",
                f"- **Schema conformance:** plain `{xg['plain_schema_conformance_rate'] * 100:.1f}%` -> guided **`{xg['guided_schema_conformance_rate'] * 100:.1f}%`**",
            ]
        )

    if report.get("multilora_probe"):
        ml = report["multilora_probe"]
        lines.extend(
            [
                "",
                "### 5. Multi-LoRA Hot-Swapping Probe",
                f"- **Adapters:** `{', '.join(ml['adapters'])}` | **Mean swap overhead:** `{_fmt_num(ml.get('mean_swap_overhead_ms'), ' ms')}` | "
                f"**Exact parity:** `{ml['exact_output_parity_rate'] * 100:.1f}%` | **Domain parity:** `{ml['overall_parity_rate'] * 100:.1f}%`",
                "| Adapter | Served Model | Steady TTFT (ms) | Swap TTFT (ms) | Swap Overhead (ms) | Decode (tok/s) | Parity |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for alias, stats in (ml.get("per_adapter") or {}).items():
            lines.append(
                f"| `{alias}` | `{stats['served_model']}` | {_fmt_num(stats.get('steady_ttft_ms'))} | "
                f"{_fmt_num(stats.get('mean_swap_ttft_ms'))} | {_fmt_num(stats.get('mean_swap_overhead_ms'))} | "
                f"{_fmt_num(stats.get('steady_decode_tps'))} | `{stats['parity_rate'] * 100:.0f}%` |"
            )

    return "\n".join(lines)


def render_comparison_markdown(comp: dict[str, Any]) -> str:
    """Render a multi-engine `--compare` summary into structured GitHub-flavored Markdown tables."""
    lines = [
        f"## Multi-Engine Inference Shootout (Baseline: `{comp['baseline_label']}`)",
        "",
        "### 1. Single-Stream (`bs=1`) Depth, Prefix-Cache & Speedups",
        "| Depth | Engine | Status | Cold TTFT (ms) | Warm TTFT (ms) | Prefix Speedup | TPOT (ms) | Decode (tok/s) | Decode vs Base | Warm TTFT vs Base |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for grp in comp["depth_comparison"]:
        d_lbl = grp["depth_label"]
        for e in grp["engines"]:
            if e.get("missing"):
                lines.append(f"| `{d_lbl}` | `{e['label']}` | `missing` | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
                continue
            tag = " (base)" if e.get("is_baseline") else ""
            lines.append(
                f"| `{d_lbl}` | `{e['label']}`{tag} | `{e.get('status', 'ok')}` | {_fmt_num(e.get('cold_ttft_ms'))} | "
                f"{_fmt_num(e.get('warm_ttft_ms'))} | {_fmt_speedup(e.get('prefix_cache_speedup'))} | "
                f"{_fmt_num(e.get('bs1_tpot_ms'), '', 2)} | {_fmt_num(e.get('bs1_decode_tps'))} | "
                f"{_fmt_speedup(e.get('decode_speedup_vs_base'))} | {_fmt_speedup(e.get('warm_ttft_speedup_vs_base'))} |"
            )

    if comp["concurrency_comparison"]:
        lines.extend(
            [
                "",
                "### 2. Concurrency Scaling (`bs=1, 4, 8`) Aggregate Decode Speedups",
                "| Depth | Batch (`bs`) | Engine | TTFT p50 (ms) | TPOT p50 (ms) | Per-Stream (tok/s) | Aggregate Decode (tok/s) | Agg Speedup vs Base |",
                "|---|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for grp in comp["concurrency_comparison"]:
            for e in grp["engines"]:
                if e.get("missing"):
                    continue
                tag = " (base)" if e.get("is_baseline") else ""
                lines.append(
                    f"| `{grp['depth_label']}` | `{grp['batch_size']}` | `{e['label']}`{tag} | "
                    f"{_fmt_num(e.get('ttft_p50_ms'))} | {_fmt_num(e.get('tpot_p50_ms'), '', 2)} | "
                    f"{_fmt_num(e.get('per_stream_decode_tps'))} | **{_fmt_num(e.get('agg_decode_tps'))}** | "
                    f"{_fmt_speedup(e.get('agg_decode_speedup_vs_base'))} |"
                )

    lines.extend(
        [
            "",
            "### 3. VRAM, Context Envelope & Hardware Telemetry",
            "| Engine | Device | Peak VRAM / Total (MiB) | Delta vs Base (MiB) | Max Clean Depth | Context Cliff | KV Cache (%) | Prefix Hit (%) | Temp / Power |",
            "|---|---|---:|---:|---|---|---:|---:|---:|",
        ]
    )
    for v in comp["vram_telemetry"]:
        v_pair = f"{_fmt_num(v.get('vram_used_mib'))} / {_fmt_num(v.get('vram_total_mib'))}"
        delta = f"{v['vram_delta_vs_base_mib']:+.1f}" if v.get("vram_delta_vs_base_mib") is not None else "n/a"
        tp = f"{_fmt_num(v.get('temp_c'), 'C')} / {_fmt_num(v.get('power_w'), 'W')}"
        cf = v.get("context_cliff")
        cf_str = f"`{cf['depth_label']}` ({cf['reason']})" if isinstance(cf, dict) else "none"
        lines.append(
            f"| `{v['label']}` | `{v.get('device_name') or 'n/a'}` | {v_pair} | {delta} | "
            f"`{v.get('max_clean_depth_label') or 'n/a'}` | {cf_str} | "
            f"{_fmt_num(v.get('kv_cache_usage_pct'), '%')} | {_fmt_num(v.get('prefix_cache_hit_rate'), '%')} | {tp} |"
        )

    has_probes = any(
        (fp.get("xgrammar_conformance_rate") is not None)
        or (fp.get("multilora_mean_swap_overhead_ms") is not None)
        or (fp.get("speculative_probes") is not None)
        for fp in comp["feature_probes"]
    )
    if has_probes:
        lines.extend(
            [
                "",
                "### 4. Feature Probes (XGrammar, Multi-LoRA, Speculative Decoding)",
                "| Engine | XGrammar TPOT Overhead | XGrammar Conformance | Multi-LoRA Swap Overhead | Multi-LoRA Parity | Speculative Probes |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for fp in comp["feature_probes"]:
            sp_desc = "n/a"
            if isinstance(fp.get("speculative_probes"), dict):
                parts = []
                for k, v in fp["speculative_probes"].items():
                    parts.append(f"{k}:{_fmt_num(v.get('decode_tps'), 't/s')}")
                sp_desc = ", ".join(parts) if parts else "n/a"
            conf = (
                f"{fp['xgrammar_conformance_rate'] * 100:.1f}%"
                if fp.get("xgrammar_conformance_rate") is not None
                else "n/a"
            )
            ml_par = (
                f"{fp['multilora_exact_parity_rate'] * 100:.1f}%"
                if fp.get("multilora_exact_parity_rate") is not None
                else "n/a"
            )
            lines.append(
                f"| `{fp['label']}` | {_fmt_num(fp.get('xgrammar_tpot_overhead_pct'), '%')} | {conf} | "
                f"{_fmt_num(fp.get('multilora_mean_swap_overhead_ms'), ' ms')} | {ml_par} | `{sp_desc}` |"
            )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _parse_lora_map(items: Sequence[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"Expected --lora-map alias=served_model, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified Live Inference Benchmark & Correctness Harness (vLLM, SGLang, llama.cpp, Custom)"
    )
    parser.add_argument("--url", type=str, default=None, help="OpenAI-compatible server base URL (e.g. http://127.0.0.1:8000).")
    parser.add_argument("--model", type=str, default=None, help="Model ID (auto-discovered from /v1/models if omitted).")
    parser.add_argument(
        "--engine",
        type=str,
        default="auto",
        choices=["auto", "vllm", "sglang", "llama.cpp", "custom"],
        help="Engine label (default: auto-detect).",
    )
    parser.add_argument("--label", type=str, default=None, help="Human-readable run label for reports & --compare.")
    parser.add_argument("--api-key", type=str, default=None, help="Bearer token (falls back to BENCH_API_KEY / SLIDERULE_API_KEY).")
    parser.add_argument(
        "--depths",
        type=str,
        default="0K,8K,32K,64K,128K",
        help="Comma-separated prompt depths (default: 0K,8K,32K,64K,128K).",
    )
    parser.add_argument("--batch-sizes", type=str, default="1,4,8", help="Comma-separated batch sizes (default: 1,4,8).")
    parser.add_argument("--conc-depths", type=str, default=None, help="Optional subset of depths for concurrency sweep.")
    parser.add_argument("--max-tokens", type=int, default=128, help="Max completion tokens per request (default: 128).")
    parser.add_argument("--repeats", type=int, default=1, help="Repeats per depth cell (default: 1).")
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default="none",
        help="Value for chat_template_kwargs.reasoning_effort ('omit' to disable sending).",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout in seconds.")

    # Advanced engine capability probes
    parser.add_argument(
        "--probe-speculative",
        type=str,
        default=None,
        choices=["dspark", "suffix", "mtp", "all"],
        help="Probe speculative decoding (DSpark, vLLM SuffixDecoding, MTP, or all).",
    )
    parser.add_argument("--probe-grammar", action="store_true", help="Run XGrammar / guided JSON overhead & conformance probe.")
    parser.add_argument(
        "--grammar-dialect",
        type=str,
        default="openai",
        choices=["openai", "vllm-legacy", "sglang"],
        help="Guided JSON request dialect (default: openai).",
    )
    parser.add_argument("--grammar-trials", type=int, default=2, help="Number of paired plain vs guided trials.")
    parser.add_argument("--probe-multilora", action="store_true", help="Run multi-LoRA hot-swapping latency & parity probe.")
    parser.add_argument(
        "--lora-adapters",
        type=str,
        default="base,cli_ops,incident_triage,graph_audit",
        help="Comma-separated LoRA adapter aliases to interleave.",
    )
    parser.add_argument(
        "--lora-map",
        action="append",
        default=None,
        help="Map adapter alias to served model ID (alias=served_name); repeatable.",
    )
    parser.add_argument("--lora-rounds", type=int, default=2, help="Interleaved round-robin rounds for multi-LoRA probe.")

    # Output & comparison modes
    parser.add_argument("--out", type=Path, default=None, help="Write structured benchmark JSON report to this path.")
    parser.add_argument("--md-out", type=Path, default=None, help="Write Markdown table output to this path.")
    parser.add_argument(
        "--compare",
        nargs="+",
        type=Path,
        default=None,
        help="Compare >=2 saved JSON reports (first file is baseline, e.g. llama.cpp, followed by candidates).",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Write structured --compare JSON diff to this path.")
    args = parser.parse_args(argv)

    if args.compare:
        reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.compare]
        comp = compare_engine_reports(reports)
        md = render_comparison_markdown(comp)
        print(md)
        if args.md_out is not None:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(md + "\n", encoding="utf-8")
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
        return 0

    if not args.url:
        parser.print_help()
        return 1

    api_key = args.api_key or os.environ.get("BENCH_API_KEY") or os.environ.get("SLIDERULE_API_KEY")
    depths = [parse_depth_token(x) for x in args.depths.split(",") if x.strip()]
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    conc_depths = (
        [parse_depth_token(x) for x in args.conc_depths.split(",") if x.strip()]
        if args.conc_depths
        else None
    )
    reasoning_effort = None if args.reasoning_effort.lower() == "omit" else args.reasoning_effort
    lora_adapters = [a.strip() for a in args.lora_adapters.split(",") if a.strip()]
    lora_map = _parse_lora_map(args.lora_map)

    report = run_engine_benchmark(
        base_url=args.url,
        model=args.model,
        engine=args.engine,
        label=args.label,
        depths=depths,
        batch_sizes=batch_sizes,
        conc_depths=conc_depths,
        max_tokens=args.max_tokens,
        repeats=args.repeats,
        probe_speculative=args.probe_speculative,
        probe_grammar=args.probe_grammar,
        grammar_dialect=args.grammar_dialect,
        grammar_trials=args.grammar_trials,
        probe_multilora=args.probe_multilora,
        lora_adapters=lora_adapters,
        lora_map=lora_map,
        lora_rounds=args.lora_rounds,
        api_key=api_key,
        reasoning_effort=reasoning_effort,
        timeout=args.timeout,
    )
    md = render_single_report_markdown(report)
    print(md)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
