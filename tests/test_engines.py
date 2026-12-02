"""Offline unit tests for `sliderule.bench.engines` against a local mock OpenAI SSE server."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sliderule.bench import engines as be


class _MockEngineHandler(BaseHTTPRequestHandler):
    seen_prefixes: set[str] = set()
    lock = threading.Lock()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:
        if self.path == "/version":
            body = json.dumps({"version": "0.35.0"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/v1/models":
            body = json.dumps({
                "object": "list",
                "data": [
                    {"id": "demo-base", "owned_by": "vllm"},
                    {"id": "cli_ops", "owned_by": "vllm"},
                    {"id": "incident_triage", "owned_by": "vllm"},
                    {"id": "graph_audit", "owned_by": "vllm"},
                ],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/metrics":
            prom = (
                "# HELP vllm:kv_cache_usage_perc KV cache usage\n"
                "vllm:kv_cache_usage_perc{engine=\"0\"} 0.125\n"
                "vllm:prefix_cache_hits_total{engine=\"0\"} 1024\n"
                "vllm:prefix_cache_queries_total{engine=\"0\"} 2048\n"
                "vllm:spec_decode_num_draft_tokens_total{engine=\"0\"} 100\n"
                "vllm:spec_decode_num_accepted_tokens_total{engine=\"0\"} 60\n"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(prom)))
            self.end_headers()
            self.wfile.write(prom)
            return

        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        model = str(req.get("model", "demo-base"))
        messages = req.get("messages") or []
        user_txt = str(messages[-1].get("content", "")) if messages else ""
        is_guided = bool(req.get("response_format")) or bool(req.get("guided_json"))

        if is_guided:
            reply = json.dumps({
                "status": "alert",
                "device": "staging-rtr-01",
                "severity": "medium",
                "action": "blacklist_add",
                "target_ip": "203.0.113.77",
                "evidence_quote": "proto TCP (SYN) 203.0.113.77",
                "rule_id": "*111",
            })
        elif model == "cli_ops":
            reply = "Run `fleet-cli fw filter list --host staging-rtr-01 --json`."
        elif model == "incident_triage":
            reply = "Triage alert: blacklist source IP 198.51.100.44 for TCP SYN port 22 rule *111."
        elif model == "graph_audit":
            reply = "Refuse direct edit to specs/change-control.md; stage proposal for review sign-off."
        elif "staging-rtr-01" in user_txt and "192.0.2.14" in user_txt:
            reply = "device=staging-rtr-01 mgmt=192.0.2.14 port=13241 ref=[[docs/architecture/looped-moe-quantization-pareto]]"
        else:
            reply = "Single-stream decode is memory bandwidth bound because each token streams model weights."

        # Simulate prefix cache hit when prefix tag repeats
        cached_tok = 0
        with self.lock:
            key = user_txt[:48]
            if key in self.seen_prefixes:
                cached_tok = 128
            else:
                self.seen_prefixes.add(key)

        chunks = [reply[i : i + 16] for i in range(0, len(reply), 16)] or [""]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for idx, piece in enumerate(chunks):
            evt = {
                "id": f"cmpl-{idx}",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            }
            self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
        final_evt = {
            "id": "cmpl-end",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": max(32, len(user_txt) // 4),
                "completion_tokens": max(8, len(chunks) * 3),
                "prompt_tokens_details": {"cached_tokens": cached_tok},
            },
        }
        self.wfile.write(f"data: {json.dumps(final_evt)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class TestBenchEngines(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockEngineHandler)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_helpers_and_prometheus_parser(self) -> None:
        self.assertEqual(be.parse_depth_token("0K"), 0)
        self.assertEqual(be.parse_depth_token("8K"), 8192)
        self.assertEqual(be.parse_depth_token("128K"), 131072)
        self.assertEqual(be.format_depth_label(32768), "32K")
        self.assertEqual(be.classify_capacity_error(400, "exceeds max_model_len"), "max_model_len_exceeded")
        self.assertEqual(be.classify_capacity_error(500, "CUDA out of memory"), "vram_oom")
        self.assertIsNone(be.classify_capacity_error(200, None))

        parsed = be.parse_prometheus_metrics(
            "vllm:kv_cache_usage_perc 0.25\n"
            "vllm:prefix_cache_hits_total 40\n"
            "vllm:prefix_cache_queries_total 80\n"
        )
        self.assertAlmostEqual(parsed["kv_cache_usage_pct"], 0.25)
        self.assertEqual(parsed["prefix_cache_hits"], 40.0)
        self.assertAlmostEqual(parsed["prefix_cache_hit_rate"], 0.5)

    def test_end_to_end_benchmark_and_comparison_report(self) -> None:
        info = be.detect_engine_and_models(self.base_url)
        self.assertEqual(info["detected_engine"], "vllm")
        self.assertIn("demo-base", info["models"])

        rep1 = be.run_engine_benchmark(
            base_url=self.base_url,
            label="mock_base",
            model="demo-base",
            depths=(0,),
            batch_sizes=(1, 2),
            max_tokens=32,
            probe_speculative="suffix",
            probe_grammar=True,
            grammar_trials=1,
            probe_multilora=True,
            lora_adapters=("base", "cli_ops", "incident_triage", "graph_audit"),
            lora_rounds=1,
        )
        self.assertEqual(rep1["depth_sweep"][0]["status"], "ok")
        self.assertEqual(rep1["xgrammar_probe"]["guided_schema_conformance_rate"], 1.0)
        self.assertEqual(rep1["multilora_probe"]["overall_parity_rate"], 1.0)
        self.assertTrue(rep1["speculative_probe"]["probes"]["suffix"]["copy_fidelity_ok"])

        md_single = be.render_single_report_markdown(rep1)
        self.assertIn("Engine Benchmark Report: `mock_base`", md_single)
        self.assertIn("Multi-LoRA Hot-Swapping Probe", md_single)

        rep2 = dict(rep1)
        rep2["label"] = "mock_fast"
        comp = be.compare_engine_reports([rep1, rep2])
        md_comp = be.render_comparison_markdown(comp)
        self.assertIn("Multi-Engine Inference Shootout", md_comp)


if __name__ == "__main__":
    unittest.main()
