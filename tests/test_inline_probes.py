"""Offline unit tests for `sliderule.symbolic.inline_probes` and generic grammar compiler."""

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

from sliderule.symbolic.inline_probes import (
    CascadedDraftSimulator,
    DEFAULT_PROBE_CLOSE,
    DEFAULT_PROBE_OPEN,
    InlineProbeEngine,
    InlineProbeSession,
    SecretLeakError,
    assert_no_secrets,
    build_demo_schema_snapshot,
    build_sglang_sampling_params,
    build_vllm_extra_body,
    compile_tool_grammars,
    generate_inline_probe_traces,
    parse_probe_tag,
    strip_probe_markup,
    validate_ebnf_grammar,
)


class _MockInlineProbeHandler(BaseHTTPRequestHandler):
    recorded_stops: list[list[str]] = []
    lock = threading.Lock()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        stops = list(req.get("stop") or [])
        with self.lock:
            self.recorded_stops.append(stops)

        # Determine accumulated assistant prefix from chat or completions request
        is_chat = self.path.endswith("/chat/completions")
        if is_chat:
            msgs = req.get("messages") or []
            prefix = str(msgs[-1].get("content", "")) if (msgs and msgs[-1].get("role") == "assistant") else ""
        else:
            prompt = str(req.get("prompt") or "")
            prefix = prompt

        if "[[probe_result|" not in prefix:
            # Emit native thinking tokens ending in |> BEFORE our collision-safe [[probe:...]]> tag
            raw_out = (
                "<|content_thinking|>check scope first<|content_text|>"
                "Verifying policy: [[probe:scope|host=edge-gw-01|verb=fw filter add]]>"
            )
            reasoning = "Need to verify staging vs production scope."
        elif "[[probe:doc|" not in prefix:
            raw_out = " Checking doc: [[probe:doc|path=specs/change-control]]>"
            reasoning = ""
        else:
            raw_out = " Verdict: DENY_PRODUCTION_WRITE; see [[specs/change-control]]."
            reasoning = ""

        # Enforce real vLLM stop-sequence truncation (stripping the matched stop sequence)
        matched_stop = None
        cut_idx = len(raw_out)
        for st in stops:
            pos = raw_out.find(st)
            if pos != -1 and pos < cut_idx:
                cut_idx = pos
                matched_stop = st
        emitted = raw_out[:cut_idx]
        finish_reason = "stop"

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if is_chat and reasoning:
            evt_r = {
                "id": "r0",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"reasoning_content": reasoning}, "finish_reason": None}],
            }
            self.wfile.write(f"data: {json.dumps(evt_r)}\n\n".encode("utf-8"))

        for idx in range(0, max(len(emitted), 1), 18):
            piece = emitted[idx : idx + 18]
            if is_chat:
                evt = {
                    "id": f"c{idx}",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
            else:
                evt = {
                    "id": f"c{idx}",
                    "object": "text_completion",
                    "choices": [{"index": 0, "text": piece, "finish_reason": None}],
                }
            self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))

        end_evt = {
            "id": "end",
            "object": "chat.completion.chunk" if is_chat else "text_completion",
            "choices": [{"index": 0, "delta": {} if is_chat else None, "text": "" if not is_chat else None, "finish_reason": finish_reason}],
            "matched_stop": matched_stop,
        }
        self.wfile.write(f"data: {json.dumps(end_evt)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class TestInlineProbesAndGrammars(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockInlineProbeHandler)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_probe_engine_delimiters_security_and_latency(self) -> None:
        eng = InlineProbeEngine()

        # Default collision-safe [[probe:...]]>
        r_fleet = eng.execute_tag("[[probe:fleet|host=svc-web-01|field=mgmt_ip]]>")
        self.assertTrue(r_fleet.result["ok"])
        self.assertEqual(r_fleet.result["value"], "192.0.2.10")
        self.assertLess(r_fleet.latency_ms, 5.0)
        self.assertTrue(r_fleet.formatted_result.startswith("[[probe_result|"))

        # Legacy <|probe:...|> backward compatibility
        r_leg = eng.execute_tag("<|probe:scope|host=staging-rtr-01|verb=fw filter add|>")
        self.assertTrue(r_leg.result["ok"])
        self.assertEqual(r_leg.result["verdict"], "ALLOW_WITH_SNAPSHOT")
        self.assertTrue(r_leg.formatted_result.startswith("<|probe_result|"))

        # Custom delimiters
        r_cust = eng.execute_tag(
            "<probe:cidr|ip=192.0.2.10|net=192.0.2.0/24</probe>",
            probe_open="<probe:",
            probe_close="</probe>",
        )
        self.assertTrue(r_cust.result["ok"])
        self.assertTrue(r_cust.result["in_subnet"])
        self.assertEqual(r_cust.result["broadcast_address"], "192.0.2.255")

        # Fail-closed path traversal and secret paths
        for bad_path in ("../etc/passwd", "file:///etc/passwd", "specs/keystore.yaml", "docs:ads"):
            r_bad = eng.probe_doc(bad_path)
            self.assertFalse(r_bad["ok"])
            self.assertEqual(r_bad["error"], "PATH_TRAVERSAL_REJECTED")

        # Fail-closed disallowed field
        r_fbad = eng.probe_fleet("svc-web-01", "password")
        self.assertFalse(r_fbad["ok"])
        self.assertEqual(r_fbad["error"], "FIELD_NOT_ALLOWED")

        # strip_probe_markup removes probes while keeping normal [[doc]] links
        cleaned = strip_probe_markup(
            "See [[probe:doc|path=specs/change-control]]>[[probe_result|{\"exists\":true}]]> [[specs/change-control]]."
        )
        self.assertEqual(cleaned, "See [[specs/change-control]].")

        # Unclosed tag on finish_reason="length" must not auto-execute
        self.assertIsNone(
            InlineProbeSession._extract_pending_probe(
                "prefix [[probe:doc|path=specs/change-control",
                finish_reason="length",
            )
        )
        self.assertIsNone(
            InlineProbeSession._extract_pending_probe(
                "<|content_thinking|>thinking<|content_text|>plain [[specs/change-control]]>",
                finish_reason="stop",
            )
        )
        self.assertIsNotNone(parse_probe_tag("[[probe:doc|path=specs/change-control]]>"))

    def test_streaming_chat_session_no_thinking_token_collision(self) -> None:
        _MockInlineProbeHandler.recorded_stops.clear()
        eng = InlineProbeEngine()
        sess = InlineProbeSession(
            base_url=self.base_url,
            model="demo-model",
            engine=eng,
            api_mode="chat",
            stream=True,
        )
        res = sess.generate(messages=[{"role": "user", "content": "Check edge-gw-01 firewall edit."}])
        self.assertEqual(len(res.probes), 2)
        self.assertEqual(res.probes[0].kind, "scope")
        self.assertEqual(res.probes[0].result["verdict"], "DENY_PRODUCTION_WRITE")
        self.assertEqual(res.probes[1].kind, "doc")
        self.assertTrue(res.probes[1].result["exists"])
        self.assertIn("[[specs/change-control]]", res.clean_text)
        self.assertNotIn("[[probe:", res.clean_text)
        # Verify |> was NEVER sent in stop sequences (only collision-safe ]]> )
        for stops in _MockInlineProbeHandler.recorded_stops:
            self.assertEqual(stops, [DEFAULT_PROBE_CLOSE])
            self.assertNotIn("|>", stops)

        traces = generate_inline_probe_traces(eng)
        self.assertEqual(len(traces), 4)
        self.assertTrue(all(DEFAULT_PROBE_OPEN in t["messages"][2]["content"] for t in traces))

    def test_tool_grammar_compiler_seed_pack_and_cascaded_simulator(self) -> None:
        snap = build_demo_schema_snapshot()
        bundle = compile_tool_grammars(snap)

        for name, ebnf in bundle["ebnf"].items():
            errs = validate_ebnf_grammar(ebnf)
            self.assertEqual(errs, [], f"EBNF errors in {name}: {errs}")

        for name, schema in bundle["json_schema"].items():
            self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
            self.assertFalse(schema["additionalProperties"], name)

        vb = build_vllm_extra_body(guided_grammar=bundle["ebnf"]["fleet_cli"])
        self.assertEqual(vb["guided_decoding_backend"], "xgrammar")
        sb = build_sglang_sampling_params(json_schema=bundle["json_schema"]["docs_cli"])
        self.assertIn("json_schema", sb)

        pack = bundle["seed_pack"]
        self.assertGreater(pack.total_tokens, 100)
        idx = pack.to_suffix_index()
        sim = CascadedDraftSimulator(idx)
        seqs = [
            "host=svc-web-01 mgmt=192.0.2.10 overlay=198.51.100.110 site=us-west vendor=linux",
            "fleet-cli snapshot --host staging-rtr-01 --scope firewall --json",
            "fleet-cli fw filter list --host edge-gw-01 --chain forward --json",
        ]
        summary = sim.simulate(seqs)
        self.assertTrue(summary.exact_reconstruction)
        self.assertGreater(summary.symbolic_only_effective_speedup, 1.2)
        self.assertGreater(summary.cascaded_effective_speedup, 1.2)

        with self.assertRaises(SecretLeakError):
            assert_no_secrets("password=supersecretvalue123", context="unit_test")


if __name__ == "__main__":
    unittest.main()
