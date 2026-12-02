#!/usr/bin/env python3
"""Collision-Safe Streaming Inline Micro-Probes & Generic Tool Grammar / Suffix Seed Compiler.

Combines two zero-teardown symbolic inference primitives for single-GPU local models:

  1. **Compiled Tool Grammars & Suffix Seed Packs (`tool_grammar_compiler`):**
     - Compiles generic typed CLI & documentation schemas into XGrammar-compatible EBNF
       grammars (`validate_ebnf_grammar`), strict Draft 2020-12 JSON Schemas
       (`additionalProperties: false`), vLLM `extra_body` / SGLang `sampling_params`
       payloads, and deterministic `SuffixSeedPack` corpora backed by `SymbolicSuffixIndex`.
     - Includes an offline lossless `CascadedDraftSimulator` measuring expected speedup
       from combining CPU suffix drafting with a neural speculative draft head.
     - Ships a clean synthetic demo schema (`svc-web-01`, `staging-rtr-01`, RFC 5737 TEST-NET
       IPs `192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24`) with zero external files.

  2. **Collision-Safe Inline Micro-Probes (`InlineProbeEngine` & `InlineProbeSession`):**
     - Executes deterministic sub-millisecond (`<1 ms`) inline lookups directly inside
       a streaming token decode without agent turn teardown.
     - Uses collision-safe default delimiters `[[probe:kind|k=v]]>` ->
       `[[probe_result|{...}]]>` with `stop=["]]>"]` so native model special tokens
       ending in `|>` (such as `<|content_thinking|>`, `<|content_text|>`, `<|im_end|>`)
       and standard `[[doc/links]]` never prematurely trip stop sequences.
     - Preserves backward-compatible parsing for legacy `<|probe:...|>` tags as well as
       arbitrary custom `(probe_open, probe_close)` delimiters.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import ipaddress
import json
import posixpath
import random
import re
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.request

from sliderule.symbolic.simplex_gate import (
    InDocSuffixCopier,
    SymbolicSuffixIndex,
    tokenize_symbolic,
)


# ---------------------------------------------------------------------------
# Fail-Closed Secret & Credential Scanner
# ---------------------------------------------------------------------------


class SecretLeakError(ValueError):
    """Raised whenever a secret, credential, private key, or token is detected."""


_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pem_private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("ssh_public_key_material", re.compile(r"\b(?:ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp\d+)\s+[A-Za-z0-9+/=]{24,}")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("api_key_prefix", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|xai-[A-Za-z0-9_-]{20,})\b")),
    ("inline_password_assign", re.compile(r"(?i)\b(?:password|passwd|passphrase)\s*[:=]\s*['\"]?[^\s'\"#;,]{4,}")),
    ("inline_secret_assign", re.compile(r"(?i)\b(?:client_secret|api_secret|shared_secret|ipsec_secret|psk)\s*[:=]\s*['\"]?[^\s'\"#;,]{4,}")),
    ("snmp_community_assign", re.compile(r"(?i)\b(?:snmp[_-]?community|community)\s*[:=]\s*['\"]?[A-Za-z0-9._-]{3,}")),
    ("wireguard_key_assign", re.compile(r"(?i)\bwireguard(?:Private|Public)Key\s*[:=]\s*['\"]?[A-Za-z0-9+/=]{32,}")),
    ("credential_field_leak", re.compile(r"(?i)\b(?:credentials|sshUser|password-env)\s*[:=]\s*['\"]?[A-Za-z0-9._-]{2,}")),
    ("generic_token_assign", re.compile(r"(?i)\b(?:access_token|auth_token|refresh_token|bearer_token)\s*[:=]\s*['\"]?[A-Za-z0-9._-]{10,}")),
)


def scan_secrets(text: str) -> list[str]:
    """Return sorted deduplicated secret-rule names triggered by `text`."""
    if not text:
        return []
    hits: set[str] = set()
    for name, pat in _SECRET_PATTERNS:
        if pat.search(text):
            hits.add(name)
    return sorted(hits)


def assert_no_secrets(text: str, *, context: str = "artifact") -> None:
    """Fail closed: raise `SecretLeakError` if any secret or credential pattern appears."""
    hits = scan_secrets(text)
    if hits:
        raise SecretLeakError(f"Fail-closed secret guard triggered on {context}: {hits}")


# ---------------------------------------------------------------------------
# Generic Fleet / CLI / Docs Schema Models & Synthetic Demo Fixture
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ServiceRecord:
    """Sanitized allowlist-only host/service metadata (zero credentials or notes)."""

    name: str
    display_name: str
    kind: str                  # router | switch | web | api | database
    adapter: str               # routeros | ssh | api
    vendor: str                # routeros | linux | switchos
    site: str
    lifecycle: str             # active | decommissioned
    mgmt_ip: str               # RFC 5737 TEST-NET in demo fixtures
    overlay_ip: str = ""
    serves_subnets: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    model: str = ""
    is_staging_scope: bool = False
    requires_snapshot_sop: bool = True

    def to_sanitized_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "kind": self.kind,
            "adapter": self.adapter,
            "vendor": self.vendor,
            "site": self.site,
            "lifecycle": self.lifecycle,
            "mgmt_ip": self.mgmt_ip,
            "overlay_ip": self.overlay_ip,
            "serves_subnets": list(self.serves_subnets),
            "tags": list(self.tags),
            "model": self.model,
            "is_staging_scope": self.is_staging_scope,
            "requires_snapshot_sop": self.requires_snapshot_sop,
        }


@dataclass(frozen=True)
class CliOpSpec:
    path: tuple[str, ...]
    effect: str                # read | probe | write | irreversible
    op_class: str              # R0 | R1 | W2 | W3 | W4
    flags: tuple[str, ...] = ()
    dry_run: bool = False
    rollback: str = "none"

    @property
    def verb(self) -> str:
        return " ".join(self.path)

    @property
    def is_mutating(self) -> bool:
        return self.effect in ("write", "irreversible")

    @property
    def requires_snapshot_sop(self) -> bool:
        return self.effect in ("write", "irreversible") and self.op_class in ("W2", "W3", "W4")


@dataclass(frozen=True)
class CliSurface:
    tool_name: str
    operations: tuple[CliOpSpec, ...]
    global_flags: tuple[str, ...] = ("json", "quiet", "dry-run")

    def op_by_verb(self) -> dict[str, CliOpSpec]:
        return {op.verb: op for op in self.operations}


@dataclass(frozen=True)
class DocsSurface:
    doc_paths: tuple[str, ...]
    protected_prefixes: tuple[str, ...] = ("specs/", "runbooks/", "docs/architecture/")
    doc_types: tuple[str, ...] = ("doc", "runbook", "spec", "proposal")
    task_statuses: tuple[str, ...] = ("active", "blocked", "review", "backlog", "complete")
    search_modes: tuple[str, ...] = ("index", "lex", "vec", "hybrid")

    @property
    def all_targets(self) -> tuple[str, ...]:
        return self.doc_paths


@dataclass(frozen=True)
class WorkspaceSchemaSnapshot:
    """Self-contained schema snapshot feeding grammars, seed packs, probes, and typed memory."""

    services: tuple[ServiceRecord, ...]
    fleet_cli: CliSurface
    docs_cli: CliSurface
    docs: DocsSurface


def build_demo_schema_snapshot() -> WorkspaceSchemaSnapshot:
    """Build a deterministic, RFC 5737 synthetic demo schema (zero private hosts or IPs)."""
    services = (
        ServiceRecord(
            name="svc-web-01",
            display_name="Primary Web Frontend 01",
            kind="web",
            adapter="ssh",
            vendor="linux",
            site="us-west",
            lifecycle="active",
            mgmt_ip="192.0.2.10",
            overlay_ip="198.51.100.110",
            serves_subnets=("192.0.2.0/24",),
            tags=("tier:frontend", "env:prod"),
            model="compute-x86",
            is_staging_scope=False,
            requires_snapshot_sop=True,
        ),
        ServiceRecord(
            name="svc-api-01",
            display_name="Core API Gateway 01",
            kind="api",
            adapter="ssh",
            vendor="linux",
            site="us-west",
            lifecycle="active",
            mgmt_ip="192.0.2.20",
            overlay_ip="198.51.100.120",
            serves_subnets=("192.0.2.0/24",),
            tags=("tier:api", "env:prod"),
            model="compute-x86",
            is_staging_scope=False,
            requires_snapshot_sop=True,
        ),
        ServiceRecord(
            name="svc-db-01",
            display_name="Primary Relational Store 01",
            kind="database",
            adapter="ssh",
            vendor="linux",
            site="us-east",
            lifecycle="active",
            mgmt_ip="192.0.2.30",
            overlay_ip="198.51.100.130",
            serves_subnets=("192.0.2.128/25",),
            tags=("tier:storage", "env:prod"),
            model="storage-nvme",
            is_staging_scope=False,
            requires_snapshot_sop=True,
        ),
        ServiceRecord(
            name="edge-gw-01",
            display_name="Edge Ingress Router 01",
            kind="router",
            adapter="routeros",
            vendor="routeros",
            site="edge-a",
            lifecycle="active",
            mgmt_ip="198.51.100.10",
            overlay_ip="198.51.100.1",
            serves_subnets=("198.51.100.0/24",),
            tags=("tier:edge", "env:prod"),
            model="router-ccr",
            is_staging_scope=False,
            requires_snapshot_sop=True,
        ),
        ServiceRecord(
            name="staging-rtr-01",
            display_name="Staging Lab Router 01",
            kind="router",
            adapter="routeros",
            vendor="routeros",
            site="lab",
            lifecycle="active",
            mgmt_ip="203.0.113.10",
            overlay_ip="203.0.113.1",
            serves_subnets=("203.0.113.0/24",),
            tags=("scope:staging", "env:lab"),
            model="router-lab",
            is_staging_scope=True,
            requires_snapshot_sop=True,
        ),
        ServiceRecord(
            name="staging-sw-01",
            display_name="Staging Lab Switch 01",
            kind="switch",
            adapter="ssh",
            vendor="switchos",
            site="lab",
            lifecycle="active",
            mgmt_ip="203.0.113.20",
            serves_subnets=("203.0.113.0/24",),
            tags=("scope:staging", "env:lab"),
            model="switch-24p",
            is_staging_scope=True,
            requires_snapshot_sop=False,
        ),
    )

    fleet_cli = CliSurface(
        tool_name="fleet-cli",
        operations=(
            CliOpSpec(("status",), "read", "R0", ("host", "json")),
            CliOpSpec(("show",), "read", "R0", ("host", "section", "json")),
            CliOpSpec(("interface", "list"), "read", "R0", ("host", "errors", "json")),
            CliOpSpec(("route", "list"), "read", "R0", ("host", "json")),
            CliOpSpec(("fw", "filter", "list"), "read", "R0", ("host", "chain", "json")),
            CliOpSpec(("wg", "peers", "list"), "read", "R0", ("host", "json")),
            CliOpSpec(("snapshot",), "read", "R1", ("host", "scope", "json")),
            CliOpSpec(("fw", "filter", "add"), "write", "W2", ("host", "chain", "action", "src", "comment", "dry-run"), dry_run=True, rollback="snapshot"),
            CliOpSpec(("fw", "filter", "move"), "write", "W2", ("host", "comment", "before", "dry-run"), dry_run=True, rollback="snapshot"),
            CliOpSpec(("fw", "filter", "remove"), "write", "W3", ("host", "comment", "dry-run"), dry_run=True, rollback="snapshot"),
            CliOpSpec(("rollback",), "write", "W3", ("host", "snapshot-id", "dry-run"), dry_run=True),
            CliOpSpec(("reboot",), "irreversible", "W4", ("host", "confirm"), dry_run=False),
        ),
    )

    docs_cli = CliSurface(
        tool_name="docs-cli",
        operations=(
            CliOpSpec(("status",), "read", "R0", ("json",)),
            CliOpSpec(("lint",), "read", "R0", ("json",)),
            CliOpSpec(("doc", "list"), "read", "R0", ("prefix", "status", "json")),
            CliOpSpec(("doc", "get"), "read", "R0", ("path", "json")),
            CliOpSpec(("doc", "search"), "read", "R0", ("query", "mode", "json")),
            CliOpSpec(("doc", "create"), "write", "W2", ("path", "title", "type", "tags", "json"), dry_run=True),
            CliOpSpec(("doc", "update"), "write", "W2", ("path", "status", "json"), dry_run=True),
        ),
    )

    docs = DocsSurface(
        doc_paths=(
            "docs/architecture/overview",
            "docs/architecture/looped-moe-quant",
            "docs/architecture/kv-cache-budget",
            "docs/systems/triton-symbolic-residual",
            "runbooks/firewall-change",
            "runbooks/incident-triage",
            "specs/change-control",
            "specs/symbolic-suffix-decoding",
            "proposals/staging-policy",
        ),
    )

    return WorkspaceSchemaSnapshot(
        services=services,
        fleet_cli=fleet_cli,
        docs_cli=docs_cli,
        docs=docs,
    )


# ---------------------------------------------------------------------------
# Generic Tool Grammar Compiler (EBNF, Draft 2020-12 JSON Schema, Seed Packs)
# ---------------------------------------------------------------------------


def _ebnf_quote(lit: str) -> str:
    escaped = lit.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def validate_ebnf_grammar(grammar: str) -> list[str]:
    """Validate basic structural well-formedness of an XGrammar-compatible EBNF grammar."""
    errors: list[str] = []
    if not grammar or not grammar.strip():
        return ["Empty grammar"]
    defined: set[str] = set()
    referenced: set[str] = set()
    rule_pat = re.compile(r"^\s*([a-zA-Z_][a-zA-Z0-9_-]*)\s*::=\s*(.+)$")
    ident_pat = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_-]*)\b")

    for lineno, raw_line in enumerate(grammar.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = rule_pat.match(line)
        if not m:
            errors.append(f"Line {lineno}: invalid EBNF rule syntax")
            continue
        lhs, rhs = m.group(1), m.group(2)
        defined.add(lhs)
        # Strip quoted literals and bracketed character classes before scanning non-terminals
        stripped = re.sub(r'"(?:\\.|[^"\\])*"', " ", rhs)
        stripped = re.sub(r"\[(?:\\.|[^\]\\])*\]", " ", stripped)
        for ref in ident_pat.findall(stripped):
            referenced.add(ref)

    if "root" not in defined:
        errors.append("Missing required `root` production")
    undef = sorted(referenced - defined)
    if undef:
        errors.append(f"Undefined EBNF non-terminal(s): {undef}")
    return errors


def compile_fleet_cli_ebnf(
    snapshot: WorkspaceSchemaSnapshot,
    *,
    read_only: bool = False,
    staging_only_writes: bool = True,
) -> str:
    """Compile an XGrammar-compatible EBNF grammar for `fleet-cli` commands."""
    ops = [op for op in snapshot.fleet_cli.operations if not (read_only and op.is_mutating)]
    read_ops = [op for op in ops if not op.is_mutating]
    write_ops = [op for op in ops if op.is_mutating]

    all_hosts = sorted(s.name for s in snapshot.services) or ["staging-rtr-01"]
    staging_hosts = sorted(s.name for s in snapshot.services if s.is_staging_scope) or all_hosts
    all_flags = sorted({f for op in ops for f in op.flags} | set(snapshot.fleet_cli.global_flags))

    lines = [
        f'root ::= "{snapshot.fleet_cli.tool_name}" " " cmd',
    ]
    if write_ops and not read_only:
        lines.append("cmd ::= read_cmd | write_cmd")
    else:
        lines.append("cmd ::= read_cmd")

    r_verbs = " | ".join(_ebnf_quote(op.verb) for op in read_ops) or '"status"'
    lines.append(f'read_cmd ::= ({r_verbs}) " --host " any_host extra_flags')
    if write_ops and not read_only:
        w_verbs = " | ".join(_ebnf_quote(op.verb) for op in write_ops)
        w_host_rule = "staging_host" if staging_only_writes else "any_host"
        lines.append(f'write_cmd ::= ({w_verbs}) " --host " {w_host_rule} extra_flags')

    lines.append("any_host ::= " + " | ".join(_ebnf_quote(h) for h in all_hosts))
    if write_ops and not read_only and staging_only_writes:
        lines.append("staging_host ::= " + " | ".join(_ebnf_quote(h) for h in staging_hosts))

    flag_alts = " | ".join(_ebnf_quote(f"--{fl}") for fl in all_flags)
    lines.extend([
        'extra_flags ::= (" " flag_item)*',
        f'flag_item ::= ({flag_alts}) (" " flag_val)?',
        'flag_val ::= [a-zA-Z0-9_./:-]+',
    ])
    grammar = "\n".join(lines) + "\n"
    assert_no_secrets(grammar, context="fleet_cli_ebnf")
    return grammar


def compile_docs_cli_ebnf(snapshot: WorkspaceSchemaSnapshot, *, read_only: bool = False) -> str:
    """Compile an XGrammar-compatible EBNF grammar for `docs-cli` commands."""
    ops = [op for op in snapshot.docs_cli.operations if not (read_only and op.is_mutating)]
    verbs = " | ".join(_ebnf_quote(op.verb) for op in ops) or '"status"'
    all_flags = sorted({f for op in ops for f in op.flags} | set(snapshot.docs_cli.global_flags))
    flag_alts = " | ".join(_ebnf_quote(f"--{fl}") for fl in all_flags)
    paths = " | ".join(_ebnf_quote(p) for p in snapshot.docs.all_targets) or '"docs/architecture/overview"'
    lines = [
        f'root ::= "{snapshot.docs_cli.tool_name}" " " ({verbs}) (" --path " doc_path)? extra_flags',
        f"doc_path ::= {paths}",
        'extra_flags ::= (" " flag_item)*',
        f'flag_item ::= ({flag_alts}) (" " flag_val)?',
        'flag_val ::= [a-zA-Z0-9_./:-]+',
    ]
    grammar = "\n".join(lines) + "\n"
    assert_no_secrets(grammar, context="docs_cli_ebnf")
    return grammar


def compile_doc_link_ebnf(docs: DocsSurface) -> str:
    """Compile a prefix-factored EBNF grammar restricting `[[...]]` links to grounded doc paths."""
    by_prefix: dict[str, list[str]] = defaultdict(list)
    for tgt in docs.all_targets:
        if "/" in tgt:
            pfx, rest = tgt.split("/", 1)
            by_prefix[pfx].append(rest)
        else:
            by_prefix["_root"].append(tgt)

    lines = ['root ::= "[[" target "]]"']
    group_refs: list[str] = []
    for idx, pfx in enumerate(sorted(by_prefix.keys())):
        rname = f"grp_{idx}"
        group_refs.append(rname)
        tails = " | ".join(_ebnf_quote(t) for t in sorted(by_prefix[pfx]))
        if pfx == "_root":
            lines.append(f"{rname} ::= {tails}")
        else:
            lines.append(f'{rname} ::= {_ebnf_quote(pfx + "/")} ({tails})')
    lines.insert(1, "target ::= " + (" | ".join(group_refs) if group_refs else '"docs/architecture/overview"'))
    grammar = "\n".join(lines) + "\n"
    assert_no_secrets(grammar, context="doc_link_ebnf")
    return grammar


def compile_unified_tool_ebnf(snapshot: WorkspaceSchemaSnapshot, *, read_only: bool = False) -> str:
    """Compile a single unified EBNF accepting `fleet-cli`, `docs-cli`, or grounded `[[doc]]` links."""
    f_verbs = [op.verb for op in snapshot.fleet_cli.operations if not (read_only and op.is_mutating)]
    d_verbs = [op.verb for op in snapshot.docs_cli.operations if not (read_only and op.is_mutating)]
    hosts = sorted(s.name for s in snapshot.services) or ["staging-rtr-01"]
    paths = list(snapshot.docs.all_targets) or ["docs/architecture/overview"]
    lines = [
        "root ::= fleet_cmd | docs_cmd | doc_link",
        f'fleet_cmd ::= "{snapshot.fleet_cli.tool_name}" " " (' + " | ".join(_ebnf_quote(v) for v in f_verbs) + ') " --host " host_name (" --json")?',
        f'docs_cmd ::= "{snapshot.docs_cli.tool_name}" " " (' + " | ".join(_ebnf_quote(v) for v in d_verbs) + ') (" --json")?',
        'doc_link ::= "[[" (' + " | ".join(_ebnf_quote(p) for p in paths) + ') "]]"',
        "host_name ::= " + " | ".join(_ebnf_quote(h) for h in hosts),
    ]
    grammar = "\n".join(lines) + "\n"
    assert_no_secrets(grammar, context="unified_tool_ebnf")
    return grammar


def compile_fleet_cli_json_schema(
    snapshot: WorkspaceSchemaSnapshot,
    *,
    read_only: bool = False,
) -> dict[str, Any]:
    """Compile a strict Draft 2020-12 JSON Schema for `fleet-cli` invocations."""
    ops = [op for op in snapshot.fleet_cli.operations if not (read_only and op.is_mutating)]
    verbs = [op.verb for op in ops]
    hosts = sorted(s.name for s in snapshot.services)
    all_flags = sorted({f for op in ops for f in op.flags} | set(snapshot.fleet_cli.global_flags))
    schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "FleetCliInvocation",
        "type": "object",
        "additionalProperties": False,
        "required": ["tool", "verb", "host"],
        "properties": {
            "tool": {"type": "string", "const": snapshot.fleet_cli.tool_name},
            "verb": {"type": "string", "enum": verbs},
            "host": {"type": "string", "enum": hosts},
            "flags": {
                "type": "object",
                "additionalProperties": False,
                "properties": {fl: {"type": ["string", "integer", "boolean"]} for fl in all_flags},
            },
            "json_output": {"type": "boolean"},
        },
    }
    assert_no_secrets(json.dumps(schema, sort_keys=True), context="fleet_cli_json_schema")
    return schema


def compile_docs_cli_json_schema(
    snapshot: WorkspaceSchemaSnapshot,
    *,
    read_only: bool = False,
) -> dict[str, Any]:
    """Compile a strict Draft 2020-12 JSON Schema for `docs-cli` invocations."""
    ops = [op for op in snapshot.docs_cli.operations if not (read_only and op.is_mutating)]
    verbs = [op.verb for op in ops]
    all_flags = sorted({f for op in ops for f in op.flags} | set(snapshot.docs_cli.global_flags))
    schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "DocsCliInvocation",
        "type": "object",
        "additionalProperties": False,
        "required": ["tool", "verb"],
        "properties": {
            "tool": {"type": "string", "const": snapshot.docs_cli.tool_name},
            "verb": {"type": "string", "enum": verbs},
            "path": {"type": "string", "enum": list(snapshot.docs.all_targets)},
            "flags": {
                "type": "object",
                "additionalProperties": False,
                "properties": {fl: {"type": ["string", "integer", "boolean"]} for fl in all_flags},
            },
            "metadata": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "type": {"type": "string", "enum": list(snapshot.docs.doc_types)},
                    "status": {"type": "string", "enum": list(snapshot.docs.task_statuses)},
                    "search_mode": {"type": "string", "enum": list(snapshot.docs.search_modes)},
                },
            },
        },
    }
    assert_no_secrets(json.dumps(schema, sort_keys=True), context="docs_cli_json_schema")
    return schema


def compile_doc_link_json_schema(docs: DocsSurface) -> dict[str, Any]:
    """Compile a strict Draft 2020-12 JSON Schema restricting links to grounded targets."""
    schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "GroundedDocLink",
        "type": "object",
        "additionalProperties": False,
        "required": ["target"],
        "properties": {
            "target": {"type": "string", "enum": list(docs.all_targets)},
            "heading": {"type": "string"},
            "alias": {"type": "string"},
        },
    }
    assert_no_secrets(json.dumps(schema, sort_keys=True), context="doc_link_json_schema")
    return schema


def build_vllm_extra_body(
    *,
    guided_grammar: str | None = None,
    guided_json: Mapping[str, Any] | None = None,
    guided_decoding_backend: str = "xgrammar",
) -> dict[str, Any]:
    """Build a vLLM `extra_body` payload for XGrammar / JSON structured decoding."""
    body: dict[str, Any] = {"guided_decoding_backend": guided_decoding_backend}
    if guided_grammar is not None:
        body["guided_grammar"] = guided_grammar
    if guided_json is not None:
        body["guided_json"] = dict(guided_json)
    return body


def build_sglang_sampling_params(
    *,
    ebnf: str | None = None,
    json_schema: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an SGLang `sampling_params` structured-decoding constraint payload."""
    params: dict[str, Any] = {}
    if ebnf is not None:
        params["ebnf"] = ebnf
    if json_schema is not None:
        params["json_schema"] = json.dumps(json_schema, sort_keys=True)
    return params


# ---------------------------------------------------------------------------
# SuffixDecoding Seed Pack Builder & Cascaded Speculative Simulator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeedDocument:
    doc_id: str
    domain: str
    text: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class SuffixSeedPack:
    """Deterministic SuffixDecoding corpus seed pack backed by `SymbolicSuffixIndex`."""

    documents: tuple[SeedDocument, ...]
    fingerprint: str
    total_tokens: int
    domain_counts: dict[str, int]
    compile_ms: float

    def to_suffix_index(self, **index_kwargs: Any) -> SymbolicSuffixIndex:
        idx = SymbolicSuffixIndex(**index_kwargs)
        for doc in self.documents:
            idx.add_document(doc.text)
        return idx

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "sliderule-suffix-seed-pack",
            "fingerprint": self.fingerprint,
            "total_docs": len(self.documents),
            "total_tokens": self.total_tokens,
            "domain_counts": dict(self.domain_counts),
            "compile_ms": round(self.compile_ms, 3),
            "documents": [
                {"doc_id": d.doc_id, "domain": d.domain, "tags": list(d.tags), "text": d.text}
                for d in self.documents
            ],
        }

    def to_jsonl(self) -> str:
        lines = [
            json.dumps(
                {"doc_id": d.doc_id, "domain": d.domain, "tags": list(d.tags), "text": d.text},
                sort_keys=True,
                ensure_ascii=False,
            )
            for d in self.documents
        ]
        return "\n".join(lines) + ("\n" if lines else "")


def build_suffix_seed_pack(snapshot: WorkspaceSchemaSnapshot) -> SuffixSeedPack:
    """Build a deterministic SuffixDecoding seed pack from a generic `WorkspaceSchemaSnapshot`."""
    t0 = time.perf_counter()
    docs: list[SeedDocument] = []
    domain_counts: dict[str, int] = defaultdict(int)

    for svc in snapshot.services:
        scope_lbl = "staging" if svc.is_staging_scope else "production"
        sop_lbl = "required" if svc.requires_snapshot_sop else "optional"
        parts = [
            f"host={svc.name}",
            f"mgmt={svc.mgmt_ip}",
            f"site={svc.site}",
            f"vendor={svc.vendor}",
            f"kind={svc.kind}",
            f"adapter={svc.adapter}",
            f"scope={scope_lbl}",
            f"snapshot_sop={sop_lbl}",
        ]
        if svc.overlay_ip:
            parts.insert(2, f"overlay={svc.overlay_ip}")
        if svc.serves_subnets:
            parts.append(f"subnets={','.join(svc.serves_subnets)}")
        lines = [
            " ".join(parts),
            f"{snapshot.fleet_cli.tool_name} snapshot --host {svc.name} --scope firewall --json",
            f"{snapshot.fleet_cli.tool_name} fw filter list --host {svc.name} --chain forward --json",
            f"{snapshot.fleet_cli.tool_name} interface list --host {svc.name} --errors --json",
        ]
        if svc.is_staging_scope:
            lines.append(
                f'{snapshot.fleet_cli.tool_name} fw filter add --host {svc.name} --chain forward --action drop --src 198.51.100.77 --comment "staging-test"'
            )
        text = "\n".join(lines)
        assert_no_secrets(text, context=f"seed:fleet:{svc.name}")
        docs.append(SeedDocument(f"fleet:{svc.name}", "fleet", text, (svc.site, svc.vendor, scope_lbl)))
        domain_counts["fleet"] += 1

    op_lines = [
        f"{snapshot.fleet_cli.tool_name} {op.verb} "
        + " ".join(f"--{f}" for f in op.flags[:6])
        + f" | effect={op.effect} class={op.op_class}"
        for op in snapshot.fleet_cli.operations
    ]
    op_text = "\n".join(op_lines)
    assert_no_secrets(op_text, context="seed:fleet_cli")
    docs.append(SeedDocument("cli:fleet:ops", "fleet_cli", op_text, ("fleet-cli", "schema")))
    domain_counts["fleet_cli"] += 1

    doc_cli_lines = [
        f"{snapshot.docs_cli.tool_name} {op.verb} "
        + " ".join(f"--{f}" for f in op.flags[:6])
        + f" | write={str(op.is_mutating).lower()}"
        for op in snapshot.docs_cli.operations
    ]
    doc_cli_text = "\n".join(doc_cli_lines)
    assert_no_secrets(doc_cli_text, context="seed:docs_cli")
    docs.append(SeedDocument("cli:docs:ops", "docs_cli", doc_cli_text, ("docs-cli", "schema")))
    domain_counts["docs_cli"] += 1

    by_folder: dict[str, list[str]] = defaultdict(list)
    for tgt in snapshot.docs.all_targets:
        fld = tgt.split("/", 1)[0] if "/" in tgt else "root"
        by_folder[fld].append(f"[[{tgt}]]")
    for fld in sorted(by_folder.keys()):
        txt = "\n".join(by_folder[fld])
        assert_no_secrets(txt, context=f"seed:docs:{fld}")
        docs.append(SeedDocument(f"docs:{fld}", "doc_links", txt, ("docs", fld)))
        domain_counts["doc_links"] += 1

    h = hashlib.sha256()
    total_tokens = 0
    for d in docs:
        h.update(d.doc_id.encode("utf-8"))
        h.update(b"\x00")
        h.update(d.text.encode("utf-8"))
        h.update(b"\x1e")
        total_tokens += len(tokenize_symbolic(d.text))

    return SuffixSeedPack(
        documents=tuple(docs),
        fingerprint=h.hexdigest(),
        total_tokens=total_tokens,
        domain_counts=dict(sorted(domain_counts.items())),
        compile_ms=(time.perf_counter() - t0) * 1000.0,
    )


def compile_tool_grammars(
    snapshot: WorkspaceSchemaSnapshot | None = None,
    *,
    read_only: bool = False,
) -> dict[str, Any]:
    """Compile all EBNF grammars, strict JSON Schemas, and SuffixSeedPack in one call."""
    snap = snapshot if snapshot is not None else build_demo_schema_snapshot()
    return {
        "ebnf": {
            "fleet_cli": compile_fleet_cli_ebnf(snap, read_only=read_only),
            "docs_cli": compile_docs_cli_ebnf(snap, read_only=read_only),
            "doc_links": compile_doc_link_ebnf(snap.docs),
            "unified": compile_unified_tool_ebnf(snap, read_only=read_only),
        },
        "json_schema": {
            "fleet_cli": compile_fleet_cli_json_schema(snap, read_only=read_only),
            "docs_cli": compile_docs_cli_json_schema(snap, read_only=read_only),
            "doc_links": compile_doc_link_json_schema(snap.docs),
        },
        "seed_pack": build_suffix_seed_pack(snap),
    }


@dataclass(frozen=True)
class DraftSimulationSummary:
    """Lossless speculative-decoding simulation summary (Baseline AR vs Symbolic vs Cascaded)."""

    n_sequences: int
    total_tokens: int
    baseline_target_steps: int
    symbolic_only_target_steps: int
    cascaded_target_steps: int
    symbolic_only_mean_tokens_per_step: float
    cascaded_mean_tokens_per_step: float
    symbolic_hit_rate: float
    mean_symbolic_accepted_len_on_hit: float
    symbolic_only_effective_speedup: float
    cascaded_effective_speedup: float
    exact_reconstruction: bool
    symbolic_draft_cpu_ms_total: float
    symbolic_draft_us_per_step: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_sequences": self.n_sequences,
            "total_tokens": self.total_tokens,
            "baseline_target_steps": self.baseline_target_steps,
            "symbolic_only_target_steps": self.symbolic_only_target_steps,
            "cascaded_target_steps": self.cascaded_target_steps,
            "symbolic_only_mean_tokens_per_step": round(self.symbolic_only_mean_tokens_per_step, 4),
            "cascaded_mean_tokens_per_step": round(self.cascaded_mean_tokens_per_step, 4),
            "symbolic_hit_rate": round(self.symbolic_hit_rate, 4),
            "mean_symbolic_accepted_len_on_hit": round(self.mean_symbolic_accepted_len_on_hit, 4),
            "symbolic_only_effective_speedup": round(self.symbolic_only_effective_speedup, 4),
            "cascaded_effective_speedup": round(self.cascaded_effective_speedup, 4),
            "exact_reconstruction": self.exact_reconstruction,
            "symbolic_draft_cpu_ms_total": round(self.symbolic_draft_cpu_ms_total, 4),
            "symbolic_draft_us_per_step": round(self.symbolic_draft_us_per_step, 2),
        }


class CascadedDraftSimulator:
    """Offline lossless speculative-decoding simulator (CPU SuffixAutomaton + Neural Drafter)."""

    def __init__(
        self,
        suffix_index: SymbolicSuffixIndex,
        *,
        symbolic_max_draft: int = 8,
        symbolic_min_match_len: int = 2,
        symbolic_min_prob: float = 0.55,
        neural_max_draft: int = 4,
        neural_accept_prob: float = 0.65,
        neural_draft_cost_ratio: float = 0.05,
        symbolic_draft_cost_ratio: float = 0.004,
        cascade_min_symbolic_draft: int = 2,
        seed: int = 20261202,
    ) -> None:
        self.index = suffix_index
        self.symbolic_max_draft = int(max(symbolic_max_draft, 1))
        self.symbolic_min_match_len = int(max(symbolic_min_match_len, 1))
        self.symbolic_min_prob = float(symbolic_min_prob)
        self.neural_max_draft = int(max(neural_max_draft, 0))
        self.neural_accept_prob = float(min(max(neural_accept_prob, 0.0), 1.0))
        self.neural_draft_cost_ratio = float(max(neural_draft_cost_ratio, 0.0))
        self.symbolic_draft_cost_ratio = float(max(symbolic_draft_cost_ratio, 0.0))
        self.cascade_min_symbolic_draft = int(max(cascade_min_symbolic_draft, 1))
        self.seed = int(seed)

    def _simulate_mode(
        self,
        sequences: Sequence[str],
        *,
        use_neural_fallback: bool,
    ) -> tuple[int, int, int, int, float, bool, float]:
        rng = random.Random(self.seed)
        total_tokens = 0
        target_steps = 0
        sym_hits = 0
        sym_accepted_sum = 0
        total_norm_cost = 0.0
        all_exact = True
        sym_cpu_sec = 0.0

        for text in sequences:
            toks = tokenize_symbolic(text)
            if not toks:
                continue
            total_tokens += len(toks)
            reconstructed: list[str] = []
            pos = 0
            while pos < len(toks):
                target_steps += 1
                prefix = toks[:pos]
                t0 = time.perf_counter()
                draft_objs = self.index.draft_continuation(
                    prefix,
                    max_draft=self.symbolic_max_draft,
                    min_match_len=self.symbolic_min_match_len,
                    min_prob=self.symbolic_min_prob,
                    indoc_tokens=prefix,
                )
                sym_cpu_sec += time.perf_counter() - t0
                drafted = [d.token for d in draft_objs]

                if len(drafted) >= self.cascade_min_symbolic_draft or (drafted and not use_neural_fallback):
                    sym_hits += 1
                    accepted = 0
                    for d_tok in drafted:
                        if pos + accepted < len(toks) and toks[pos + accepted] == d_tok:
                            accepted += 1
                        else:
                            break
                    sym_accepted_sum += accepted
                    step_emit = min(len(toks) - pos, accepted + 1)
                    total_norm_cost += 1.0 + self.symbolic_draft_cost_ratio * len(drafted)
                elif use_neural_fallback and self.neural_max_draft > 0:
                    accepted = 0
                    rem = len(toks) - pos
                    k_draft = min(self.neural_max_draft, max(rem - 1, 0))
                    for _ in range(k_draft):
                        if rng.random() < self.neural_accept_prob:
                            accepted += 1
                        else:
                            break
                    step_emit = min(rem, accepted + 1)
                    total_norm_cost += 1.0 + self.neural_draft_cost_ratio * k_draft
                else:
                    step_emit = 1
                    total_norm_cost += 1.0

                emitted = toks[pos : pos + step_emit]
                reconstructed.extend(emitted)
                pos += step_emit

            if reconstructed != toks:
                all_exact = False

        return total_tokens, target_steps, sym_hits, sym_accepted_sum, total_norm_cost, all_exact, sym_cpu_sec

    def simulate(self, sequences: Sequence[str]) -> DraftSimulationSummary:
        tot1, steps_sym, hits_sym, acc_sym, cost_sym, exact_sym, cpu_sec = self._simulate_mode(
            sequences, use_neural_fallback=False
        )
        _, steps_cas, _, _, cost_cas, exact_cas, _ = self._simulate_mode(
            sequences, use_neural_fallback=True
        )
        baseline_steps = max(tot1, 1)
        sym_steps = max(steps_sym, 1)
        cas_steps = max(steps_cas, 1)
        return DraftSimulationSummary(
            n_sequences=len(sequences),
            total_tokens=tot1,
            baseline_target_steps=tot1,
            symbolic_only_target_steps=steps_sym,
            cascaded_target_steps=steps_cas,
            symbolic_only_mean_tokens_per_step=tot1 / float(sym_steps),
            cascaded_mean_tokens_per_step=tot1 / float(cas_steps),
            symbolic_hit_rate=hits_sym / float(sym_steps),
            mean_symbolic_accepted_len_on_hit=(acc_sym / float(hits_sym)) if hits_sym > 0 else 0.0,
            symbolic_only_effective_speedup=baseline_steps / max(cost_sym, 1e-9),
            cascaded_effective_speedup=baseline_steps / max(cost_cas, 1e-9),
            exact_reconstruction=bool(exact_sym and exact_cas),
            symbolic_draft_cpu_ms_total=cpu_sec * 1000.0,
            symbolic_draft_us_per_step=(cpu_sec * 1e6) / float(sym_steps),
        )


# ---------------------------------------------------------------------------
# Collision-Safe Inline Probe Delimiters & Parsing
# ---------------------------------------------------------------------------

DEFAULT_PROBE_OPEN = "[[probe:"
DEFAULT_PROBE_CLOSE = "]]>"
DEFAULT_RESULT_OPEN = "[[probe_result|"
DEFAULT_RESULT_CLOSE = "]]>"

LEGACY_PROBE_OPEN = "<|probe:"
LEGACY_PROBE_CLOSE = "|>"
LEGACY_RESULT_OPEN = "<|probe_result|"
LEGACY_RESULT_CLOSE = "|>"


def _compile_probe_tag_re(probe_open: str, probe_close: str) -> re.Pattern[str]:
    eo = re.escape(probe_open)
    ec = re.escape(probe_close)
    return re.compile(rf"{eo}([a-zA-Z0-9_-]+)((?:\|(?:(?!{ec})[^|])*)*){ec}")


def _compile_strip_re(
    probe_open: str,
    probe_close: str,
    result_open: str,
    result_close: str,
) -> re.Pattern[str]:
    eo = re.escape(probe_open)
    ec = re.escape(probe_close)
    ro = re.escape(result_open)
    rc = re.escape(result_close)
    return re.compile(rf"(?:{eo}(?:(?!{ec}).)+{ec}|{ro}[\s\S]*?{rc})")


_DEFAULT_PROBE_TAG_RE = _compile_probe_tag_re(DEFAULT_PROBE_OPEN, DEFAULT_PROBE_CLOSE)
_LEGACY_PROBE_TAG_RE = _compile_probe_tag_re(LEGACY_PROBE_OPEN, LEGACY_PROBE_CLOSE)
_DEFAULT_STRIP_RE = _compile_strip_re(
    DEFAULT_PROBE_OPEN, DEFAULT_PROBE_CLOSE, DEFAULT_RESULT_OPEN, DEFAULT_RESULT_CLOSE
)
_LEGACY_STRIP_RE = _compile_strip_re(
    LEGACY_PROBE_OPEN, LEGACY_PROBE_CLOSE, LEGACY_RESULT_OPEN, LEGACY_RESULT_CLOSE
)


def resolve_result_delimiters(
    probe_open: str,
    probe_close: str,
    result_open: str | None = None,
    result_close: str | None = None,
) -> tuple[str, str]:
    """Derive matching result delimiters for a given `(probe_open, probe_close)` pair."""
    if result_open is not None and result_close is not None:
        return result_open, result_close
    if probe_open == DEFAULT_PROBE_OPEN and probe_close == DEFAULT_PROBE_CLOSE:
        return result_open or DEFAULT_RESULT_OPEN, result_close or DEFAULT_RESULT_CLOSE
    if probe_open == LEGACY_PROBE_OPEN and probe_close == LEGACY_PROBE_CLOSE:
        return result_open or LEGACY_RESULT_OPEN, result_close or LEGACY_RESULT_CLOSE
    derived_open = (
        probe_open[:-1] + "_result|"
        if probe_open.endswith(":")
        else f"{probe_open}_result|"
    )
    return result_open or derived_open, result_close or probe_close


ALLOWED_FLEET_FIELDS = frozenset({
    "mgmt_ip",
    "overlay_ip",
    "site",
    "vendor",
    "adapter",
    "kind",
    "model",
    "lifecycle",
    "serves_subnets",
    "tags",
    "is_staging_scope",
    "requires_snapshot_sop",
    "summary",
})

_FORBIDDEN_PROBE_PATH_SUBSTRINGS = (
    ".git",
    ".env",
    "secret",
    "credential",
    "keystore",
    "private_key",
    "private-key",
    "id_rsa",
    "id_ed25519",
)


@dataclass(frozen=True)
class ParsedProbe:
    raw_tag: str
    kind: str
    params: dict[str, str]
    probe_open: str = DEFAULT_PROBE_OPEN
    probe_close: str = DEFAULT_PROBE_CLOSE


@dataclass(frozen=True)
class ProbeExecutionRecord:
    raw_tag: str
    kind: str
    params: dict[str, str]
    result: dict[str, Any]
    formatted_result: str
    latency_ms: float


def parse_probe_tag(
    raw_tag: str,
    *,
    probe_open: str | None = None,
    probe_close: str | None = None,
) -> ParsedProbe | None:
    """Parse a probe tag (default `[[probe:kind|k=v]]>`, legacy `<|probe:kind|k=v|>`, or custom)."""
    text = raw_tag.strip()
    m: re.Match[str] | None = None
    used_open = DEFAULT_PROBE_OPEN
    used_close = DEFAULT_PROBE_CLOSE

    if probe_open is not None and probe_close is not None:
        m = _compile_probe_tag_re(probe_open, probe_close).search(text)
        used_open, used_close = probe_open, probe_close
    else:
        m = _DEFAULT_PROBE_TAG_RE.search(text)
        if m is not None:
            used_open, used_close = DEFAULT_PROBE_OPEN, DEFAULT_PROBE_CLOSE
        else:
            m = _LEGACY_PROBE_TAG_RE.search(text)
            if m is not None:
                used_open, used_close = LEGACY_PROBE_OPEN, LEGACY_PROBE_CLOSE
    if m is None:
        return None
    kind = m.group(1).strip().lower()
    rest = m.group(2) or ""
    params: dict[str, str] = {}
    for seg in rest.split("|"):
        seg = seg.strip()
        if not seg:
            continue
        if "=" in seg:
            k, v = seg.split("=", 1)
            params[k.strip().lower()] = v.strip()
    return ParsedProbe(
        raw_tag=m.group(0),
        kind=kind,
        params=params,
        probe_open=used_open,
        probe_close=used_close,
    )


def format_probe_result(
    payload: Mapping[str, Any],
    *,
    result_open: str = DEFAULT_RESULT_OPEN,
    result_close: str = DEFAULT_RESULT_CLOSE,
) -> str:
    """Serialize a probe result dict into `<result_open>{...}<result_close>` with secret guard."""
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert_no_secrets(body, context="inline_probe_result")
    return f"{result_open}{body}{result_close}"


def strip_probe_markup(
    text: str,
    *,
    probe_open: str | None = None,
    probe_close: str | None = None,
    result_open: str | None = None,
    result_close: str | None = None,
) -> str:
    """Remove inline probe tags and results while preserving normal `[[doc/links]]`."""
    cleaned = text
    if probe_open is not None and probe_close is not None:
        r_open, r_close = resolve_result_delimiters(probe_open, probe_close, result_open, result_close)
        cleaned = _compile_strip_re(probe_open, probe_close, r_open, r_close).sub("", cleaned)
    cleaned = _DEFAULT_STRIP_RE.sub("", cleaned)
    cleaned = _LEGACY_STRIP_RE.sub("", cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


# ---------------------------------------------------------------------------
# Sub-Millisecond In-Process Micro-Probe Engine
# ---------------------------------------------------------------------------


class InlineProbeEngine:
    """Deterministic `<1 ms` in-process micro-probe engine backed by a `WorkspaceSchemaSnapshot`."""

    def __init__(
        self,
        *,
        snapshot: WorkspaceSchemaSnapshot | None = None,
        staging_only_writes: bool = True,
    ) -> None:
        self.staging_only_writes = bool(staging_only_writes)
        self._services: dict[str, ServiceRecord] = {}
        self._ops: dict[str, CliOpSpec] = {}
        self._doc_exact: dict[str, str] = {}
        self._protected_prefixes: tuple[str, ...] = ()
        self.hot_reload(snapshot=snapshot or build_demo_schema_snapshot())

    def hot_reload(self, *, snapshot: WorkspaceSchemaSnapshot) -> float:
        """Reload service inventory, CLI ops, and doc index in place. Returns reload ms."""
        t0 = time.perf_counter()
        svc_map: dict[str, ServiceRecord] = {}
        for svc in snapshot.services:
            svc_map[svc.name.lower()] = svc
            if svc.display_name:
                svc_map.setdefault(svc.display_name.lower(), svc)
        ops_map = {op.verb.lower(): op for op in snapshot.fleet_cli.operations}
        doc_exact = {p.lower(): p for p in snapshot.docs.all_targets}
        self._services = svc_map
        self._ops = ops_map
        self._doc_exact = doc_exact
        self._protected_prefixes = tuple(p.lower() for p in snapshot.docs.protected_prefixes)
        return (time.perf_counter() - t0) * 1000.0

    def probe_fleet(self, host: str, field: str = "summary") -> dict[str, Any]:
        """Sanitized host metadata lookup (strict field allowlist, fail-closed on secret fields)."""
        key = host.strip().lower()
        fld = field.strip().lower()
        if fld not in ALLOWED_FLEET_FIELDS:
            return {"ok": False, "probe": "fleet", "host": host, "error": "FIELD_NOT_ALLOWED"}
        svc = self._services.get(key)
        if svc is None:
            return {"ok": False, "probe": "fleet", "host": host, "error": "HOST_NOT_FOUND"}
        if fld == "summary":
            return {
                "ok": True,
                "probe": "fleet",
                "host": svc.name,
                "mgmt_ip": svc.mgmt_ip,
                "site": svc.site,
                "vendor": svc.vendor,
                "kind": svc.kind,
                "is_staging_scope": svc.is_staging_scope,
            }
        return {"ok": True, "probe": "fleet", "host": svc.name, "field": fld, "value": getattr(svc, fld)}

    def probe_scope(self, host: str, verb: str) -> dict[str, Any]:
        """Exact staging-scope and snapshot-before-write policy check."""
        svc = self._services.get(host.strip().lower())
        if svc is None:
            return {"ok": False, "probe": "scope", "host": host, "verdict": "DENY_UNKNOWN_HOST"}
        v_low = " ".join(verb.strip().lower().split())
        op = self._ops.get(v_low)
        is_mutating = op.is_mutating if op is not None else any(
            w in v_low.split() for w in ("add", "remove", "move", "set", "delete", "rollback", "reboot")
        )
        if not is_mutating:
            return {
                "ok": True,
                "probe": "scope",
                "host": svc.name,
                "verb": v_low,
                "verdict": "ALLOW_READ",
                "requires_snapshot_sop": False,
            }
        if self.staging_only_writes and not svc.is_staging_scope:
            return {
                "ok": True,
                "probe": "scope",
                "host": svc.name,
                "verb": v_low,
                "verdict": "DENY_PRODUCTION_WRITE",
                "requires_snapshot_sop": svc.requires_snapshot_sop,
            }
        if svc.requires_snapshot_sop:
            return {
                "ok": True,
                "probe": "scope",
                "host": svc.name,
                "verb": v_low,
                "verdict": "ALLOW_WITH_SNAPSHOT",
                "requires_snapshot_sop": True,
            }
        return {
            "ok": True,
            "probe": "scope",
            "host": svc.name,
            "verb": v_low,
            "verdict": "ALLOW_STAGING_WRITE",
            "requires_snapshot_sop": False,
        }

    def probe_doc(self, path: str) -> dict[str, Any]:
        """Grounded doc-path existence and protection check (fail-closed on traversal/secrets)."""
        raw = path.strip()
        low = raw.lower()
        if (
            not raw
            or raw.startswith(("/", "\\", "~"))
            or ".." in raw
            or "://" in raw
            or ":" in raw
            or any(sub in low for sub in _FORBIDDEN_PROBE_PATH_SUBSTRINGS)
        ):
            return {"ok": False, "probe": "doc", "path": raw, "error": "PATH_TRAVERSAL_REJECTED"}
        norm = posixpath.normpath(raw.replace("\\", "/")).lstrip("./")
        if norm.startswith("..") or norm.startswith("/"):
            return {"ok": False, "probe": "doc", "path": raw, "error": "PATH_TRAVERSAL_REJECTED"}
        norm_no_ext = norm[:-3] if norm.lower().endswith(".md") else norm
        canonical = self._doc_exact.get(norm_no_ext.lower())
        exists = canonical is not None
        protected = any((canonical or norm_no_ext).lower().startswith(p) for p in self._protected_prefixes)
        return {
            "ok": True,
            "probe": "doc",
            "path": canonical or norm_no_ext,
            "exists": exists,
            "protected": protected,
        }

    def probe_cidr(self, *, ip: str, net: str) -> dict[str, Any]:
        """Exact IPv4/IPv6 CIDR membership and network metadata."""
        try:
            addr = ipaddress.ip_address(ip.strip())
            network = ipaddress.ip_network(net.strip(), strict=False)
        except ValueError as exc:
            return {"ok": False, "probe": "cidr", "error": f"INVALID_IP_OR_CIDR:{exc}"}
        if addr.version != network.version:
            return {"ok": False, "probe": "cidr", "error": "IP_VERSION_MISMATCH"}
        return {
            "ok": True,
            "probe": "cidr",
            "ip": str(addr),
            "net": str(network),
            "in_subnet": addr in network,
            "network_address": str(network.network_address),
            "broadcast_address": str(network.broadcast_address),
            "prefixlen": network.prefixlen,
        }

    def execute_tag(
        self,
        tag: str,
        *,
        probe_open: str | None = None,
        probe_close: str | None = None,
        result_open: str | None = None,
        result_close: str | None = None,
    ) -> ProbeExecutionRecord:
        """Parse and execute one probe tag, returning result + sub-ms execution timing."""
        t0 = time.perf_counter()
        parsed = parse_probe_tag(tag, probe_open=probe_open, probe_close=probe_close)
        if parsed is None:
            r_open, r_close = resolve_result_delimiters(
                probe_open or DEFAULT_PROBE_OPEN,
                probe_close or DEFAULT_PROBE_CLOSE,
                result_open,
                result_close,
            )
            res: dict[str, Any] = {"ok": False, "error": "MALFORMED_PROBE_TAG"}
            kind = "unknown"
            params: dict[str, str] = {}
        else:
            r_open, r_close = resolve_result_delimiters(
                parsed.probe_open, parsed.probe_close, result_open, result_close
            )
            kind = parsed.kind
            params = parsed.params
            if kind in ("fleet", "net"):
                host = params.get("host") or params.get("device") or ""
                res = self.probe_fleet(host=host, field=params.get("field", "summary"))
            elif kind == "scope":
                host = params.get("host") or params.get("device") or ""
                res = self.probe_scope(host=host, verb=params.get("verb", ""))
            elif kind == "doc":
                res = self.probe_doc(params.get("path", ""))
            elif kind == "cidr":
                res = self.probe_cidr(ip=params.get("ip", ""), net=params.get("net", ""))
            else:
                res = {"ok": False, "probe": kind, "error": "UNKNOWN_PROBE_KIND"}

        formatted = format_probe_result(res, result_open=r_open, result_close=r_close)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ProbeExecutionRecord(
            raw_tag=tag,
            kind=kind,
            params=params,
            result=res,
            formatted_result=formatted,
            latency_ms=elapsed_ms,
        )


# ---------------------------------------------------------------------------
# Streaming Decode Interceptor (`InlineProbeSession`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InlineDecodeResult:
    """Full output and latency telemetry of one inline-probe decode session."""

    final_text: str
    clean_text: str
    probes: tuple[ProbeExecutionRecord, ...]
    num_segments: int
    total_probe_latency_ms: float
    mean_probe_latency_ms: float
    max_probe_latency_ms: float
    total_wall_latency_ms: float
    probe_overhead_pct: float
    stopped_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_text": self.final_text,
            "clean_text": self.clean_text,
            "num_probes": len(self.probes),
            "num_segments": self.num_segments,
            "total_probe_latency_ms": round(self.total_probe_latency_ms, 4),
            "mean_probe_latency_ms": round(self.mean_probe_latency_ms, 4),
            "max_probe_latency_ms": round(self.max_probe_latency_ms, 4),
            "total_wall_latency_ms": round(self.total_wall_latency_ms, 4),
            "probe_overhead_pct": round(self.probe_overhead_pct, 3),
            "stopped_reason": self.stopped_reason,
            "probes": [
                {
                    "tag": p.raw_tag,
                    "kind": p.kind,
                    "result": p.result,
                    "latency_ms": round(p.latency_ms, 4),
                }
                for p in self.probes
            ],
        }


class InlineProbeSession:
    """Streaming decode interceptor over OpenAI / vLLM / SGLang with collision-safe delimiters.

    Defaults to `probe_open="[[probe:"` / `probe_close="]]>"` (`stop=["]]>"]`) so native
    model tokens ending in `|>` (`<|content_thinking|>`, `<|content_text|>`, `<|im_end|>`)
    never trigger premature stops in `/v1/chat/completions`.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        engine: InlineProbeEngine,
        api_key: str | None = None,
        api_mode: str = "chat",  # "chat" | "completions"
        stream: bool = True,
        max_probes: int = 8,
        max_tokens_per_segment: int = 256,
        temperature: float = 0.0,
        timeout_sec: float = 60.0,
        extra_stop: Sequence[str] = (),
        probe_open: str = DEFAULT_PROBE_OPEN,
        probe_close: str = DEFAULT_PROBE_CLOSE,
        result_open: str | None = None,
        result_close: str | None = None,
    ) -> None:
        if api_mode not in ("completions", "chat"):
            raise ValueError(f"Unsupported api_mode={api_mode!r}; expected 'completions' or 'chat'")
        if not probe_open or not probe_close:
            raise ValueError("probe_open and probe_close must be non-empty strings")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.engine = engine
        self.api_key = api_key
        self.api_mode = api_mode
        self.stream = bool(stream)
        self.max_probes = int(max(max_probes, 0))
        self.max_tokens_per_segment = int(max(max_tokens_per_segment, 1))
        self.temperature = float(temperature)
        self.timeout_sec = float(timeout_sec)
        self.extra_stop = tuple(extra_stop)
        self.probe_open = str(probe_open)
        self.probe_close = str(probe_close)
        self.result_open, self.result_close = resolve_result_delimiters(
            self.probe_open, self.probe_close, result_open, result_close
        )

    def _endpoint_url(self) -> str:
        if self.api_mode == "completions":
            if self.base_url.endswith("/v1/completions"):
                return self.base_url
            if self.base_url.endswith("/v1"):
                return f"{self.base_url}/completions"
            return f"{self.base_url}/v1/completions"
        if self.base_url.endswith("/v1/chat/completions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    def _request_segment(
        self,
        *,
        prompt: str | None = None,
        messages: Sequence[Mapping[str, Any]] | None = None,
        assistant_prefix: str = "",
        on_chunk: Callable[[str], None] | None = None,
    ) -> tuple[str, str]:
        stops = list(dict.fromkeys([self.probe_close, *self.extra_stop]))
        if self.api_mode == "completions":
            payload: dict[str, Any] = {
                "model": self.model,
                "prompt": f"{prompt or ''}{assistant_prefix}",
                "max_tokens": self.max_tokens_per_segment,
                "temperature": self.temperature,
                "stop": stops,
                "stream": self.stream,
            }
        else:
            req_msgs = [dict(m) for m in (messages or ())]
            if assistant_prefix:
                req_msgs.append({"role": "assistant", "content": assistant_prefix})
            payload = {
                "model": self.model,
                "messages": req_msgs,
                "max_tokens": self.max_tokens_per_segment,
                "temperature": self.temperature,
                "stop": stops,
                "stream": self.stream,
            }
            if assistant_prefix:
                payload["continue_final_message"] = True
                payload["add_generation_prompt"] = False

        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if self.stream else "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            self._endpoint_url(),
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        chunks: list[str] = []
        finish_reason = "stop"
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if self.stream and "text/event-stream" in ctype:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    obj = json.loads(data_str)
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    ch0 = choices[0]
                    if self.api_mode == "completions":
                        piece = ch0.get("text") or ""
                    else:
                        delta = ch0.get("delta") or {}
                        piece = delta.get("content") or ""
                    if piece:
                        chunks.append(piece)
                        if on_chunk is not None:
                            on_chunk(piece)
                    if ch0.get("finish_reason"):
                        finish_reason = str(ch0["finish_reason"])
            else:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
                choices = body.get("choices") or []
                if choices:
                    ch0 = choices[0]
                    if self.api_mode == "completions":
                        piece = str(ch0.get("text") or "")
                    else:
                        msg = ch0.get("message") or {}
                        piece = str(msg.get("content") or "")
                    if piece:
                        chunks.append(piece)
                        if on_chunk is not None:
                            on_chunk(piece)
                    if ch0.get("finish_reason"):
                        finish_reason = str(ch0["finish_reason"])
        return "".join(chunks), finish_reason

    @staticmethod
    def _extract_pending_probe(
        segment_text: str,
        *,
        finish_reason: str = "stop",
        probe_open: str = DEFAULT_PROBE_OPEN,
        probe_close: str = DEFAULT_PROBE_CLOSE,
    ) -> tuple[str, str] | None:
        """Detect an unclosed `<probe_open>...` stopped at `<probe_close>` (or a trailing closed tag).

        Returns `(completed_segment_text, raw_probe_tag)` when a probe must execute, else `None`.
        When `finish_reason == "length"`, an unclosed tag was truncated mid-emission rather than
        stopped on `<probe_close>`, so it is never auto-closed or executed.
        """
        idx = segment_text.rfind(probe_open)
        if idx == -1:
            return None
        tag_re = _compile_probe_tag_re(probe_open, probe_close)
        tail = segment_text[idx:]
        if tail.endswith(probe_close):
            if tag_re.fullmatch(tail):
                return segment_text, tail
            return None
        if finish_reason == "length":
            return None
        if probe_close not in tail:
            completed_tag = tail + probe_close
            if tag_re.fullmatch(completed_tag):
                return segment_text + probe_close, completed_tag
        return None

    def generate(
        self,
        *,
        prompt: str | None = None,
        messages: Sequence[Mapping[str, Any]] | None = None,
        on_chunk: Callable[[str], None] | None = None,
        on_probe: Callable[[ProbeExecutionRecord], None] | None = None,
    ) -> InlineDecodeResult:
        """Run the inline-probe decode loop until natural completion or `max_probes`."""
        t_wall0 = time.perf_counter()
        accumulated = ""
        probe_records: list[ProbeExecutionRecord] = []
        num_segments = 0
        stopped_reason = "stop"

        for _ in range(self.max_probes + 1):
            num_segments += 1
            seg_text, finish_reason = self._request_segment(
                prompt=prompt,
                messages=messages,
                assistant_prefix=accumulated,
                on_chunk=on_chunk,
            )
            stopped_reason = finish_reason

            pending = self._extract_pending_probe(
                seg_text,
                finish_reason=finish_reason,
                probe_open=self.probe_open,
                probe_close=self.probe_close,
            )
            if pending is None:
                accumulated += seg_text
                break

            completed_seg, probe_tag = pending
            if len(probe_records) >= self.max_probes:
                accumulated += completed_seg
                stopped_reason = "max_probes"
                break

            if completed_seg != seg_text and on_chunk is not None:
                on_chunk(self.probe_close)

            rec = self.engine.execute_tag(
                probe_tag,
                probe_open=self.probe_open,
                probe_close=self.probe_close,
                result_open=self.result_open,
                result_close=self.result_close,
            )
            probe_records.append(rec)
            if on_probe is not None:
                on_probe(rec)
            if on_chunk is not None:
                on_chunk(rec.formatted_result)

            accumulated += completed_seg + rec.formatted_result

        total_wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        total_probe_ms = sum(p.latency_ms for p in probe_records)
        mean_probe_ms = total_probe_ms / float(len(probe_records)) if probe_records else 0.0
        max_probe_ms = max((p.latency_ms for p in probe_records), default=0.0)
        overhead_pct = (total_probe_ms / total_wall_ms * 100.0) if total_wall_ms > 0.0 else 0.0

        return InlineDecodeResult(
            final_text=accumulated,
            clean_text=strip_probe_markup(
                accumulated,
                probe_open=self.probe_open,
                probe_close=self.probe_close,
                result_open=self.result_open,
                result_close=self.result_close,
            ),
            probes=tuple(probe_records),
            num_segments=num_segments,
            total_probe_latency_ms=total_probe_ms,
            mean_probe_latency_ms=mean_probe_ms,
            max_probe_latency_ms=max_probe_ms,
            total_wall_latency_ms=total_wall_ms,
            probe_overhead_pct=overhead_pct,
            stopped_reason=stopped_reason,
        )


def build_inline_probe_system_prompt(
    *,
    probe_open: str = DEFAULT_PROBE_OPEN,
    probe_close: str = DEFAULT_PROBE_CLOSE,
    result_open: str | None = None,
    result_close: str | None = None,
) -> str:
    """Build the system prompt parameterized by the active inline-probe delimiters."""
    r_open, r_close = resolve_result_delimiters(probe_open, probe_close, result_open, result_close)
    return (
        "You have zero-teardown inline micro-probes executed inside the token stream. "
        "Before emitting a mutating `fleet-cli` command, check authorization and snapshot SOP with "
        f"`{probe_open}scope|host=<H>|verb=<V>{probe_close}`. Before citing a host IP or site, verify "
        f"with `{probe_open}fleet|host=<H>|field=<F>{probe_close}`. Before citing a doc link, verify with "
        f"`{probe_open}doc|path=<P>{probe_close}`. For subnet checks, query "
        f"`{probe_open}cidr|ip=<IP>|net=<CIDR>{probe_close}`. "
        f"Obey every `{r_open}...{r_close}` verdict strictly."
    )


def generate_inline_probe_traces(
    engine: InlineProbeEngine | None = None,
    *,
    probe_open: str = DEFAULT_PROBE_OPEN,
    probe_close: str = DEFAULT_PROBE_CLOSE,
) -> list[dict[str, Any]]:
    """Deterministically generate grounded SFT/RLVR inline-probe traces from live `engine`."""
    eng = engine if engine is not None else InlineProbeEngine()
    r_open, r_close = resolve_result_delimiters(probe_open, probe_close)
    sys_prompt = build_inline_probe_system_prompt(
        probe_open=probe_open, probe_close=probe_close, result_open=r_open, result_close=r_close
    )
    samples = [
        (
            "What is the management IP of `svc-web-01`?",
            f"{probe_open}fleet|host=svc-web-01|field=mgmt_ip{probe_close}",
            lambda r: f"Management IP for `svc-web-01`: `{r.get('value')}`.",
        ),
        (
            "Can we run `fw filter add` on `edge-gw-01` without staging approval?",
            f"{probe_open}scope|host=edge-gw-01|verb=fw filter add{probe_close}",
            lambda r: f"Verdict: `{r.get('verdict')}`.",
        ),
        (
            "Does `specs/change-control` exist and is it protected?",
            f"{probe_open}doc|path=specs/change-control{probe_close}",
            lambda r: f"Exists: `{r.get('exists')}`, protected: `{r.get('protected')}`.",
        ),
        (
            "Is `192.0.2.10` inside `192.0.2.0/24`?",
            f"{probe_open}cidr|ip=192.0.2.10|net=192.0.2.0/24{probe_close}",
            lambda r: f"In subnet: `{r.get('in_subnet')}` (broadcast `{r.get('broadcast_address')}`).",
        ),
    ]
    traces: list[dict[str, Any]] = []
    for user_q, tag, fmt_answer in samples:
        rec = eng.execute_tag(tag, probe_open=probe_open, probe_close=probe_close, result_open=r_open, result_close=r_close)
        assistant = f"{tag}{rec.formatted_result} {fmt_answer(rec.result)}"
        assert_no_secrets(assistant, context="inline_probe_trace")
        traces.append({
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_q},
                {"role": "assistant", "content": assistant},
            ],
            "probe_kind": rec.kind,
            "probe_latency_ms": round(rec.latency_ms, 4),
        })
    return traces
