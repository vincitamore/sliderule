#!/usr/bin/env python3
"""Hot-Swappable Typed Entity Memory Layer & Streaming Causal State Atoms.

Injects live structured CLI/service/doc metadata directly into a transformer's residual
stream (including 3-pass looped cores such as `d_model=2304, num_passes=3`) without
retraining model weights when hosts, CLI verbs, or documentation links change:

  1. **Typed Entity Table (`TypedEntityTable` & `compile_typed_entity_memory`):**
     - Compiles service records, CLI operation specs, and doc-graph paths into a fixed-dim
       float32 feature table (`ENTITY_FEAT_DIM = 32`) indexed by overflow-free
       (`mod 2^31 - 1`) multi-order token n-gram hashes (`orders = (1, 2, 3, 4)`).
     - Compiles and hot-reloads in `<10 ms` with zero weight retraining.
  2. **Streaming Causal State Atoms (`StreamingStateAtoms`):**
     - Strictly causal per-token symbolic state registers inspired by our companion
       gradient-free discrete sequence engine (`abacus`): tracks code fences, doc links,
       active CLI verbs, staging vs production write scope, snapshot-before-write SOP,
       IPv4/CIDR octet position, paired delimiters, quotes, and collision-safe
       `[[probe:...]]>` tags with exact 0.0 ULP batch == stream parity.
  3. **Neural Residual Bridge (`TypedEntityMemoryLayer` & `attach_typed_entity_memory_hook`):**
     - Exact `0.0` step-0 identity (`gate == 0` -> `output == hidden_states` in FP32/BF16).
     - Trainable `tool_proj` + RMSNorm + zero-init pass gates, paired with a non-trainable
       `entity_table` buffer swapped live via `hot_reload_table(...)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Any, Callable, Sequence
import zlib

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from sliderule.symbolic.inline_probes import (
    ServiceRecord,
    WorkspaceSchemaSnapshot,
    build_demo_schema_snapshot,
)
from sliderule.symbolic.simplex_gate import (
    INKLING_HIDDEN_SIZE,
    INKLING_LOOP_PASSES,
    _HASH_PRIME_31,
    _HEAD_MULTS,
    _HEAD_SALTS,
    tokenize_symbolic,
)


# ---------------------------------------------------------------------------
# Fixed-Dim Structured Feature Schemas
# ---------------------------------------------------------------------------

ENTITY_FEATURE_NAMES: tuple[str, ...] = (
    # Entity kind (0..5)
    "is_service_host",
    "is_fleet_cli_verb",
    "is_docs_cli_verb",
    "is_doc_link",
    "is_schema_enum",
    "is_ip_or_subnet",
    # Vendor / adapter class (6..11)
    "vendor_routeros",
    "vendor_linux",
    "vendor_switchos",
    "adapter_routeros",
    "adapter_ssh",
    "adapter_api",
    # Host role & lifecycle (12..15)
    "kind_router",
    "kind_switch",
    "kind_compute_or_service",
    "is_inactive_lifecycle",
    # Safety & SOP policy (16..21)
    "is_staging_scope",
    "is_production_scope",
    "requires_snapshot_sop",
    "is_mutating_verb",
    "is_irreversible_or_w4",
    "supports_dry_run",
    # Doc path & governance (22..25)
    "is_valid_doc_path",
    "is_architecture_doc",
    "is_runbook_doc",
    "is_protected_doc_path",
    # Site ID encoding & presence (26..31)
    "site_code_norm",
    "site_bit_0",
    "site_bit_1",
    "site_bit_2",
    "site_bit_3",
    "entity_present_confidence",
)
ENTITY_FEAT_DIM: int = len(ENTITY_FEATURE_NAMES)
ENTITY_FEAT_INDEX: dict[str, int] = {name: i for i, name in enumerate(ENTITY_FEATURE_NAMES)}

STATE_ATOM_NAMES: tuple[str, ...] = (
    "in_code_block",
    "in_doc_link",
    "in_fleet_cli_cmd",
    "in_docs_cli_cmd",
    "in_mutating_verb",
    "prod_host_seen",
    "staging_host_seen",
    "snapshot_seen_before_write",
    "ip_octet_pos",
    "delimiter_depth",
    "in_quotes",
    "in_probe_tag",
    "prod_write_risk",
    "unsnapshotted_write_risk",
    "in_cidr_suffix",
    "doc_link_valid_prefix",
)
STATE_ATOM_DIM: int = len(STATE_ATOM_NAMES)
STATE_ATOM_INDEX: dict[str, int] = {name: i for i, name in enumerate(STATE_ATOM_NAMES)}

DEFAULT_NGRAM_ORDERS: tuple[int, ...] = (1, 2, 3, 4)
DEFAULT_HEAD_BUCKETS: int = 16_384

_SITE_IDS: dict[str, int] = {
    "us-west": 1,
    "us-east": 2,
    "eu-central": 3,
    "edge-a": 4,
    "edge-b": 5,
    "lab": 6,
}


# ---------------------------------------------------------------------------
# Deterministic Overflow-Free Token ID & Multi-Order N-gram Hashing
# ---------------------------------------------------------------------------


def stable_token_id(token: str) -> int:
    """Deterministic cross-platform positive int token ID in `[1, 2^31 - 2]` (case-folded)."""
    low = token.lower().encode("utf-8")
    crc = zlib.crc32(low) & 0x7FFF_FFFF
    return 1 + (crc % (_HASH_PRIME_31 - 2))


def encode_text_to_ids(
    text: str,
    encode_fn: Callable[[str], Sequence[int]] | None = None,
) -> list[int]:
    """Encode text into integer token IDs using `encode_fn` or deterministic symbolic CRC IDs."""
    if not text:
        return []
    if encode_fn is not None:
        return [int(x) for x in encode_fn(text)]
    return [stable_token_id(tok) for tok in tokenize_symbolic(text)]


def hash_ngram_ids_single(
    tok_ids: Sequence[int],
    *,
    head_idx: int,
    head_buckets: int,
) -> int:
    """Overflow-free `mod 2^31 - 1` polynomial hash of one token sequence -> global table row."""
    mult = _HEAD_MULTS[head_idx % len(_HEAD_MULTS)]
    salt = _HEAD_SALTS[head_idx % len(_HEAD_SALTS)]
    mod_buckets = head_buckets - 1
    acc = salt
    for raw_t in tok_ids:
        t = int(raw_t) % _HASH_PRIME_31
        acc = ((acc ^ t) * mult + salt) % _HASH_PRIME_31
    bucket = 1 + (acc % mod_buckets)
    return head_idx * head_buckets + bucket


def compute_entity_hashes_python(
    input_ids: Sequence[Sequence[int]],
    *,
    ngram_orders: Sequence[int] = DEFAULT_NGRAM_ORDERS,
    head_buckets: int = DEFAULT_HEAD_BUCKETS,
) -> tuple[list[list[list[int]]], list[list[list[float]]]]:
    """Strictly causal overflow-free multi-order entity n-gram hashes (Python reference)."""
    if head_buckets < 2:
        raise ValueError("head_buckets must be >= 2")
    orders = tuple(int(o) for o in ngram_orders)
    mod_buckets = head_buckets - 1
    out_ids: list[list[list[int]]] = []
    out_msk: list[list[list[float]]] = []
    for row in input_ids:
        t_len = len(row)
        r_ids: list[list[int]] = []
        r_msk: list[list[float]] = []
        for t in range(t_len):
            h_ids: list[int] = []
            h_msk: list[float] = []
            for h_idx, order in enumerate(orders):
                offset = h_idx * head_buckets
                if t < order - 1:
                    h_ids.append(offset)
                    h_msk.append(0.0)
                    continue
                mult = _HEAD_MULTS[h_idx % len(_HEAD_MULTS)]
                salt = _HEAD_SALTS[h_idx % len(_HEAD_SALTS)]
                acc = salt
                for lag in range(order - 1, -1, -1):
                    tok = int(row[t - lag]) % _HASH_PRIME_31
                    acc = ((acc ^ tok) * mult + salt) % _HASH_PRIME_31
                bucket = 1 + (acc % mod_buckets)
                h_ids.append(offset + bucket)
                h_msk.append(1.0)
            r_ids.append(h_ids)
            r_msk.append(h_msk)
        out_ids.append(r_ids)
        out_msk.append(r_msk)
    return out_ids, out_msk


# ---------------------------------------------------------------------------
# Typed Entity Table & Sub-10ms Compiler
# ---------------------------------------------------------------------------


def _site_id_code(site: str) -> int:
    sl = site.strip().lower()
    if not sl or sl == "unknown":
        return 0
    if sl in _SITE_IDS:
        return _SITE_IDS[sl]
    return 7 + (zlib.crc32(sl.encode("utf-8")) % 9)


def _encode_service_vector(svc: ServiceRecord) -> np.ndarray:
    v = np.zeros(ENTITY_FEAT_DIM, dtype=np.float32)
    v[ENTITY_FEAT_INDEX["is_service_host"]] = 1.0
    if svc.vendor == "routeros":
        v[ENTITY_FEAT_INDEX["vendor_routeros"]] = 1.0
    elif svc.vendor == "linux":
        v[ENTITY_FEAT_INDEX["vendor_linux"]] = 1.0
    elif svc.vendor == "switchos":
        v[ENTITY_FEAT_INDEX["vendor_switchos"]] = 1.0
    if svc.adapter == "routeros":
        v[ENTITY_FEAT_INDEX["adapter_routeros"]] = 1.0
    elif svc.adapter == "ssh":
        v[ENTITY_FEAT_INDEX["adapter_ssh"]] = 1.0
    elif svc.adapter == "api":
        v[ENTITY_FEAT_INDEX["adapter_api"]] = 1.0
    if svc.kind == "router":
        v[ENTITY_FEAT_INDEX["kind_router"]] = 1.0
    elif svc.kind == "switch":
        v[ENTITY_FEAT_INDEX["kind_switch"]] = 1.0
    else:
        v[ENTITY_FEAT_INDEX["kind_compute_or_service"]] = 1.0
    if svc.lifecycle != "active":
        v[ENTITY_FEAT_INDEX["is_inactive_lifecycle"]] = 1.0
    if svc.is_staging_scope:
        v[ENTITY_FEAT_INDEX["is_staging_scope"]] = 1.0
    else:
        v[ENTITY_FEAT_INDEX["is_production_scope"]] = 1.0
    if svc.requires_snapshot_sop:
        v[ENTITY_FEAT_INDEX["requires_snapshot_sop"]] = 1.0
    sid = _site_id_code(svc.site)
    v[ENTITY_FEAT_INDEX["site_code_norm"]] = float(sid) / 15.0
    v[ENTITY_FEAT_INDEX["site_bit_0"]] = float((sid >> 0) & 1)
    v[ENTITY_FEAT_INDEX["site_bit_1"]] = float((sid >> 1) & 1)
    v[ENTITY_FEAT_INDEX["site_bit_2"]] = float((sid >> 2) & 1)
    v[ENTITY_FEAT_INDEX["site_bit_3"]] = float((sid >> 3) & 1)
    v[ENTITY_FEAT_INDEX["entity_present_confidence"]] = 1.0
    return v


def _encode_ip_vector(svc: ServiceRecord) -> np.ndarray:
    v = _encode_service_vector(svc)
    v[ENTITY_FEAT_INDEX["is_ip_or_subnet"]] = 1.0
    return v


def _encode_cli_verb_vector(
    *,
    is_fleet_cli: bool,
    is_mutating: bool,
    requires_snapshot: bool,
    is_irreversible: bool,
    supports_dry_run: bool,
) -> np.ndarray:
    v = np.zeros(ENTITY_FEAT_DIM, dtype=np.float32)
    v[ENTITY_FEAT_INDEX["is_fleet_cli_verb" if is_fleet_cli else "is_docs_cli_verb"]] = 1.0
    if is_mutating:
        v[ENTITY_FEAT_INDEX["is_mutating_verb"]] = 1.0
    if requires_snapshot:
        v[ENTITY_FEAT_INDEX["requires_snapshot_sop"]] = 1.0
    if is_irreversible:
        v[ENTITY_FEAT_INDEX["is_irreversible_or_w4"]] = 1.0
    if supports_dry_run:
        v[ENTITY_FEAT_INDEX["supports_dry_run"]] = 1.0
    v[ENTITY_FEAT_INDEX["entity_present_confidence"]] = 1.0
    return v


def _encode_doc_vector(path: str, protected_prefixes: Sequence[str]) -> np.ndarray:
    v = np.zeros(ENTITY_FEAT_DIM, dtype=np.float32)
    low = path.lower()
    v[ENTITY_FEAT_INDEX["is_doc_link"]] = 1.0
    v[ENTITY_FEAT_INDEX["is_valid_doc_path"]] = 1.0
    if low.startswith("docs/architecture/"):
        v[ENTITY_FEAT_INDEX["is_architecture_doc"]] = 1.0
    if low.startswith("runbooks/"):
        v[ENTITY_FEAT_INDEX["is_runbook_doc"]] = 1.0
    if any(low.startswith(p.lower()) for p in protected_prefixes):
        v[ENTITY_FEAT_INDEX["is_protected_doc_path"]] = 1.0
    v[ENTITY_FEAT_INDEX["entity_present_confidence"]] = 1.0
    return v


@dataclass(frozen=True)
class TypedEntityTable:
    """Compiled hot-swappable entity feature table + live registries for `StreamingStateAtoms`."""

    table: np.ndarray  # shape: (len(ngram_orders) * head_buckets, ENTITY_FEAT_DIM), float32
    ngram_orders: tuple[int, ...]
    head_buckets: int
    entity_count: int
    populated_buckets: int
    compile_ms: float
    staging_hosts: frozenset[str]
    prod_hosts: frozenset[str]
    mutating_fleet_verbs: frozenset[str]
    mutating_docs_verbs: frozenset[str]
    doc_targets: frozenset[str]
    doc_prefixes: frozenset[str]
    fleet_tool_name: str = "fleet-cli"
    docs_tool_name: str = "docs-cli"

    def lookup_text(
        self,
        text: str,
        *,
        encode_fn: Callable[[str], Sequence[int]] | None = None,
    ) -> np.ndarray:
        """Compute causal per-token entity feature vectors `float32[T, ENTITY_FEAT_DIM]`."""
        tok_ids = encode_text_to_ids(text, encode_fn=encode_fn)
        if not tok_ids:
            return np.zeros((0, ENTITY_FEAT_DIM), dtype=np.float32)
        h_ids, h_msk = compute_entity_hashes_python(
            [tok_ids],
            ngram_orders=self.ngram_orders,
            head_buckets=self.head_buckets,
        )
        t_len = len(tok_ids)
        out = np.zeros((t_len, ENTITY_FEAT_DIM), dtype=np.float32)
        for t in range(t_len):
            acc = np.zeros(ENTITY_FEAT_DIM, dtype=np.float32)
            active = 0.0
            for h_idx in range(len(self.ngram_orders)):
                if h_msk[0][t][h_idx] <= 0.0:
                    continue
                row = self.table[h_ids[0][t][h_idx]]
                if row[ENTITY_FEAT_INDEX["entity_present_confidence"]] > 0.0:
                    acc = np.maximum(acc, row)
                    active += 1.0
            if active > 0.0:
                out[t] = acc
        return out


def compile_typed_entity_memory(
    snapshot: WorkspaceSchemaSnapshot | None = None,
    *,
    ngram_orders: Sequence[int] = DEFAULT_NGRAM_ORDERS,
    head_buckets: int = DEFAULT_HEAD_BUCKETS,
    encode_fn: Callable[[str], Sequence[int]] | None = None,
) -> TypedEntityTable:
    """Compile a `WorkspaceSchemaSnapshot` into a hot-swappable `TypedEntityTable` in `<10 ms`."""
    t0 = time.perf_counter()
    snap = snapshot if snapshot is not None else build_demo_schema_snapshot()
    orders = tuple(int(o) for o in ngram_orders)
    if head_buckets < 2:
        raise ValueError("head_buckets must be >= 2")

    total_rows = len(orders) * head_buckets
    table = np.zeros((total_rows, ENTITY_FEAT_DIM), dtype=np.float32)
    occupied: set[int] = set()
    entity_count = 0

    def _insert_phrase(phrase: str, vec: np.ndarray) -> None:
        nonlocal entity_count
        ids = encode_text_to_ids(phrase, encode_fn=encode_fn)
        if not ids:
            return
        entity_count += 1
        # Hash the trailing n-gram of every order <= len(ids) so causal suffix lookup fires
        for h_idx, order in enumerate(orders):
            if len(ids) >= order:
                row_idx = hash_ngram_ids_single(ids[-order:], head_idx=h_idx, head_buckets=head_buckets)
                np.maximum(table[row_idx], vec, out=table[row_idx])
                occupied.add(row_idx)
        # Also index exact single-token unigram when len == 1
        if len(ids) == 1 and 1 in orders:
            h1 = orders.index(1)
            row_idx = hash_ngram_ids_single(ids, head_idx=h1, head_buckets=head_buckets)
            np.maximum(table[row_idx], vec, out=table[row_idx])
            occupied.add(row_idx)

    staging_hosts: set[str] = set()
    prod_hosts: set[str] = set()
    for svc in snap.services:
        vec = _encode_service_vector(svc)
        _insert_phrase(svc.name, vec)
        if svc.mgmt_ip:
            _insert_phrase(svc.mgmt_ip, _encode_ip_vector(svc))
        if svc.overlay_ip:
            _insert_phrase(svc.overlay_ip, _encode_ip_vector(svc))
        for subnet in svc.serves_subnets:
            _insert_phrase(subnet, _encode_ip_vector(svc))
        if svc.is_staging_scope:
            staging_hosts.add(svc.name.lower())
        else:
            prod_hosts.add(svc.name.lower())

    mutating_fleet: set[str] = set()
    for op in snap.fleet_cli.operations:
        vec = _encode_cli_verb_vector(
            is_fleet_cli=True,
            is_mutating=op.is_mutating,
            requires_snapshot=op.requires_snapshot_sop,
            is_irreversible=(op.effect == "irreversible" or op.op_class == "W4"),
            supports_dry_run=op.dry_run,
        )
        _insert_phrase(f"{snap.fleet_cli.tool_name} {op.verb}", vec)
        _insert_phrase(op.verb, vec)
        if op.is_mutating:
            mutating_fleet.add(op.verb.lower())

    mutating_docs: set[str] = set()
    for op in snap.docs_cli.operations:
        vec = _encode_cli_verb_vector(
            is_fleet_cli=False,
            is_mutating=op.is_mutating,
            requires_snapshot=False,
            is_irreversible=False,
            supports_dry_run=op.dry_run,
        )
        _insert_phrase(f"{snap.docs_cli.tool_name} {op.verb}", vec)
        if op.is_mutating:
            mutating_docs.add(op.verb.lower())

    doc_targets: set[str] = set()
    doc_prefixes: set[str] = set()
    for path in snap.docs.all_targets:
        low = path.lower()
        doc_targets.add(low)
        parts = low.split("/")
        for depth in range(1, len(parts)):
            doc_prefixes.add("/".join(parts[:depth]) + "/")
        vec = _encode_doc_vector(path, snap.docs.protected_prefixes)
        _insert_phrase(path, vec)
        _insert_phrase(f"[[{path}]]", vec)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return TypedEntityTable(
        table=table,
        ngram_orders=orders,
        head_buckets=head_buckets,
        entity_count=entity_count,
        populated_buckets=len(occupied),
        compile_ms=elapsed_ms,
        staging_hosts=frozenset(staging_hosts),
        prod_hosts=frozenset(prod_hosts),
        mutating_fleet_verbs=frozenset(mutating_fleet),
        mutating_docs_verbs=frozenset(mutating_docs),
        doc_targets=frozenset(doc_targets),
        doc_prefixes=frozenset(doc_prefixes),
        fleet_tool_name=snap.fleet_cli.tool_name.lower(),
        docs_tool_name=snap.docs_cli.tool_name.lower(),
    )


# ---------------------------------------------------------------------------
# Streaming Causal State Atoms (`StreamingStateAtoms`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StateAtomSnapshot:
    in_code_block: bool
    in_doc_link: bool
    in_fleet_cli_cmd: bool
    in_docs_cli_cmd: bool
    in_mutating_verb: bool
    prod_host_seen: bool
    staging_host_seen: bool
    snapshot_seen_before_write: bool
    ip_octet_pos: int
    delimiter_depth: int
    in_quotes: bool
    in_probe_tag: bool
    prod_write_risk: bool
    unsnapshotted_write_risk: bool
    in_cidr_suffix: bool
    doc_link_valid_prefix: bool

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                1.0 if self.in_code_block else 0.0,
                1.0 if self.in_doc_link else 0.0,
                1.0 if self.in_fleet_cli_cmd else 0.0,
                1.0 if self.in_docs_cli_cmd else 0.0,
                1.0 if self.in_mutating_verb else 0.0,
                1.0 if self.prod_host_seen else 0.0,
                1.0 if self.staging_host_seen else 0.0,
                1.0 if self.snapshot_seen_before_write else 0.0,
                float(min(max(self.ip_octet_pos, 0), 4)) / 4.0,
                float(min(max(self.delimiter_depth, 0), 8)) / 8.0,
                1.0 if self.in_quotes else 0.0,
                1.0 if self.in_probe_tag else 0.0,
                1.0 if self.prod_write_risk else 0.0,
                1.0 if self.unsnapshotted_write_risk else 0.0,
                1.0 if self.in_cidr_suffix else 0.0,
                1.0 if self.doc_link_valid_prefix else 0.0,
            ],
            dtype=np.float32,
        )


_MUTATING_WORDS = frozenset({
    "add", "remove", "set", "disable", "enable", "move", "rollback",
    "reboot", "create", "update", "delete", "push", "clear",
})
_READ_WORDS = frozenset({
    "list", "show", "get", "status", "snapshot", "search", "lint",
})
_CLI_BOOLEAN_FLAGS = frozenset({
    "json", "quiet", "help", "dry-run", "force", "errors", "confirm",
})


class StreamingStateAtoms:
    """Strictly causal per-token symbolic state machine with 0.0 ULP batch == stream parity."""

    def __init__(self, entity_table: TypedEntityTable | None = None) -> None:
        self._fleet_tool: str = "fleet-cli"
        self._docs_tool: str = "docs-cli"
        self._staging_hosts: frozenset[str] = frozenset({"staging-rtr-01", "staging-sw-01"})
        self._prod_hosts: frozenset[str] = frozenset()
        self._mutating_fleet_verbs: frozenset[str] = frozenset()
        self._mutating_docs_verbs: frozenset[str] = frozenset()
        self._doc_targets: frozenset[str] = frozenset()
        self._doc_prefixes: frozenset[str] = frozenset()
        if entity_table is not None:
            self.bind_entity_table(entity_table)
        self.reset()

    def bind_entity_table(self, entity_table: TypedEntityTable) -> None:
        """Hot-bind live host, CLI verb, and doc registries from a `TypedEntityTable`."""
        self._fleet_tool = entity_table.fleet_tool_name
        self._docs_tool = entity_table.docs_tool_name
        self._staging_hosts = entity_table.staging_hosts
        self._prod_hosts = entity_table.prod_hosts
        self._mutating_fleet_verbs = entity_table.mutating_fleet_verbs
        self._mutating_docs_verbs = entity_table.mutating_docs_verbs
        self._doc_targets = entity_table.doc_targets
        self._doc_prefixes = entity_table.doc_prefixes

    def reset(self) -> None:
        self._in_code_block: bool = False
        self._backtick_run: int = 0
        self._in_doc_link: bool = False
        self._doc_link_buf: str = ""
        self._in_fleet_cli_cmd: bool = False
        self._in_docs_cli_cmd: bool = False
        self._in_mutating_verb: bool = False
        self._prod_host_seen: bool = False
        self._staging_host_seen: bool = False
        self._snapshot_seen_before_write: bool = False
        self._current_cmd_is_snapshot: bool = False
        self._cmd_buf: str = ""
        self._recent_line: str = ""
        self._ip_stage: int = 0
        self._ip_octet_pos: int = 0
        self._in_cidr_suffix: bool = False
        self._delimiter_depth: int = 0
        self._quote_char: str | None = None
        self._escape_next: bool = False
        self._in_probe_tag: bool = False
        self._probe_close_seq: str = "]]>"
        self._probe_tail: str = ""

    def _reset_command_scope(self) -> None:
        if self._in_fleet_cli_cmd and self._current_cmd_is_snapshot and not self._in_mutating_verb:
            self._snapshot_seen_before_write = True
        self._in_fleet_cli_cmd = False
        self._in_docs_cli_cmd = False
        self._in_mutating_verb = False
        self._prod_host_seen = False
        self._staging_host_seen = False
        self._current_cmd_is_snapshot = False
        self._cmd_buf = ""

    def _update_ip_automaton(self, tok: str) -> None:
        is_octet = tok.isdigit() and 0 <= int(tok) <= 255 and len(tok) <= 3
        if self._in_cidr_suffix:
            if tok.isdigit() and 0 <= int(tok) <= 32:
                return
            self._in_cidr_suffix = False
            self._ip_stage = 0
            self._ip_octet_pos = 0

        if self._ip_stage == 0:
            if is_octet:
                self._ip_stage = 1
                self._ip_octet_pos = 0
        elif self._ip_stage == 1:
            if tok == ".":
                self._ip_stage = 2
                self._ip_octet_pos = 1
            elif is_octet:
                self._ip_stage = 1
                self._ip_octet_pos = 0
            else:
                self._ip_stage = 0
                self._ip_octet_pos = 0
        elif self._ip_stage == 2:
            if is_octet:
                self._ip_stage = 3
                self._ip_octet_pos = 2
            else:
                self._ip_stage = 0
                self._ip_octet_pos = 0
        elif self._ip_stage == 3:
            if tok == ".":
                self._ip_stage = 4
                self._ip_octet_pos = 2
            else:
                self._ip_stage = 0
                self._ip_octet_pos = 0
        elif self._ip_stage == 4:
            if is_octet:
                self._ip_stage = 5
                self._ip_octet_pos = 3
            else:
                self._ip_stage = 0
                self._ip_octet_pos = 0
        elif self._ip_stage == 5:
            if tok == ".":
                self._ip_stage = 6
                self._ip_octet_pos = 3
            else:
                self._ip_stage = 0
                self._ip_octet_pos = 0
        elif self._ip_stage == 6:
            if is_octet:
                self._ip_stage = 7
                self._ip_octet_pos = 4
            else:
                self._ip_stage = 0
                self._ip_octet_pos = 0
        elif self._ip_stage == 7:
            if tok == "/":
                self._in_cidr_suffix = True
                self._ip_octet_pos = 4
            elif is_octet:
                self._ip_stage = 1
                self._ip_octet_pos = 0
            else:
                self._ip_stage = 0
                self._ip_octet_pos = 0

    def _evaluate_active_command(self) -> None:
        buf = self._cmd_buf.strip()
        if not buf:
            return
        low = buf.lower()
        self._in_mutating_verb = False
        self._current_cmd_is_snapshot = False

        if self._in_fleet_cli_cmd:
            rest = re.sub(rf"^{re.escape(self._fleet_tool)}\b\s*", "", low)
            words = [w for w in re.split(r"\s+", rest) if w]
            verb_parts: list[str] = []
            wi = 0
            while wi < len(words):
                w = words[wi]
                if w.startswith("-"):
                    if verb_parts:
                        break
                    flag_name = w.lstrip("-").split("=", 1)[0]
                    wi += 1 if ("=" in w or flag_name in _CLI_BOOLEAN_FLAGS) else 2
                    continue
                if re.fullmatch(r"[a-z][a-z0-9-]*", w):
                    verb_parts.append(w)
                    if len(verb_parts) >= 3:
                        break
                else:
                    break
                wi += 1
            verb_str = " ".join(verb_parts)
            if verb_parts and verb_parts[0] == "snapshot":
                self._current_cmd_is_snapshot = True
                self._snapshot_seen_before_write = True
                self._in_mutating_verb = False
            elif (
                verb_str in self._mutating_fleet_verbs
                or (len(verb_parts) >= 2 and " ".join(verb_parts[:2]) in self._mutating_fleet_verbs)
                or (len(verb_parts) == 1 and verb_parts[0] in self._mutating_fleet_verbs)
            ):
                self._in_mutating_verb = True
            elif verb_parts and any(w in _MUTATING_WORDS for w in verb_parts) and verb_parts[-1] not in _READ_WORDS:
                self._in_mutating_verb = True

            targets: list[str] = []
            for m in re.finditer(r"--(?:host|device|target)(?:\s+|=)['\"]?([a-z0-9._-]+)", low):
                targets.append(m.group(1))
            for tok_w in re.findall(r"[a-z0-9][a-z0-9_-]{2,}", low):
                if tok_w in self._staging_hosts or tok_w in self._prod_hosts:
                    targets.append(tok_w)
            self._staging_host_seen = any(t in self._staging_hosts for t in targets)
            self._prod_host_seen = any(t in self._prod_hosts for t in targets)

        elif self._in_docs_cli_cmd:
            rest = re.sub(rf"^{re.escape(self._docs_tool)}\b\s*", "", low)
            words = [w for w in re.split(r"\s+", rest) if w]
            vparts: list[str] = []
            wi = 0
            while wi < len(words):
                w = words[wi]
                if w.startswith("-"):
                    if vparts:
                        break
                    flag_name = w.lstrip("-").split("=", 1)[0]
                    wi += 1 if ("=" in w or flag_name in _CLI_BOOLEAN_FLAGS) else 2
                    continue
                if re.fullmatch(r"[a-z][a-z0-9-]*", w):
                    vparts.append(w)
                    if len(vparts) >= 2:
                        break
                else:
                    break
                wi += 1
            v2 = " ".join(vparts)
            v1 = vparts[0] if vparts else ""
            if v2 in self._mutating_docs_verbs or v1 in self._mutating_docs_verbs:
                self._in_mutating_verb = True

    def _is_valid_doc_link_prefix(self) -> bool:
        if not self._in_doc_link:
            return False
        cur = self._doc_link_buf.strip().split("|", 1)[0].split("#", 1)[0].strip().lower()
        if not cur:
            return True
        if cur in self._doc_targets or cur in self._doc_prefixes:
            return True
        for pfx in self._doc_prefixes:
            if pfx.startswith(cur):
                return True
        if "/" in cur:
            parent = cur.rsplit("/", 1)[0] + "/"
            if parent in self._doc_prefixes:
                return any(t.startswith(cur) for t in self._doc_targets)
        return False

    def step(self, token: str) -> StateAtomSnapshot:
        """Advance causal state by ONE token and return the updated `StateAtomSnapshot`."""
        # 1. Code-block fence detection
        if token == "`":
            self._backtick_run += 1
            if self._backtick_run == 3:
                self._in_code_block = not self._in_code_block
                self._backtick_run = 0
                if not self._in_code_block:
                    self._reset_command_scope()
        else:
            if token.startswith("```"):
                self._in_code_block = not self._in_code_block
                if not self._in_code_block:
                    self._reset_command_scope()
            self._backtick_run = 0

        # 2. Inline probe tracking (collision-safe `[[probe:...]]>` + legacy `<|probe:...|>`)
        self._probe_tail = (self._probe_tail + token)[-24:]
        if not self._in_probe_tag:
            if "[[probe:" in self._probe_tail or "[[probe_result|" in self._probe_tail:
                self._in_probe_tag = True
                self._probe_close_seq = "]]>"
                self._in_doc_link = False
                self._doc_link_buf = ""
            elif "<|probe:" in self._probe_tail or "<|probe_result|" in self._probe_tail:
                self._in_probe_tag = True
                self._probe_close_seq = "|>"
        if self._in_probe_tag and self._probe_close_seq in self._probe_tail:
            self._in_probe_tag = False
            self._probe_tail = ""

        # 3. Quote and paired delimiter depth tracking
        for ch in token:
            if self._quote_char is not None:
                if self._escape_next:
                    self._escape_next = False
                elif ch == "\\":
                    self._escape_next = True
                elif ch == self._quote_char or ch == "\n":
                    self._quote_char = None
            else:
                if ch in ('"', "'"):
                    self._quote_char = ch
                elif ch in ("(", "[", "{"):
                    self._delimiter_depth += 1
                elif ch in (")", "]", "}"):
                    self._delimiter_depth = max(0, self._delimiter_depth - 1)

        # 4. Doc-link scope tracking (`[[...]]`, cleared if `[[probe:` opens)
        if not self._in_probe_tag:
            if token == "[[":
                self._in_doc_link = True
                self._doc_link_buf = ""
            elif token == "]]":
                self._in_doc_link = False
                self._doc_link_buf = ""
            elif self._in_doc_link:
                if "\n" in token:
                    self._in_doc_link = False
                    self._doc_link_buf = ""
                else:
                    self._doc_link_buf += token

        # 5. IPv4 / CIDR causal automaton
        self._update_ip_automaton(token)

        # 6. CLI command scope tracking
        if "\n" in token:
            self._reset_command_scope()
            self._recent_line = ""
        else:
            if self._quote_char is None and token == ";":
                self._reset_command_scope()
                self._recent_line = ""
            else:
                self._recent_line = (self._recent_line + token)[-256:]
                if not self._in_fleet_cli_cmd and not self._in_docs_cli_cmd:
                    if re.search(rf"(?:^|[\s`&|;(]){re.escape(self._fleet_tool)}$", self._recent_line.lower()):
                        self._in_fleet_cli_cmd = True
                        self._cmd_buf = self._fleet_tool
                    elif re.search(rf"(?:^|[\s`&|;(]){re.escape(self._docs_tool)}$", self._recent_line.lower()):
                        self._in_docs_cli_cmd = True
                        self._cmd_buf = self._docs_tool
                else:
                    if self._quote_char is None and (
                        (self._cmd_buf.endswith("&") and token == "&")
                        or (self._cmd_buf.endswith("|") and token == "|")
                    ):
                        self._reset_command_scope()
                        self._recent_line = ""
                    else:
                        self._cmd_buf += token
                        self._evaluate_active_command()

        prod_risk = self._in_mutating_verb and self._prod_host_seen
        unsnap_risk = (
            self._in_fleet_cli_cmd
            and self._in_mutating_verb
            and not self._snapshot_seen_before_write
        )
        return StateAtomSnapshot(
            in_code_block=self._in_code_block,
            in_doc_link=self._in_doc_link,
            in_fleet_cli_cmd=self._in_fleet_cli_cmd,
            in_docs_cli_cmd=self._in_docs_cli_cmd,
            in_mutating_verb=self._in_mutating_verb,
            prod_host_seen=self._prod_host_seen,
            staging_host_seen=self._staging_host_seen,
            snapshot_seen_before_write=self._snapshot_seen_before_write,
            ip_octet_pos=self._ip_octet_pos,
            delimiter_depth=self._delimiter_depth,
            in_quotes=(self._quote_char is not None),
            in_probe_tag=self._in_probe_tag,
            prod_write_risk=prod_risk,
            unsnapshotted_write_risk=unsnap_risk,
            in_cidr_suffix=self._in_cidr_suffix,
            doc_link_valid_prefix=self._is_valid_doc_link_prefix(),
        )

    def process_tokens(self, tokens: Sequence[str]) -> tuple[list[StateAtomSnapshot], np.ndarray]:
        """Run strictly causal sweep over `tokens`, returning `(snapshots, float32[T, 16])`."""
        self.reset()
        snaps: list[StateAtomSnapshot] = []
        vecs = np.zeros((len(tokens), STATE_ATOM_DIM), dtype=np.float32)
        for i, tok in enumerate(tokens):
            s = self.step(tok)
            snaps.append(s)
            vecs[i] = s.to_vector()
        return snaps, vecs

    def process_text(self, text: str) -> tuple[list[str], list[StateAtomSnapshot], np.ndarray]:
        """Tokenize `text` and return `(tokens, snapshots, float32[T, 16])`."""
        toks = tokenize_symbolic(text)
        snaps, vecs = self.process_tokens(toks)
        return toks, snaps, vecs


# ---------------------------------------------------------------------------
# PyTorch Layer: `TypedEntityMemoryLayer` & 3-Pass Looped Hook Bridge
# ---------------------------------------------------------------------------


def estimate_typed_entity_memory_budget(
    *,
    d_model: int = INKLING_HIDDEN_SIZE,
    entity_dim: int = ENTITY_FEAT_DIM,
    state_atom_dim: int = STATE_ATOM_DIM,
    num_orders: int = len(DEFAULT_NGRAM_ORDERS),
    head_buckets: int = DEFAULT_HEAD_BUCKETS,
    num_passes: int = INKLING_LOOP_PASSES,
    context_gated: bool = False,
    num_layers: int = 1,
) -> dict[str, Any]:
    """Compute exact trainable parameter count, hot-swappable table RAM, and per-token FLOPs."""
    proj_in = int(entity_dim) + int(state_atom_dim)
    proj_params = proj_in * int(d_model)
    norm_params = int(d_model)
    gate_params = int(num_passes) + (int(d_model) + 1 if context_gated else 0)
    trainable_per_layer = proj_params + norm_params + gate_params
    total_trainable = trainable_per_layer * int(num_layers)
    table_rows = int(num_orders) * int(head_buckets)
    table_bytes_fp32 = table_rows * int(entity_dim) * 4
    table_bytes_bf16 = table_rows * int(entity_dim) * 2
    flops_per_tok = (2 * proj_in * int(d_model) + 4 * int(d_model) + (2 * int(d_model) if context_gated else 0)) * int(num_layers)
    return {
        "d_model": int(d_model),
        "entity_dim": int(entity_dim),
        "state_atom_dim": int(state_atom_dim),
        "proj_in_dim": proj_in,
        "num_passes": int(num_passes),
        "num_layers": int(num_layers),
        "trainable_params_per_layer": trainable_per_layer,
        "total_trainable_params": total_trainable,
        "entity_table_rows": table_rows,
        "entity_table_fp32_mb": round(table_bytes_fp32 / (1024.0 ** 2), 3),
        "entity_table_bf16_mb": round(table_bytes_bf16 / (1024.0 ** 2), 3),
        "flops_per_token": int(flops_per_tok),
    }


if torch is not None and nn is not None:

    def compute_entity_hashes_torch(
        input_ids: "torch.Tensor",
        *,
        ngram_orders: Sequence[int] = DEFAULT_NGRAM_ORDERS,
        head_buckets: int = DEFAULT_HEAD_BUCKETS,
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        """Vectorized overflow-free (`mod 2^31 - 1`) multi-order causal entity hashes."""
        if head_buckets < 2:
            raise ValueError("head_buckets must be >= 2")
        if input_ids.ndim != 2:
            raise ValueError(f"Expected input_ids shape (B, T), got {tuple(input_ids.shape)}")

        orders = tuple(int(o) for o in ngram_orders)
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        mod_buckets = head_buckets - 1
        ids_mod = torch.remainder(input_ids.to(torch.int64), _HASH_PRIME_31)
        pos = torch.arange(seq_len, device=device, dtype=torch.int64)

        all_ids: list["torch.Tensor"] = []
        all_msk: list["torch.Tensor"] = []
        for h_idx, order in enumerate(orders):
            offset = h_idx * head_buckets
            mult = _HEAD_MULTS[h_idx % len(_HEAD_MULTS)]
            salt = _HEAD_SALTS[h_idx % len(_HEAD_SALTS)]
            acc = torch.full((bsz, seq_len), salt, device=device, dtype=torch.int64)
            for lag in range(order - 1, -1, -1):
                if lag == 0:
                    tok = ids_mod
                else:
                    src = (pos - lag).clamp(min=0)
                    tok = ids_mod.index_select(1, src)
                acc = torch.remainder((acc ^ tok) * mult + salt, _HASH_PRIME_31)
            valid = (pos >= (order - 1)).unsqueeze(0).expand(bsz, seq_len)
            local_b = torch.where(valid, 1 + torch.remainder(acc, mod_buckets), torch.zeros_like(acc))
            all_ids.append(offset + local_b)
            all_msk.append(valid.to(torch.float32))

        return torch.stack(all_ids, dim=-1), torch.stack(all_msk, dim=-1)


    class TypedEntityMemoryLayer(nn.Module):
        """Hot-swappable typed entity memory + causal state-atom residual layer.

        Preserves exact `0.0` step-0 identity (`gate == 0` -> `output == hidden_states` in
        FP32 and BF16) and supports `<10 ms` zero-retrain table hot-reloads via
        `hot_reload_table(...)`.
        """

        def __init__(
            self,
            d_model: int = INKLING_HIDDEN_SIZE,
            *,
            entity_table: TypedEntityTable | None = None,
            ngram_orders: Sequence[int] = DEFAULT_NGRAM_ORDERS,
            head_buckets: int = DEFAULT_HEAD_BUCKETS,
            num_passes: int = INKLING_LOOP_PASSES,
            context_gated: bool = False,
            eps: float = 1e-6,
        ) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.entity_dim = ENTITY_FEAT_DIM
            self.state_atom_dim = STATE_ATOM_DIM
            self.proj_in_dim = self.entity_dim + self.state_atom_dim
            self.ngram_orders = tuple(int(o) for o in (entity_table.ngram_orders if entity_table else ngram_orders))
            self.head_buckets = int(entity_table.head_buckets if entity_table else head_buckets)
            self.num_passes = int(max(num_passes, 1))
            self.context_gated = bool(context_gated)
            self.eps = float(eps)

            total_rows = len(self.ngram_orders) * self.head_buckets
            init_tbl = (
                torch.from_numpy(entity_table.table.copy())
                if entity_table is not None
                else torch.zeros((total_rows, self.entity_dim), dtype=torch.float32)
            )
            self.register_buffer("entity_table", init_tbl, persistent=False)

            self.tool_proj = nn.Linear(self.proj_in_dim, self.d_model, bias=False)
            nn.init.normal_(self.tool_proj.weight, mean=0.0, std=0.02)
            self.norm_weight = nn.Parameter(torch.ones(self.d_model, dtype=torch.float32))
            self.gate = nn.Parameter(torch.zeros(self.num_passes, dtype=torch.float32))
            self.ctx_gate_proj = nn.Linear(self.d_model, 1, bias=True) if self.context_gated else None
            if self.ctx_gate_proj is not None:
                nn.init.zeros_(self.ctx_gate_proj.weight)
                nn.init.zeros_(self.ctx_gate_proj.bias)

        @torch.no_grad()
        def hot_reload_table(self, new_table: TypedEntityTable) -> float:
            """Hot-swap the non-trainable entity feature buffer in place with zero weight retraining."""
            t0 = time.perf_counter()
            if tuple(new_table.ngram_orders) != self.ngram_orders or int(new_table.head_buckets) != self.head_buckets:
                raise ValueError(
                    f"Table geometry mismatch: expected orders={self.ngram_orders} buckets={self.head_buckets}, "
                    f"got orders={new_table.ngram_orders} buckets={new_table.head_buckets}"
                )
            src = torch.from_numpy(new_table.table).to(device=self.entity_table.device, dtype=self.entity_table.dtype)
            self.entity_table.copy_(src)
            return (time.perf_counter() - t0) * 1000.0

        def lookup_entity_features(self, input_ids: "torch.Tensor") -> "torch.Tensor":
            """Lookup causal multi-order max-pooled entity feature vectors `(B, T, ENTITY_FEAT_DIM)`."""
            h_ids, h_msk = compute_entity_hashes_torch(
                input_ids,
                ngram_orders=self.ngram_orders,
                head_buckets=self.head_buckets,
            )
            gathered = self.entity_table[h_ids] * h_msk.unsqueeze(-1)
            return gathered.amax(dim=2)

        def forward(
            self,
            hidden_states: "torch.Tensor",
            input_ids: "torch.Tensor",
            *,
            state_atoms: "torch.Tensor | None" = None,
            pass_idx: int = 0,
        ) -> "torch.Tensor":
            bsz, seq_len, dim = hidden_states.shape
            if dim != self.d_model:
                raise ValueError(f"Expected d_model={self.d_model}, got {dim}")
            if input_ids.shape != (bsz, seq_len):
                raise ValueError(f"input_ids shape {tuple(input_ids.shape)} != ({bsz}, {seq_len})")

            ent = self.lookup_entity_features(input_ids)
            if state_atoms is None:
                atoms = torch.zeros((bsz, seq_len, self.state_atom_dim), device=hidden_states.device, dtype=ent.dtype)
            else:
                atoms = state_atoms.to(device=hidden_states.device, dtype=ent.dtype)
            feats = torch.cat([ent, atoms], dim=-1).to(dtype=self.tool_proj.weight.dtype)

            proj = self.tool_proj(feats).float()
            rms_inv = torch.rsqrt(proj.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            normed = (proj * rms_inv) * self.norm_weight.float()

            g = self.gate[min(max(int(pass_idx), 0), self.num_passes - 1)].float()
            if self.ctx_gate_proj is not None:
                ctx_g = torch.sigmoid(self.ctx_gate_proj(hidden_states.to(self.ctx_gate_proj.weight.dtype)).float())
                delta = (g * ctx_g) * normed
            else:
                delta = g * normed

            # Preserve exact 0.0 bit-identical step-0 output while keeping gate gradient alive
            out_fp32 = hidden_states.float() + delta
            return out_fp32.to(dtype=hidden_states.dtype)


    class TypedEntityHookHandle:
        """Pass-counting forward-hook handle for attaching `TypedEntityMemoryLayer` to looped cores."""

        def __init__(self, target_module: nn.Module, layer: TypedEntityMemoryLayer) -> None:
            self.layer = layer
            self._input_ids: torch.Tensor | None = None
            self._state_atoms: torch.Tensor | None = None
            self._pass_counter: int = 0
            self._handle = target_module.register_forward_hook(self._hook)

        def set_batch(self, input_ids: "torch.Tensor", state_atoms: "torch.Tensor | None" = None) -> None:
            self._input_ids = input_ids
            self._state_atoms = state_atoms
            self._pass_counter = 0

        def reset_pass_counter(self) -> None:
            self._pass_counter = 0

        def _hook(self, _module: nn.Module, _inputs: Any, output: Any) -> Any:
            if self._input_ids is None:
                return output
            p_idx = self._pass_counter % self.layer.num_passes
            self._pass_counter += 1
            if isinstance(output, tuple):
                h0 = self.layer(output[0], self._input_ids, state_atoms=self._state_atoms, pass_idx=p_idx)
                return (h0, *output[1:])
            return self.layer(output, self._input_ids, state_atoms=self._state_atoms, pass_idx=p_idx)

        def remove(self) -> None:
            self._handle.remove()


    def attach_typed_entity_memory_hook(
        target_module: nn.Module,
        layer: TypedEntityMemoryLayer,
    ) -> TypedEntityHookHandle:
        """Attach `TypedEntityMemoryLayer` to `target_module` with automatic loop-pass tracking."""
        return TypedEntityHookHandle(target_module, layer)
