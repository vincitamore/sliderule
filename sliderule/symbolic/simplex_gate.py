#!/usr/bin/env python3
"""Inference-Time Convex Simplex Mixing & Symbolic Residual Memory.

Bridges discrete counting / suffix-copy / convex simplex primitives from our companion gradient-free discrete sequence engine (`abacus`)
(Rust v1 atoms/tables + v2 `InDocSuffixCopyExpert`, `ReversedSuffixArrayIndex`, and
`JointSimplexMixerSpec`) with neural language models (Inkling-2-Mini 24-layer 3-pass looped MoE
and single-GPU local specialists).

Two decoupled, falsifiable integration layers live here:
  1. **Inference-Time Simplex Mixing (`SymbolicSuffixIndex` + `InDocSuffixCopier` + `SimplexLogitMixer`)**:
     - Zero external dependencies (pure Python stdlib core; optional NumPy fast-paths).
     - Incremental O(|doc|) multi-order variable-length (`L = 1..32`) corpus suffix index
       PLUS strictly causal in-document suffix/LCP copier mirroring Abacus v2's
       `InDocSuffixCopyExpert` (`bi_head` + `head[prev1]`, geometric length scaling,
       logarithmic lag decay, `smooth_k`, `feat_match_len` in `0..4`, exact batch == stream).
     - OpenAI `logprobs`-compatible convex simplex logit mixing
       `p_mix = (1 - sum_k lam_k) p_neural + sum_k lam_k p_sym_k` with explicit top-K
       tail-mass conservation, both zero-calibration analytic entropy/match-length gating
       AND learned binned strictly convex active-set Newton simplex fitting (exact `lam = 0`
       no-harm guard), plus zero-VRAM CPU lookup speculative drafting and paired bpt/NLL eval.
  2. **Symbolic Residual Memory (`SymbolicResidualLayer` PyTorch module + `SymbolicResidualLayerNumpy`)**:
     - Deterministic, overflow-free (`mod 2^31 - 1`) strictly causal multi-head N-gram
       hashing -> compact embedding table -> projection -> RMSNorm -> zero-initialized
       pass-aware gate (`h <- h + tanh(g_p) * RMSNorm(W_out * E_sym[hash(suffix)])`).
     - Preserves exact identity (`output == input` to 0.0 machine precision) at step 0,
       supports Inkling's 3-pass looped core (`num_passes=3`), optional context gating,
       forward-hook attachment (`attach_symbolic_residual_hook`), and exact VRAM/FLOP
       budget estimation (`estimate_symbolic_residual_budget`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import re
from typing import Any, Mapping, Sequence

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import torch  # type: ignore[import-not-found]
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Constants & Reversible Domain Tokenizer
# ---------------------------------------------------------------------------

INKLING_HF_VOCAB_SIZE: int = 200_058
INKLING_GGUF_VOCAB_SIZE: int = 201_024
INKLING_HIDDEN_SIZE: int = 2_304
INKLING_LOOP_PASSES: int = 3

# 31-bit Mersenne prime: (P - 1)^2 < 2^62 < 2^63 - 1 -> exact zero-overflow int64 across
# Python, NumPy, and PyTorch (CPU / CUDA / ROCm).
_HASH_PRIME_31: int = 2_147_483_647
_HEAD_MULTS: tuple[int, ...] = (
    1_103_515_245,
    1_664_525_131,
    1_347_758_131,
    1_597_334_677,
    1_013_904_223,
    1_812_433_253,
    1_406_714_851,
    1_282_016_301,
)
_HEAD_SALTS: tuple[int, ...] = (
    12_345_679,
    98_765_431,
    31_415_927,
    27_182_819,
    16_180_339,
    42_424_243,
    73_317_331,
    55_109_227,
)
_DOC_SEP_TOKEN: str = "\x00<DOC_SEP>\x00"
_TOKEN_RE = re.compile(r"\[\[|\]\]|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]|\s+")


def tokenize_symbolic(text: str) -> list[str]:
    """Reversible domain tokenizer preserving IPs, CIDRs, ports, hostnames, and wikilinks.

    Invariant: ``"".join(tokenize_symbolic(text)) == text`` for every string.
    """
    if not text:
        return []
    return _TOKEN_RE.findall(text)


# ---------------------------------------------------------------------------
# Inference-Time Simplex Mixing: Symbolic Prediction Contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SymbolicPrediction:
    """Strictly causal sparse probability prediction over vocabulary `V`.

    Dense probability semantics (sparse-plus-uniform floor):
        p_sym(tok) = (1.0 - mass) * bg_prob(tok) + probs.get(tok, 0.0)
    where `probs` holds up to `k_max` positive entries with `sum(probs.values()) == mass <= 1.0`.
    """

    probs: dict[str, float]
    mass: float
    feat_max_p: float
    feat_active: int
    feat_match_len: int = 0       # causal min(max_match_len, 4) in 0..4
    raw_max_match_len: int = 0    # unclipped longest matched suffix length
    source: str = "symbolic"

    def prob_of(self, token: str, vocab_size: int = INKLING_HF_VOCAB_SIZE) -> float:
        """Exact dense probability of `token` under uniform background fallback."""
        bg = 1.0 / float(max(int(vocab_size), 1))
        return (1.0 - self.mass) * bg + self.probs.get(token, 0.0)

    def top_token(self) -> tuple[str | None, float]:
        """Deterministic argmax by (prob desc, token asc)."""
        if not self.probs:
            return None, 0.0
        best_tok = min(self.probs.items(), key=lambda kv: (-kv[1], kv[0]))
        return best_tok[0], best_tok[1]


@dataclass(frozen=True)
class DraftToken:
    """Single CPU-drafted speculative continuation token from the symbolic suffix index."""

    token: str
    sym_prob: float
    match_len: int
    source: str


def _finalize_sparse_dict(
    cand_scores: dict[str, float],
    cand_maxl: dict[str, int],
    *,
    max_l: int,
    top_len_bonus: float,
    smooth_k: float,
    alpha_mass: float,
    k_max: int,
    source: str,
) -> SymbolicPrediction:
    """Deterministically normalize sparse candidate scores into a `SymbolicPrediction`."""
    if not cand_scores:
        return SymbolicPrediction({}, 0.0, 0.0, 0, 0, 0, source)

    adjusted: dict[str, float] = {}
    tot_raw = 0.0
    for tok, sc in cand_scores.items():
        if sc <= 0.0:
            continue
        if top_len_bonus > 1.0 and max_l >= 2 and cand_maxl.get(tok, 0) == max_l:
            sc *= top_len_bonus
        adjusted[tok] = sc
        tot_raw += sc

    if tot_raw <= 1e-30:
        return SymbolicPrediction({}, 0.0, 0.0, 0, 0, 0, source)

    cap_a = min(max(float(alpha_mass), 0.0), 1.0)
    eff_alpha = cap_a * (tot_raw / (tot_raw + smooth_k)) if smooth_k > 0.0 else cap_a
    if eff_alpha <= 0.0:
        return SymbolicPrediction({}, 0.0, 0.0, 0, 0, 0, source)

    # Deterministic total order: (score desc, token asc) matching Abacus v2 lexsort order.
    ranked = sorted(adjusted.items(), key=lambda kv: (-kv[1], kv[0]))[: max(int(k_max), 1)]
    inv_tot = eff_alpha / tot_raw
    probs: dict[str, float] = {}
    mass = 0.0
    max_p = 0.0
    for tok, sc in ranked:
        pr = sc * inv_tot
        if pr > 0.0:
            probs[tok] = pr
            mass += pr
            if pr > max_p:
                max_p = pr

    if mass > 1.0:
        scale = (1.0 - 1e-13) / mass
        probs = {t: p * scale for t, p in probs.items()}
        mass = sum(probs.values())
        max_p = max(probs.values()) if probs else 0.0

    feat_ml = min(max_l, 4) if max_l > 0 else 0
    return SymbolicPrediction(
        probs=probs,
        mass=float(mass),
        feat_max_p=float(max_p),
        feat_active=1 if probs else 0,
        feat_match_len=int(feat_ml),
        raw_max_match_len=int(max_l),
        source=source,
    )


# ---------------------------------------------------------------------------
# Inference-Time Simplex Mixing: In-Document Causal Suffix/LCP Copier
# ---------------------------------------------------------------------------


@dataclass
class InDocSuffixState:
    """Strictly causal streaming state for `InDocSuffixCopier`."""

    hist: list[str] = field(default_factory=list)
    uni_head: dict[str, int] = field(default_factory=dict)
    prev_uni: list[int] = field(default_factory=list)
    bi_head: dict[tuple[str, str], int] = field(default_factory=dict)
    prev_bi: list[int] = field(default_factory=list)


class InDocSuffixCopier:
    """Strictly causal `W = inf` variable-length (`L = 1..32`) in-document suffix/LCP copier.

    In-document suffix copy expert:
    - Disjoint bigram chain (`bi_head[(prev2, prev1)]`, reaching past stopwords) + unigram chain
      (`uni_head[prev1]`), linking position `p_ins = pos - 1` ONLY after `hist[pos]` is observed.
    - Geometric match-length scaling (`len_base ** min(L - 1, 16)`), logarithmic lag decay,
      `long_lag_boost` beyond 512 tokens, `top_len_bonus`, and `smooth_k` shrinkage.
    - Batch (`predict_doc`) and streaming (`step_predict` / `step_observe`) execute the exact
      same step function -> 0.0 ULP batch == stream parity by construction.
    """

    def __init__(
        self,
        *,
        max_ctx_len: int = 24,
        max_chain: int = 256,
        len_base: float = 6.0,
        lag_decay: float = 0.08,
        long_lag_boost: float = 1.5,
        top_len_bonus: float = 1.5,
        smooth_k: float = 0.5,
        alpha_mass: float = 0.985,
        k_max: int = 64,
        name: str = "indoc_suffix_copy",
    ) -> None:
        self.name = str(name)
        self.max_ctx_len = int(min(max(max_ctx_len, 2), 32))
        self.max_chain = int(min(max(max_chain, 16), 1024))
        self.len_base = float(min(max(len_base, 1.5), 24.0))
        self.lag_decay = float(min(max(lag_decay, 0.0), 0.5))
        self.long_lag_boost = float(min(max(long_lag_boost, 0.5), 6.0))
        self.top_len_bonus = float(min(max(top_len_bonus, 1.0), 6.0))
        self.smooth_k = float(min(max(smooth_k, 0.0), 8.0))
        self.alpha_mass = float(min(max(alpha_mass, 0.05), 0.9995))
        self.k_max = int(min(max(k_max, 4), 128))
        self._len_pow: list[float] = [1.0] + [
            self.len_base ** float(min(ml - 1, 16)) for ml in range(1, self.max_ctx_len + 1)
        ]

    def new_state(self) -> InDocSuffixState:
        return InDocSuffixState()

    def step_observe(self, state: InDocSuffixState, token: str) -> None:
        """Strictly causal observe: links `pos - 1` ONLY once its continuation `hist[pos]` arrives."""
        pos = len(state.hist)
        state.hist.append(token)
        state.prev_uni.append(-1)
        state.prev_bi.append(-1)
        if pos >= 1:
            p_ins = pos - 1
            t_prev = state.hist[p_ins]
            state.prev_uni[p_ins] = state.uni_head.get(t_prev, -1)
            state.uni_head[t_prev] = p_ins
            if p_ins >= 1:
                bi_key = (state.hist[p_ins - 1], t_prev)
                state.prev_bi[p_ins] = state.bi_head.get(bi_key, -1)
                state.bi_head[bi_key] = p_ins

    def step_predict(self, state: InDocSuffixState) -> SymbolicPrediction:
        """Predict next token strictly from `state.hist[0..t-1]`."""
        step_t = len(state.hist)
        if step_t < 2:
            return SymbolicPrediction({}, 0.0, 0.0, 0, 0, 0, self.name)

        hist = state.hist
        t_m1 = step_t - 1
        prev1 = hist[t_m1]
        prev2 = hist[step_t - 2]

        cand_scores: dict[str, float] = {}
        cand_maxl: dict[str, int] = {}
        max_l = 0
        seen_pos: set[int] = set()

        # Pass 1: exact L >= 2 matches via bigram chain
        p = state.bi_head.get((prev2, prev1), -1)
        hits = 0
        while p >= 0 and hits < self.max_chain:
            if p > 0 and p + 1 < step_t and hist[p] == prev1 and hist[p - 1] == prev2:
                hits += 1
                seen_pos.add(p)
                ml = 2
                while (
                    ml < self.max_ctx_len
                    and p - ml >= 0
                    and t_m1 - ml >= 0
                    and hist[p - ml] == hist[t_m1 - ml]
                ):
                    ml += 1
                if ml > max_l:
                    max_l = ml
                lag = t_m1 - p
                wt = self._len_pow[ml]
                if self.lag_decay > 0.0:
                    wt *= math.exp(-self.lag_decay * math.log(1.0 + float(lag)))
                if lag > 512 and self.long_lag_boost != 1.0:
                    wt *= self.long_lag_boost
                nxt = hist[p + 1]
                cand_scores[nxt] = cand_scores.get(nxt, 0.0) + wt
                if ml > cand_maxl.get(nxt, 0):
                    cand_maxl[nxt] = ml
            p = state.prev_bi[p]

        # Pass 2: disjoint L == 1 (and any ultra-old L >= 2 past max_chain) via unigram chain
        p = state.uni_head.get(prev1, -1)
        hops_u = 0
        while p >= 0 and hops_u < self.max_chain:
            hops_u += 1
            if p not in seen_pos and p + 1 < step_t:
                ml = 1
                if p > 0 and hist[p - 1] == prev2:
                    ml = 2
                    while (
                        ml < self.max_ctx_len
                        and p - ml >= 0
                        and t_m1 - ml >= 0
                        and hist[p - ml] == hist[t_m1 - ml]
                    ):
                        ml += 1
                if ml > max_l:
                    max_l = ml
                lag = t_m1 - p
                wt = self._len_pow[ml]
                if self.lag_decay > 0.0:
                    wt *= math.exp(-self.lag_decay * math.log(1.0 + float(lag)))
                if lag > 512 and self.long_lag_boost != 1.0:
                    wt *= self.long_lag_boost
                nxt = hist[p + 1]
                cand_scores[nxt] = cand_scores.get(nxt, 0.0) + wt
                if ml > cand_maxl.get(nxt, 0):
                    cand_maxl[nxt] = ml
            p = state.prev_uni[p]

        return _finalize_sparse_dict(
            cand_scores,
            cand_maxl,
            max_l=max_l,
            top_len_bonus=self.top_len_bonus,
            smooth_k=self.smooth_k,
            alpha_mass=self.alpha_mass,
            k_max=self.k_max,
            source=self.name,
        )

    def predict_doc(self, tokens: Sequence[str]) -> list[SymbolicPrediction]:
        """Run strictly causal document sweep with exact 0.0 ULP batch == stream parity."""
        st = self.new_state()
        out: list[SymbolicPrediction] = []
        for tok in tokens:
            out.append(self.step_predict(st))
            self.step_observe(st, tok)
        return out


# ---------------------------------------------------------------------------
# Inference-Time Simplex Mixing: Incremental Corpus Suffix + Multi-Order Index
# ---------------------------------------------------------------------------


class SymbolicSuffixIndex:
    """Fast, incrementally updatable multi-order suffix index + in-doc copy engine.

    Designed for zero-retrain domain adaptation on structured doc paths,
    service hostnames/IPs/ports, and verbatim log lines:
      - `add_document()` appends a new device profile or KB article in O(|doc|) with
        zero retraining and makes its continuations queryable immediately.
      - Three-tier exact suffix lookup (Pass 0 trigram hash chain `L >= 3`, Pass 1 bigram
        chain `L == 2`, Pass 2 unigram chain `L == 1`) with variable-length LCP extension
        up to `max_ctx_len` (default 24, max 32) and strict doc-boundary isolation.
      - Optional joint combination with an `InDocSuffixState` for simultaneous corpus memory
        and live in-prompt copy, plus CPU speculative drafting (`draft_continuation`).
    """

    def __init__(
        self,
        *,
        max_ctx_len: int = 24,
        max_chain: int = 256,
        len_base: float = 7.0,
        top_len_bonus: float = 2.0,
        smooth_k: float = 0.25,
        alpha_mass: float = 0.99,
        k_max: int = 64,
        min_corpus_match_len: int = 2,
        vocab_size: int = INKLING_HF_VOCAB_SIZE,
        name: str = "abacus_corpus_index",
    ) -> None:
        self.name = str(name)
        self.max_ctx_len = int(min(max(max_ctx_len, 2), 32))
        self.max_chain = int(min(max(max_chain, 16), 2048))
        self.len_base = float(min(max(len_base, 1.5), 32.0))
        self.top_len_bonus = float(min(max(top_len_bonus, 1.0), 8.0))
        self.smooth_k = float(min(max(smooth_k, 0.0), 8.0))
        self.alpha_mass = float(min(max(alpha_mass, 0.05), 0.9995))
        self.k_max = int(min(max(k_max, 4), 128))
        self.min_corpus_match_len = int(max(min_corpus_match_len, 1))
        self.vocab_size = int(max(vocab_size, 2))

        self._len_pow: list[float] = [1.0] + [
            self.len_base ** float(min(ml - 1, 16)) for ml in range(1, self.max_ctx_len + 1)
        ]

        # Flat corpus buffer with sentinel separation between documents
        self._tokens: list[str] = []
        self._uni_head: dict[str, int] = {}
        self._prev_uni: list[int] = []
        self._bi_head: dict[tuple[str, str], int] = {}
        self._prev_bi: list[int] = []
        self._tri_head: dict[tuple[str, str, str], int] = {}
        self._prev_tri: list[int] = []
        self._n_docs: int = 0
        self._n_indexed_tokens: int = 0
        self.indoc_copier = InDocSuffixCopier(max_ctx_len=self.max_ctx_len, k_max=self.k_max)

    @property
    def num_docs(self) -> int:
        return self._n_docs

    @property
    def num_tokens(self) -> int:
        return self._n_indexed_tokens

    def add_document(self, text_or_tokens: str | Sequence[str]) -> int:
        """Incrementally index one document (0 retraining!). Returns tokens added."""
        toks = (
            tokenize_symbolic(text_or_tokens)
            if isinstance(text_or_tokens, str)
            else list(text_or_tokens)
        )
        if not toks:
            return 0

        # Insert sentinel boundary so matches never span two unrelated documents.
        if self._tokens:
            self._tokens.append(_DOC_SEP_TOKEN)
            self._prev_uni.append(-1)
            self._prev_bi.append(-1)
            self._prev_tri.append(-1)

        base = len(self._tokens)
        for offset, tok in enumerate(toks):
            pos = base + offset
            self._tokens.append(tok)
            self._prev_uni.append(-1)
            self._prev_bi.append(-1)
            self._prev_tri.append(-1)

            # Link previous token `pos - 1` ONLY once its continuation `tok` is appended.
            if offset >= 1:
                p_ins = pos - 1
                t1 = self._tokens[p_ins]
                self._prev_uni[p_ins] = self._uni_head.get(t1, -1)
                self._uni_head[t1] = p_ins
                if offset >= 2:
                    t2 = self._tokens[p_ins - 1]
                    bi_k = (t2, t1)
                    self._prev_bi[p_ins] = self._bi_head.get(bi_k, -1)
                    self._bi_head[bi_k] = p_ins
                if offset >= 3:
                    t3 = self._tokens[p_ins - 2]
                    t2 = self._tokens[p_ins - 1]
                    tri_k = (t3, t2, t1)
                    self._prev_tri[p_ins] = self._tri_head.get(tri_k, -1)
                    self._tri_head[tri_k] = p_ins

        self._n_docs += 1
        self._n_indexed_tokens += len(toks)
        return len(toks)

    def add_documents(self, docs: Sequence[str | Sequence[str]]) -> int:
        """Incrementally index a batch of documents. Returns total tokens added."""
        total = 0
        for d in docs:
            total += self.add_document(d)
        return total

    def predict_corpus(self, context: str | Sequence[str]) -> SymbolicPrediction:
        """Predict next-token distribution strictly from the indexed corpus suffix chains."""
        ctx = tokenize_symbolic(context) if isinstance(context, str) else list(context)
        n_ctx = len(ctx)
        if n_ctx == 0 or not self._tokens:
            return SymbolicPrediction({}, 0.0, 0.0, 0, 0, 0, self.name)

        toks = self._tokens
        n_toks = len(toks)
        c_end = n_ctx - 1
        prev1 = ctx[c_end]
        prev2 = ctx[c_end - 1] if n_ctx >= 2 else None
        prev3 = ctx[c_end - 2] if n_ctx >= 3 else None

        cand_scores: dict[str, float] = {}
        cand_maxl: dict[str, int] = {}
        max_l = 0
        seen_pos: set[int] = set()

        def _extend_and_record(p: int, base_ml: int) -> None:
            nonlocal max_l
            nxt = toks[p + 1]
            if nxt == _DOC_SEP_TOKEN:
                return
            ml = base_ml
            while (
                ml < self.max_ctx_len
                and p - ml >= 0
                and c_end - ml >= 0
                and toks[p - ml] != _DOC_SEP_TOKEN
                and toks[p - ml] == ctx[c_end - ml]
            ):
                ml += 1
            if ml < self.min_corpus_match_len:
                return
            if ml > max_l:
                max_l = ml
            wt = self._len_pow[ml]
            cand_scores[nxt] = cand_scores.get(nxt, 0.0) + wt
            if ml > cand_maxl.get(nxt, 0):
                cand_maxl[nxt] = ml

        # Pass 0: L >= 3 via trigram chain (prevents common bigrams from starving rare exact spans)
        if prev3 is not None and prev2 is not None:
            p = self._tri_head.get((prev3, prev2, prev1), -1)
            hits = 0
            while p >= 0 and hits < self.max_chain:
                if p + 1 < n_toks and p not in seen_pos:
                    seen_pos.add(p)
                    hits += 1
                    _extend_and_record(p, 3)
                p = self._prev_tri[p]

        # Pass 1: L >= 2 via bigram chain
        if prev2 is not None and self.min_corpus_match_len <= 2:
            p = self._bi_head.get((prev2, prev1), -1)
            hits = 0
            while p >= 0 and hits < self.max_chain:
                if p + 1 < n_toks and p not in seen_pos:
                    seen_pos.add(p)
                    hits += 1
                    _extend_and_record(p, 2)
                p = self._prev_bi[p]

        # Pass 2: L == 1 via unigram chain (only if min_corpus_match_len == 1)
        if self.min_corpus_match_len <= 1:
            p = self._uni_head.get(prev1, -1)
            hits = 0
            while p >= 0 and hits < self.max_chain:
                if p + 1 < n_toks and p not in seen_pos:
                    seen_pos.add(p)
                    hits += 1
                    _extend_and_record(p, 1)
                p = self._prev_uni[p]

        return _finalize_sparse_dict(
            cand_scores,
            cand_maxl,
            max_l=max_l,
            top_len_bonus=self.top_len_bonus,
            smooth_k=self.smooth_k,
            alpha_mass=self.alpha_mass,
            k_max=self.k_max,
            source=self.name,
        )

    def predict(
        self,
        context: str | Sequence[str],
        *,
        indoc_state: InDocSuffixState | None = None,
        indoc_weight: float = 0.55,
    ) -> SymbolicPrediction:
        """Query corpus suffix index, optionally convex-blended with live `indoc_state`."""
        corp = self.predict_corpus(context)
        if indoc_state is None:
            return corp
        indoc = self.indoc_copier.step_predict(indoc_state)
        if not corp.feat_active:
            return indoc
        if not indoc.feat_active:
            return corp

        # Prefer whichever carries a strictly longer exact suffix match when length differs widely,
        # otherwise blend cleanly with `indoc_weight`.
        w_in = min(max(float(indoc_weight), 0.0), 1.0)
        if indoc.raw_max_match_len > corp.raw_max_match_len + 1:
            w_in = max(w_in, 0.80)
        elif corp.raw_max_match_len > indoc.raw_max_match_len + 1:
            w_in = min(w_in, 0.20)
        w_co = 1.0 - w_in

        merged: dict[str, float] = {}
        for tok, p in corp.probs.items():
            merged[tok] = merged.get(tok, 0.0) + w_co * p
        for tok, p in indoc.probs.items():
            merged[tok] = merged.get(tok, 0.0) + w_in * p

        ranked = sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))[: self.k_max]
        probs = dict(ranked)
        mass = sum(probs.values())
        if mass > 1.0:
            scale = (1.0 - 1e-13) / mass
            probs = {t: p * scale for t, p in probs.items()}
            mass = sum(probs.values())
        max_p = max(probs.values()) if probs else 0.0
        raw_ml = max(corp.raw_max_match_len, indoc.raw_max_match_len)
        return SymbolicPrediction(
            probs=probs,
            mass=float(mass),
            feat_max_p=float(max_p),
            feat_active=1 if probs else 0,
            feat_match_len=min(raw_ml, 4),
            raw_max_match_len=raw_ml,
            source="combined_corpus_indoc",
        )

    def draft_continuation(
        self,
        context: str | Sequence[str],
        *,
        max_draft: int = 8,
        min_match_len: int = 2,
        min_prob: float = 0.65,
        indoc_tokens: Sequence[str] | None = None,
    ) -> list[DraftToken]:
        """Zero-VRAM CPU lookup speculative drafter for exact IPs, wikilinks, and quotes.

        Iteratively extends `context` using deterministic top-1 lookup while both match length
        and symbolic confidence clear thresholds. Intended to feed a single parallel target-model
        verification step (lossless speculative decoding or exact simplex-mixed verification).
        """
        ctx = tokenize_symbolic(context) if isinstance(context, str) else list(context)
        indoc_state: InDocSuffixState | None = None
        if indoc_tokens is not None:
            indoc_state = self.indoc_copier.new_state()
            for tok in indoc_tokens:
                self.indoc_copier.step_observe(indoc_state, tok)

        drafts: list[DraftToken] = []
        for _ in range(max(int(max_draft), 0)):
            pred = self.predict(ctx, indoc_state=indoc_state)
            tok, prob = pred.top_token()
            if tok is None or pred.raw_max_match_len < min_match_len or prob < min_prob:
                break
            drafts.append(
                DraftToken(
                    token=tok,
                    sym_prob=float(prob),
                    match_len=int(pred.raw_max_match_len),
                    source=pred.source,
                )
            )
            ctx.append(tok)
            if indoc_state is not None:
                self.indoc_copier.step_observe(indoc_state, tok)
        return drafts


# ---------------------------------------------------------------------------
# Inference-Time Simplex Mixing: OpenAI Logprobs Parser & Convex Simplex Mixer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NeuralTopKDist:
    """Normalized neural top-K distribution with explicit tail-mass accounting."""

    probs: dict[str, float]
    tail_mass: float
    entropy_nats: float
    vocab_size: int = INKLING_HF_VOCAB_SIZE

    def prob_of(self, token: str, min_prob: float = 1e-12) -> float:
        if token in self.probs:
            return max(self.probs[token], min_prob)
        rem = max(self.vocab_size - len(self.probs), 1)
        return max(self.tail_mass / float(rem), min_prob)

    def top_token(self) -> tuple[str | None, float]:
        if not self.probs:
            return None, 0.0
        best = min(self.probs.items(), key=lambda kv: (-kv[1], kv[0]))
        return best[0], best[1]


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def parse_openai_logprobs(
    logprobs_input: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
    *,
    vocab_size: int = INKLING_HF_VOCAB_SIZE,
    from_logits: bool = False,
) -> NeuralTopKDist:
    """Parse OpenAI `logprobs` payloads (or raw `{token: logprob}` dicts) into `NeuralTopKDist`.

    Accepts:
      1. OpenAI `ChatCompletionTokenLogprob` dict:
         `{"token": "26", "logprob": -0.4, "top_logprobs": [{"token": "26", "logprob": -0.4}, ...]}`
      2. List of OpenAI `TopLogprob` dicts: `[{"token": "26", "logprob": -0.4}, ...]`
      3. Plain mapping `{token: logprob}` (or `{token: raw_logit}` with `from_logits=True`).
    Malformed / non-finite / None entries are skipped gracefully without raising.
    """
    raw: dict[str, float] = {}
    if isinstance(logprobs_input, Mapping):
        if "top_logprobs" in logprobs_input:
            top_seq = logprobs_input.get("top_logprobs")
            if isinstance(top_seq, Sequence) and not isinstance(top_seq, (str, bytes)):
                for item in top_seq:
                    if isinstance(item, Mapping) and "token" in item and item["token"] is not None:
                        lp = _safe_float(item.get("logprob"))
                        if lp is not None:
                            tok = str(item["token"])
                            raw[tok] = max(raw.get(tok, -math.inf), lp)
            if "token" in logprobs_input and logprobs_input["token"] is not None:
                lp = _safe_float(logprobs_input.get("logprob"))
                if lp is not None:
                    tok = str(logprobs_input["token"])
                    if tok not in raw:
                        raw[tok] = lp
        else:
            for tok, lp_val in logprobs_input.items():
                if tok is None:
                    continue
                lp = _safe_float(lp_val)
                if lp is not None:
                    raw[str(tok)] = lp
    elif isinstance(logprobs_input, Sequence) and not isinstance(logprobs_input, (str, bytes)):
        for item in logprobs_input:
            if isinstance(item, Mapping) and "token" in item and item["token"] is not None:
                lp = _safe_float(item.get("logprob"))
                if lp is not None:
                    tok = str(item["token"])
                    raw[tok] = max(raw.get(tok, -math.inf), lp)

    if not raw:
        v = max(int(vocab_size), 2)
        return NeuralTopKDist({}, 1.0, math.log(float(v)), v)

    if from_logits:
        m = max(raw.values())
        exps = {t: math.exp(v - m) for t, v in raw.items()}
        z = sum(exps.values())
        probs = {t: e / z for t, e in exps.items()}
        tail_mass = 0.0
    else:
        probs = {t: math.exp(min(v, 0.0)) for t, v in raw.items()}
        tot = sum(probs.values())
        if tot > 1.0:
            probs = {t: p / tot for t, p in probs.items()}
            tail_mass = 0.0
        else:
            tail_mass = max(0.0, 1.0 - tot)

    # Exact information-theoretic lower bound on full-vocab entropy (obs + compressed tail bucket).
    h = 0.0
    for p in probs.values():
        if p > 1e-30:
            h -= p * math.log(p)
    if tail_mass > 1e-12:
        h -= tail_mass * math.log(tail_mass)

    return NeuralTopKDist(probs=probs, tail_mass=float(tail_mass), entropy_nats=float(h), vocab_size=int(vocab_size))


def _project_subsimplex(vec: Sequence[float]) -> list[float]:
    """Exact Euclidean projection onto the sub-simplex `{x >= 0, sum(x) <= 1}` (Duchi et al.)."""
    clipped = [max(float(x), 0.0) for x in vec]
    if sum(clipped) <= 1.0:
        return clipped
    # Project onto the unit simplex {x >= 0, sum(x) == 1}
    u = sorted(clipped, reverse=True)
    cssv = 0.0
    rho = 0
    for j, val in enumerate(u):
        cssv += val
        if val - (cssv - 1.0) / float(j + 1) > 0.0:
            rho = j
    theta = (sum(u[: rho + 1]) - 1.0) / float(rho + 1)
    return [max(x - theta, 0.0) for x in clipped]


def _simplex_fgh(
    p_base: Sequence[float],
    p_exps: Sequence[Sequence[float]],
    lam: Sequence[float],
    reg: float,
) -> tuple[float, list[float], list[list[float]], float]:
    """Exact objective, gradient, and Hessian of convex simplex mixture NLL + 0.5*reg*||lam||^2."""
    n = len(p_base)
    k = len(lam)
    nll_sum = 0.0
    g = [0.0] * k
    h = [[0.0] * k for _ in range(k)]
    sum_lam = sum(lam)

    for i in range(n):
        pb = max(float(p_base[i]), 1e-30)
        pe_row = p_exps[i]
        pm = (1.0 - sum_lam) * pb
        for a in range(k):
            pm += lam[a] * max(float(pe_row[a]), 1e-30)
        pm = max(pm, 1e-30)
        nll_sum -= math.log(pm)
        inv_pm = 1.0 / pm
        inv_pm2 = inv_pm * inv_pm
        diffs = [max(float(pe_row[a]), 1e-30) - pb for a in range(k)]
        for a in range(k):
            da = diffs[a]
            g[a] -= da * inv_pm
            for b in range(a, k):
                h[a][b] += da * diffs[b] * inv_pm2

    inv_n = 1.0 / float(max(n, 1))
    nll = nll_sum * inv_n
    pen = 0.0
    for a in range(k):
        pen += lam[a] * lam[a]
        g[a] = g[a] * inv_n + reg * lam[a]
        for b in range(a, k):
            val = h[a][b] * inv_n + (reg if a == b else 0.0)
            h[a][b] = val
            h[b][a] = val
    return nll + 0.5 * reg * pen, g, h, nll


def _solve_linear_small(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Small dense Gaussian elimination with partial pivoting (zero external deps, `m <= 16`)."""
    m = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(mat[r][col]))
        if abs(mat[piv][col]) < 1e-15:
            return None
        if piv != col:
            mat[col], mat[piv] = mat[piv], mat[col]
        diag = mat[col][col]
        for j in range(col, m + 1):
            mat[col][j] /= diag
        for r in range(m):
            if r == col:
                continue
            factor = mat[r][col]
            if factor != 0.0:
                for j in range(col, m + 1):
                    mat[r][j] -= factor * mat[col][j]
    return [mat[i][m] for i in range(m)]


def solve_simplex_mix_lambdas(
    p_base: Sequence[float],
    p_exps: Sequence[Sequence[float]],
    *,
    reg: float = 1e-4,
    tol: float = 1e-11,
    max_iter: int = 80,
    no_harm_guard: bool = True,
) -> tuple[list[float], float, float]:
    """Solve strictly convex sub-simplex mixture `min_{lam >= 0, sum(lam) <= 1} NLL(lam) + 0.5*reg*||lam||^2`.

    Pure-Python `fp64` active-set damped Newton + coordinate polish mirroring
    Exact damped Newton solver on the probability simplex with an exact
    `lam = 0` no-harm guard. Returns `(lambdas, objective, kkt_residual)`.
    """
    n = len(p_base)
    if n == 0:
        return [], 0.0, 0.0
    k = len(p_exps[0])
    if k == 0:
        return [], 0.0, 0.0

    reg_f = max(float(reg), 0.0)
    lam = [0.0] * k
    f_cur, g_cur, h_cur, nll0 = _simplex_fgh(p_base, p_exps, lam, reg_f)
    f0 = f_cur
    proj = _project_subsimplex([lam[i] - g_cur[i] for i in range(k)])
    kkt = max(abs(lam[i] - proj[i]) for i in range(k))
    if kkt <= tol:
        return [0.0] * k, float(f0), float(kkt)

    for _ in range(max_iter):
        proj = _project_subsimplex([lam[i] - g_cur[i] for i in range(k)])
        kkt = max(abs(lam[i] - proj[i]) for i in range(k))
        if kkt <= tol:
            break

        on_face = (sum(lam) >= 1.0 - 1e-12) and (sum(proj) >= 1.0 - 1e-12)
        d = [0.0] * k
        if not on_face:
            free = [i for i in range(k) if (lam[i] > 1e-14) or (g_cur[i] < -1e-15)]
            if free:
                m_f = len(free)
                h_ff = [
                    [h_cur[free[r]][free[c]] + (1e-12 if r == c else 0.0) for c in range(m_f)]
                    for r in range(m_f)
                ]
                rhs = [-g_cur[fi] for fi in free]
                sol = _solve_linear_small(h_ff, rhs)
                if sol is not None:
                    for idx_i, fi in enumerate(free):
                        d[fi] = sol[idx_i]
                else:
                    d = [proj[i] - lam[i] for i in range(k)]
            else:
                d = [proj[i] - lam[i] for i in range(k)]
        else:
            pos = [i for i in range(k) if lam[i] > 1e-14]
            if pos:
                mu_est = sum(g_cur[i] for i in pos) / float(len(pos))
                free = [i for i in range(k) if (lam[i] > 1e-14) or (g_cur[i] < mu_est - 1e-14)]
            else:
                free = list(range(k))
            m_f = len(free)
            if m_f >= 2:
                kkt_mat = [[0.0] * (m_f + 1) for _ in range(m_f + 1)]
                for r in range(m_f):
                    for c in range(m_f):
                        kkt_mat[r][c] = h_cur[free[r]][free[c]] + (1e-12 if r == c else 0.0)
                    kkt_mat[r][m_f] = 1.0
                    kkt_mat[m_f][r] = 1.0
                rhs = [-g_cur[fi] for fi in free] + [0.0]
                sol = _solve_linear_small(kkt_mat, rhs)
                if sol is not None:
                    for idx_i, fi in enumerate(free):
                        d[fi] = sol[idx_i]
                else:
                    d = [proj[i] - lam[i] for i in range(k)]
            else:
                d = [proj[i] - lam[i] for i in range(k)]

        if sum(g_cur[i] * d[i] for i in range(k)) >= -1e-18:
            d = [proj[i] - lam[i] for i in range(k)]

        step = 1.0
        accepted = False
        for _ls in range(28):
            cand = _project_subsimplex([lam[i] + step * d[i] for i in range(k)])
            delta = [cand[i] - lam[i] for i in range(k)]
            dir_deriv = sum(g_cur[i] * delta[i] for i in range(k))
            if dir_deriv >= 0.0 and step < 1e-6:
                break
            f_new, g_new, h_new, _ = _simplex_fgh(p_base, p_exps, cand, reg_f)
            if f_new <= f_cur + 1e-4 * dir_deriv + 1e-15:
                moved = max(abs(x) for x in delta)
                lam, f_cur, g_cur, h_cur = cand, f_new, g_new, h_new
                accepted = True
                if moved < 1e-15:
                    step = 0.0
                break
            step *= 0.5

        if not accepted:
            d_pg = [proj[i] - lam[i] for i in range(k)]
            step_pg = 1.0
            for _ls in range(24):
                cand = _project_subsimplex([lam[i] + step_pg * d_pg[i] for i in range(k)])
                f_new, g_new, h_new, _ = _simplex_fgh(p_base, p_exps, cand, reg_f)
                if f_new < f_cur - 1e-15:
                    lam, f_cur, g_cur, h_cur = cand, f_new, g_new, h_new
                    accepted = True
                    break
                step_pg *= 0.5
            if not accepted:
                break
        if step == 0.0:
            break

    # Safeguarded 1D coordinate-bisection polish if active-set switching left kkt > tol
    f_star, g_star, _, nll_star = _simplex_fgh(p_base, p_exps, lam, reg_f)
    proj = _project_subsimplex([lam[i] - g_star[i] for i in range(k)])
    kkt_final = max(abs(lam[i] - proj[i]) for i in range(k))

    if kkt_final > tol:
        for _ in range(30):
            if kkt_final <= tol:
                break
            for c in range(k):
                hi_c = max(0.0, 1.0 - sum(lam) + lam[c])
                if hi_c <= 1e-15:
                    lam[c] = 0.0
                    continue
                lo_v, hi_v = 0.0, hi_c

                def _deriv_c(x: float) -> float:
                    tot_d = 0.0
                    s_other = sum(lam) - lam[c]
                    for i in range(n):
                        pb = max(float(p_base[i]), 1e-30)
                        pe_row = p_exps[i]
                        pm = (1.0 - s_other - x) * pb + x * max(float(pe_row[c]), 1e-30)
                        for j in range(k):
                            if j != c:
                                pm += lam[j] * max(float(pe_row[j]), 1e-30)
                        diff = max(float(pe_row[c]), 1e-30) - pb
                        tot_d -= diff / max(pm, 1e-30)
                    return tot_d / float(n) + reg_f * x

                if _deriv_c(0.0) >= 0.0:
                    lam[c] = 0.0
                elif _deriv_c(hi_v) <= 0.0:
                    lam[c] = hi_v
                else:
                    for _b in range(52):
                        mid = 0.5 * (lo_v + hi_v)
                        if _deriv_c(mid) > 0.0:
                            hi_v = mid
                        else:
                            lo_v = mid
                    lam[c] = 0.5 * (lo_v + hi_v)
            f_star, g_star, _, nll_star = _simplex_fgh(p_base, p_exps, lam, reg_f)
            proj = _project_subsimplex([lam[i] - g_star[i] for i in range(k)])
            kkt_final = max(abs(lam[i] - proj[i]) for i in range(k))

    if no_harm_guard and (nll_star >= nll0 - 1e-14 or f_star >= f0 - 1e-14):
        return [0.0] * k, float(f0), 0.0
    return [float(x) for x in lam], float(f_star), float(kkt_final)


def compute_causal_bin_id(
    n_bins: int,
    feat_active: int,
    feat_max_p: float,
    entropy_nats: float,
    *,
    conf_median: float = 0.5,
    entropy_median: float = 0.8,
    feat_match_len: int = 0,
) -> int:
    """Strictly causal discrete bin assignment (`B in {1, 4, 8, 10, 16}`), mirroring Abacus v2."""
    b = int(n_bins)
    if b == 1:
        return 0
    act = 1 if int(feat_active) > 0 else 0
    ent_hi = 1 if float(entropy_nats) > float(entropy_median) else 0
    conf_hi = 1 if (act == 1 and float(feat_max_p) > float(conf_median)) else 0
    if b == 4:
        if act == 0:
            return ent_hi
        return 3 if conf_hi else 2
    if b == 8:
        return (act << 2) | (conf_hi << 1) | ent_hi
    if b == 10:
        ml = min(max(int(feat_match_len), 0), 4)
        return ml * 2 + ent_hi
    if b == 16:
        ml3 = min(max(int(feat_match_len), 0), 3)
        return (ml3 << 2) | (conf_hi << 1) | ent_hi
    raise ValueError(f"Unsupported n_bins={b}; expected 1, 4, 8, 10, or 16")


@dataclass(frozen=True)
class SimplexMixerSpec:
    """Serializable simplex mixer specification (analytic entropy gate or learned convex bins)."""

    mode: str = "analytic"                       # "analytic" or "learned_bins"
    n_experts: int = 1
    # Analytic entropy + match-length gate parameters
    entropy_threshold: float = 0.50              # nats above which neural uncertainty opens the gate
    entropy_scale: float = 0.22                  # sigmoid temperature over (H - threshold)
    min_match_len: int = 2                       # suffix match length needed for strong gate lift
    max_lambda: float = 0.88                     # hard cap on symbolic mass (keeps neural floor > 0)
    # Learned binned convex simplex parameters (Abacus v2 `JointSimplexMixerSpec` analog)
    n_bins: int = 1
    lambdas: tuple[tuple[float, ...], ...] = ()
    conf_median: float = 0.5
    entropy_median: float = 0.8
    reg: float = 1e-4

    def __post_init__(self) -> None:
        if self.mode not in ("analytic", "learned_bins"):
            raise ValueError(f"Unsupported SimplexMixerSpec.mode={self.mode!r}; expected 'analytic' or 'learned_bins'")
        if self.n_experts < 1:
            raise ValueError(f"n_experts must be >= 1, got {self.n_experts}")
        if not (0.0 <= self.max_lambda <= 1.0):
            raise ValueError(f"max_lambda must be in [0, 1], got {self.max_lambda}")
        if self.mode == "learned_bins":
            if self.n_bins not in (1, 4, 8, 10, 16):
                raise ValueError(f"Unsupported n_bins={self.n_bins} for learned_bins")
            if len(self.lambdas) != self.n_bins:
                raise ValueError(f"lambdas rows ({len(self.lambdas)}) != n_bins ({self.n_bins})")
            for bi, row in enumerate(self.lambdas):
                if len(row) != self.n_experts:
                    raise ValueError(f"lambdas[{bi}] len ({len(row)}) != n_experts ({self.n_experts})")
                s = 0.0
                for ki, v in enumerate(row):
                    if not math.isfinite(v) or v < 0.0 or v > 1.0:
                        raise ValueError(f"lambdas[{bi}][{ki}]={v!r} out of [0, 1]")
                    s += v
                if s > 1.0 + 1e-12:
                    raise ValueError(f"lambdas[{bi}] sum={s} exceeds simplex cap 1.0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "n_experts": self.n_experts,
            "entropy_threshold": self.entropy_threshold,
            "entropy_scale": self.entropy_scale,
            "min_match_len": self.min_match_len,
            "max_lambda": self.max_lambda,
            "n_bins": self.n_bins,
            "lambdas": [list(row) for row in self.lambdas],
            "conf_median": self.conf_median,
            "entropy_median": self.entropy_median,
            "reg": self.reg,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SimplexMixerSpec":
        raw_lams = d.get("lambdas") or ()
        return cls(
            mode=str(d.get("mode", "analytic")),
            n_experts=int(d.get("n_experts", 1)),
            entropy_threshold=float(d.get("entropy_threshold", 0.50)),
            entropy_scale=float(d.get("entropy_scale", 0.22)),
            min_match_len=int(d.get("min_match_len", 2)),
            max_lambda=float(d.get("max_lambda", 0.88)),
            n_bins=int(d.get("n_bins", 1)),
            lambdas=tuple(tuple(float(x) for x in row) for row in raw_lams),
            conf_median=float(d.get("conf_median", 0.5)),
            entropy_median=float(d.get("entropy_median", 0.8)),
            reg=float(d.get("reg", 1e-4)),
        )


@dataclass(frozen=True)
class MixedPrediction:
    """Result of mixing neural top-K distribution with K symbolic experts on the simplex."""

    probs: dict[str, float]
    ood_prob: float
    lambdas: tuple[float, ...]
    lambda_neural: float
    neural_entropy: float
    top_token: str | None
    top_prob: float
    vocab_size: int

    def prob_of(self, token: str, min_prob: float = 1e-12) -> float:
        return max(self.probs.get(token, self.ood_prob), min_prob)

    def total_mass(self) -> float:
        """Exact full-vocabulary probability sum (must equal 1.0 to machine precision)."""
        rem = max(self.vocab_size - len(self.probs), 0)
        return float(sum(self.probs.values()) + float(rem) * self.ood_prob)


@dataclass(frozen=True)
class PairedEvalSummary:
    """Paired statistical comparison between simplex-mixed vs pure neural predictions."""

    n_tokens: int
    neural_mean_nll: float
    mixed_mean_nll: float
    delta_nll: float             # mixed - neural (negative = improvement)
    delta_nll_se: float
    delta_nll_ci95: tuple[float, float]
    neural_bpt: float            # bits per token = nats / ln(2)
    mixed_bpt: float
    delta_bpt: float
    neural_top1_acc: float
    mixed_top1_acc: float
    mean_lambda_sym: float
    active_rate: float


class SimplexLogitMixer:
    """Inference-time convex simplex mixer over neural logprobs and symbolic suffix experts."""

    def __init__(self, spec: SimplexMixerSpec | None = None) -> None:
        self.spec = spec if spec is not None else SimplexMixerSpec()

    def _analytic_lambdas(
        self,
        neural: NeuralTopKDist,
        sym_preds: Sequence[SymbolicPrediction],
    ) -> tuple[float, ...]:
        """Entropy + suffix-match-length triggered simplex weights (exact 0 when inactive)."""
        s = self.spec
        k = len(sym_preds)
        if k == 0:
            return ()

        raw_scores: list[float] = []
        for sp in sym_preds:
            if not sp.feat_active or sp.feat_max_p <= 0.0:
                raw_scores.append(0.0)
                continue
            # Neural uncertainty factor in (0, 1)
            z_ent = (neural.entropy_nats - s.entropy_threshold) / max(s.entropy_scale, 1e-6)
            z_ent = max(min(z_ent, 20.0), -20.0)
            ent_gate = 1.0 / (1.0 + math.exp(-z_ent))
            # Exact suffix-match-length factor: long verbatim matches earn trust even at moderate H
            ml_gain = 1.0 - math.exp(-0.55 * float(max(sp.raw_max_match_len, 1)))
            if sp.raw_max_match_len < s.min_match_len:
                ml_gain *= 0.35
            # Combine: strong long match + high symbolic confidence can override uncertain neural logits
            # while still letting a rock-solid neural prediction (ent_gate ~ 0.05) dominate short matches.
            long_override = (
                0.75 * sp.feat_max_p
                if sp.raw_max_match_len >= max(s.min_match_len + 1, 3) and sp.feat_max_p >= 0.70
                else 0.0
            )
            eff = max(ent_gate * ml_gain * sp.feat_max_p, long_override * (0.4 + 0.6 * ent_gate))
            raw_scores.append(min(max(eff, 0.0), s.max_lambda))

        tot = sum(raw_scores)
        if tot <= 0.0:
            return tuple(0.0 for _ in range(k))
        if tot > s.max_lambda:
            scale = s.max_lambda / tot
            return tuple(x * scale for x in raw_scores)
        return tuple(raw_scores)

    def resolve_lambdas(
        self,
        neural: NeuralTopKDist,
        sym_preds: Sequence[SymbolicPrediction],
    ) -> tuple[float, ...]:
        """Resolve strictly causal simplex weights `(lam_1, ..., lam_K)` with `sum <= 1.0`."""
        k = len(sym_preds)
        if k == 0:
            return ()
        if self.spec.mode == "analytic":
            return self._analytic_lambdas(neural, sym_preds)

        if k != self.spec.n_experts:
            raise ValueError(
                f"Expected {self.spec.n_experts} symbolic experts for learned_bins spec, got {k}"
            )
        ens_act = max(sp.feat_active for sp in sym_preds)
        if ens_act == 0:
            return tuple(0.0 for _ in range(k))
        ens_mp = max(sp.feat_max_p for sp in sym_preds)
        ens_ml = max(sp.feat_match_len for sp in sym_preds)
        bid = compute_causal_bin_id(
            self.spec.n_bins,
            ens_act,
            ens_mp,
            neural.entropy_nats,
            conf_median=self.spec.conf_median,
            entropy_median=self.spec.entropy_median,
            feat_match_len=ens_ml,
        )
        row = self.spec.lambdas[bid]
        # Zero out any inactive individual expert cleanly
        lams = [float(row[i]) if sym_preds[i].feat_active else 0.0 for i in range(k)]
        s_lam = sum(lams)
        if s_lam > 1.0:
            lams = [x / s_lam for x in lams]
        return tuple(lams)

    def mix(
        self,
        neural_logprobs: NeuralTopKDist | Mapping[str, Any] | Sequence[Mapping[str, Any]],
        sym_pred_or_preds: SymbolicPrediction | Sequence[SymbolicPrediction],
        *,
        vocab_size: int = INKLING_HF_VOCAB_SIZE,
        from_logits: bool = False,
    ) -> MixedPrediction:
        """Form exact full-vocabulary convex simplex mixture `p_mix = (1 - sum lam) p_neural + sum lam_k p_k`."""
        neural = (
            neural_logprobs
            if isinstance(neural_logprobs, NeuralTopKDist)
            else parse_openai_logprobs(neural_logprobs, vocab_size=vocab_size, from_logits=from_logits)
        )
        sym_preds = (
            [sym_pred_or_preds]
            if isinstance(sym_pred_or_preds, SymbolicPrediction)
            else list(sym_pred_or_preds)
        )
        v = neural.vocab_size
        lams = self.resolve_lambdas(neural, sym_preds)
        lam_neural = max(1.0 - sum(lams), 0.0)

        # Union of explicit support tokens
        support: set[str] = set(neural.probs.keys())
        for sp, lk in zip(sym_preds, lams):
            if lk > 0.0:
                support.update(sp.probs.keys())

        rem_n = max(v - len(neural.probs), 1)
        u_neural_ood = neural.tail_mass / float(rem_n)
        u_bg = 1.0 / float(max(v, 1))

        # Exact OOD probability for every token outside `support`
        ood_prob = lam_neural * u_neural_ood
        for sp, lk in zip(sym_preds, lams):
            if lk > 0.0:
                ood_prob += lk * (1.0 - sp.mass) * u_bg

        mixed_probs: dict[str, float] = {}
        for tok in support:
            p_n = neural.probs[tok] if tok in neural.probs else u_neural_ood
            pv = lam_neural * p_n
            for sp, lk in zip(sym_preds, lams):
                if lk > 0.0:
                    pv += lk * ((1.0 - sp.mass) * u_bg + sp.probs.get(tok, 0.0))
            mixed_probs[tok] = pv

        if mixed_probs:
            best_tok, best_p = min(mixed_probs.items(), key=lambda kv: (-kv[1], kv[0]))
        else:
            best_tok, best_p = None, 0.0

        return MixedPrediction(
            probs=mixed_probs,
            ood_prob=float(ood_prob),
            lambdas=lams,
            lambda_neural=float(lam_neural),
            neural_entropy=float(neural.entropy_nats),
            top_token=best_tok,
            top_prob=float(best_p),
            vocab_size=v,
        )

    @classmethod
    def fit_convex_bins(
        cls,
        calibration_records: Sequence[
            tuple[str, NeuralTopKDist | Mapping[str, Any] | Sequence[Mapping[str, Any]], SymbolicPrediction | Sequence[SymbolicPrediction]]
        ],
        *,
        candidate_bins: Sequence[int] = (1, 4, 8, 10),
        reg: float = 1e-4,
        min_bin_tokens: int = 8,
        vocab_size: int = INKLING_HF_VOCAB_SIZE,
    ) -> tuple["SimplexLogitMixer", dict[str, Any]]:
        """Fit a binned strictly convex `SimplexMixerSpec` via 2-fold CV (exact no-harm guard)."""
        if not calibration_records:
            raise ValueError("fit_convex_bins requires >= 1 calibration record")

        parsed: list[tuple[str, NeuralTopKDist, list[SymbolicPrediction]]] = []
        for target, n_raw, s_raw in calibration_records:
            nd = (
                n_raw
                if isinstance(n_raw, NeuralTopKDist)
                else parse_openai_logprobs(n_raw, vocab_size=vocab_size)
            )
            sps = [s_raw] if isinstance(s_raw, SymbolicPrediction) else list(s_raw)
            parsed.append((str(target), nd, sps))

        k_exp = len(parsed[0][2])
        p_base_all = [nd.prob_of(tgt) for tgt, nd, _ in parsed]
        p_exps_all = [[sp.prob_of(tgt, vocab_size=nd.vocab_size) for sp in sps] for tgt, nd, sps in parsed]
        act_all = [max(sp.feat_active for sp in sps) for _, _, sps in parsed]
        mp_all = [max(sp.feat_max_p for sp in sps) for _, _, sps in parsed]
        ml_all = [max(sp.feat_match_len for sp in sps) for _, _, sps in parsed]
        ent_all = [nd.entropy_nats for _, nd, _ in parsed]

        def _median(xs: list[float], default: float) -> float:
            if not xs:
                return default
            sx = sorted(xs)
            mid = len(sx) // 2
            return sx[mid] if len(sx) % 2 == 1 else 0.5 * (sx[mid - 1] + sx[mid])

        def _fit_one(indices: Sequence[int], n_bins: int) -> tuple[SimplexMixerSpec, float]:
            act_mps = [mp_all[i] for i in indices if act_all[i] > 0]
            c_med = _median(act_mps, 0.5)
            e_med = _median([ent_all[i] for i in indices], 0.8)

            buckets: dict[int, list[int]] = {b: [] for b in range(n_bins)}
            for i in indices:
                bid = compute_causal_bin_id(
                    n_bins, act_all[i], mp_all[i], ent_all[i],
                    conf_median=c_med, entropy_median=e_med, feat_match_len=ml_all[i],
                )
                buckets[bid].append(i)

            lam_rows: list[tuple[float, ...]] = []
            max_kkt = 0.0
            for b in range(n_bins):
                idxs = buckets[b]
                if len(idxs) < min_bin_tokens:
                    lam_rows.append(tuple(0.0 for _ in range(k_exp)))
                    continue
                pb_b = [p_base_all[i] for i in idxs]
                pe_b = [p_exps_all[i] for i in idxs]
                lams_b, _, kkt_b = solve_simplex_mix_lambdas(pb_b, pe_b, reg=reg, no_harm_guard=True)
                max_kkt = max(max_kkt, kkt_b)
                lam_rows.append(tuple(lams_b))

            spec = SimplexMixerSpec(
                mode="learned_bins",
                n_experts=k_exp,
                n_bins=n_bins,
                lambdas=tuple(lam_rows),
                conf_median=c_med,
                entropy_median=e_med,
                reg=reg,
            )
            return spec, max_kkt

        n_rec = len(parsed)
        has_ml = any(m > 0 for m in ml_all)
        eff_bins = sorted({int(b) for b in candidate_bins if (int(b) not in (10, 16)) or has_ml})
        if not eff_bins:
            eff_bins = [1]

        cv_nlls: dict[int, float] = {}
        best_b = eff_bins[0]
        best_cv = math.inf
        if n_rec >= 4 and len(eff_bins) > 1:
            even_idx = [i for i in range(n_rec) if i % 2 == 0]
            odd_idx = [i for i in range(n_rec) if i % 2 == 1]
            folds = [(even_idx, odd_idx), (odd_idx, even_idx)]
            for b_cand in eff_bins:
                tot_nll = 0.0
                for tr, va in folds:
                    sp_f, _ = _fit_one(tr, b_cand)
                    mx_f = cls(sp_f)
                    for i in va:
                        tgt, nd, sps = parsed[i]
                        mp_res = mx_f.mix(nd, sps)
                        tot_nll -= math.log(mp_res.prob_of(tgt))
                cv_val = tot_nll / float(n_rec)
                cv_nlls[b_cand] = cv_val
                if cv_val < best_cv - 1e-12:
                    best_cv = cv_val
                    best_b = b_cand
        else:
            cv_nlls[best_b] = float("nan")

        final_spec, max_kkt = _fit_one(list(range(n_rec)), best_b)
        info = {
            "best_n_bins": best_b,
            "cv_nlls": cv_nlls,
            "max_kkt_residual": max_kkt,
            "n_calibration": n_rec,
            "n_experts": k_exp,
        }
        return cls(final_spec), info

    def evaluate_paired(
        self,
        records: Sequence[
            tuple[str, NeuralTopKDist | Mapping[str, Any] | Sequence[Mapping[str, Any]], SymbolicPrediction | Sequence[SymbolicPrediction]]
        ],
        *,
        vocab_size: int = INKLING_HF_VOCAB_SIZE,
    ) -> PairedEvalSummary:
        """Compute exact paired NLL, bits-per-token, top-1 accuracy, and 95% CI (mixed vs neural)."""
        n = len(records)
        if n == 0:
            raise ValueError("evaluate_paired requires >= 1 record")

        n_nlls: list[float] = []
        m_nlls: list[float] = []
        deltas: list[float] = []
        n_hits = 0
        m_hits = 0
        lam_sum = 0.0
        act_cnt = 0

        for target, n_raw, s_raw in records:
            nd = (
                n_raw
                if isinstance(n_raw, NeuralTopKDist)
                else parse_openai_logprobs(n_raw, vocab_size=vocab_size)
            )
            sps = [s_raw] if isinstance(s_raw, SymbolicPrediction) else list(s_raw)
            mp = self.mix(nd, sps)

            nll_n = -math.log(nd.prob_of(target))
            nll_m = -math.log(mp.prob_of(target))
            n_nlls.append(nll_n)
            m_nlls.append(nll_m)
            deltas.append(nll_m - nll_n)

            ntop, _ = nd.top_token()
            if ntop == target:
                n_hits += 1
            if mp.top_token == target:
                m_hits += 1
            lam_sum += sum(mp.lambdas)
            if any(sp.feat_active for sp in sps):
                act_cnt += 1

        mean_n = sum(n_nlls) / float(n)
        mean_m = sum(m_nlls) / float(n)
        mean_d = sum(deltas) / float(n)
        if n > 1:
            var_d = sum((d - mean_d) ** 2 for d in deltas) / float(n - 1)
            se_d = math.sqrt(var_d / float(n))
        else:
            se_d = 0.0
        ci_lo = mean_d - 1.96 * se_d
        ci_hi = mean_d + 1.96 * se_d
        inv_ln2 = 1.0 / math.log(2.0)

        return PairedEvalSummary(
            n_tokens=n,
            neural_mean_nll=mean_n,
            mixed_mean_nll=mean_m,
            delta_nll=mean_d,
            delta_nll_se=se_d,
            delta_nll_ci95=(ci_lo, ci_hi),
            neural_bpt=mean_n * inv_ln2,
            mixed_bpt=mean_m * inv_ln2,
            delta_bpt=mean_d * inv_ln2,
            neural_top1_acc=float(n_hits) / float(n),
            mixed_top1_acc=float(m_hits) / float(n),
            mean_lambda_sym=lam_sum / float(n),
            active_rate=float(act_cnt) / float(n),
        )


# ---------------------------------------------------------------------------
# Symbolic Residual Memory: Deterministic Multi-Head N-gram Hashing & Budget Estimator
# ---------------------------------------------------------------------------


def resolve_head_orders(num_heads: int, ngram_orders: Sequence[int] = (2, 3, 4)) -> tuple[int, ...]:
    """Assign each hash head a strictly positive N-gram order (cycling `ngram_orders`)."""
    orders = [int(o) for o in ngram_orders if int(o) >= 1]
    if not orders:
        raise ValueError("ngram_orders must contain at least one order >= 1")
    if num_heads < 1 or num_heads > len(_HEAD_MULTS):
        raise ValueError(f"num_heads must be in 1..{len(_HEAD_MULTS)}, got {num_heads}")
    return tuple(orders[h % len(orders)] for h in range(num_heads))


def compute_ngram_hashes_python(
    input_ids: Sequence[Sequence[int]],
    *,
    num_heads: int = 4,
    head_buckets: int = 16_384,
    ngram_orders: Sequence[int] = (2, 3, 4),
) -> tuple[list[list[list[int]]], list[list[list[float]]]]:
    """Overflow-free strictly causal multi-head N-gram hashing in pure Python `int` (`mod 2^31 - 1`).

    Returns `(bucket_ids, valid_mask)` each of shape `(B, T, H)`:
      - `bucket_ids[b][t][h]` lies in `[h * head_buckets, (h + 1) * head_buckets)`.
      - Local bucket `0` (`h * head_buckets`) is reserved for positions `t < order - 1`
        where `valid_mask[b][t][h] == 0.0`.
    """
    if head_buckets < 2:
        raise ValueError("head_buckets must be >= 2 (bucket 0 reserved for short prefix)")
    head_orders = resolve_head_orders(num_heads, ngram_orders)
    mod_buckets = head_buckets - 1

    out_ids: list[list[list[int]]] = []
    out_mask: list[list[list[float]]] = []
    for row in input_ids:
        t_len = len(row)
        r_ids: list[list[int]] = []
        r_msk: list[list[float]] = []
        for t in range(t_len):
            h_ids: list[int] = []
            h_msk: list[float] = []
            for h_idx, order in enumerate(head_orders):
                offset = h_idx * head_buckets
                if t < order - 1:
                    h_ids.append(offset)
                    h_msk.append(0.0)
                    continue
                mult = _HEAD_MULTS[h_idx]
                salt = _HEAD_SALTS[h_idx]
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
        out_mask.append(r_msk)
    return out_ids, out_mask


def estimate_symbolic_residual_budget(
    *,
    d_model: int = INKLING_HIDDEN_SIZE,
    num_heads: int = 4,
    head_buckets: int = 16_384,
    head_dim: int = 64,
    num_layers: int = 1,
    num_passes: int = INKLING_LOOP_PASSES,
    context_gated: bool = False,
    use_match_len_sidecar: bool = False,
    offload_table_to_cpu: bool = False,
) -> dict[str, Any]:
    """Compute exact parameter, VRAM, CPU-RAM, and per-token FLOP budget for SymbolicResidualLayer."""
    table_entries = int(num_heads) * int(head_buckets)
    embed_dim = int(num_heads) * int(head_dim)
    table_params = table_entries * int(head_dim)
    sidecar_embed_params = 5 * int(head_dim) if use_match_len_sidecar else 0
    proj_in = embed_dim + (int(head_dim) if use_match_len_sidecar else 0)
    proj_params = proj_in * int(d_model)
    norm_params = int(d_model)
    gate_params = int(num_passes) + (int(d_model) + 1 if context_gated else 0)
    per_layer_params = table_params + sidecar_embed_params + proj_params + norm_params + gate_params
    total_params = per_layer_params * int(num_layers)

    vram_params = (
        (sidecar_embed_params + proj_params + norm_params + gate_params) * int(num_layers)
        if offload_table_to_cpu
        else total_params
    )
    cpu_ram_bytes_bf16 = table_params * 2 * int(num_layers) if offload_table_to_cpu else 0

    # Inference footprints (BF16 = 2 B/param; Q8_0 ~ 1.0625 B/param)
    infer_vram_bf16_mb = (vram_params * 2.0) / (1024.0 ** 2)
    infer_vram_q8_mb = (vram_params * 1.0625) / (1024.0 ** 2)
    # Training footprint (BF16 weights + BF16 grads + FP32 master + AdamW8bit ~ 2 B/param = 10 B/param;
    # FP32 AdamW = 2 + 2 + 4 + 8 = 16 B/param).
    train_vram_adamw8bit_mb = (total_params * 10.0) / (1024.0 ** 2)
    train_vram_fp32_adamw_mb = (total_params * 16.0) / (1024.0 ** 2)
    # Per-token FLOPs (2 * proj_in * d_model for out_proj + optional ctx_gate + ~4*d_model RMSNorm)
    flops_per_tok = (2 * proj_in * int(d_model) + 4 * int(d_model) + (2 * int(d_model) if context_gated else 0)) * int(num_layers)

    return {
        "d_model": int(d_model),
        "num_heads": int(num_heads),
        "head_buckets": int(head_buckets),
        "head_dim": int(head_dim),
        "table_entries_per_layer": table_entries,
        "embed_dim": embed_dim,
        "proj_in_dim": proj_in,
        "use_match_len_sidecar": bool(use_match_len_sidecar),
        "sidecar_embed_params_per_layer": sidecar_embed_params,
        "num_layers": int(num_layers),
        "num_passes": int(num_passes),
        "table_params_per_layer": table_params,
        "proj_params_per_layer": proj_params,
        "total_params": total_params,
        "pct_of_inkling_26b": (float(total_params) / 26.07e9) * 100.0,
        "offload_table_to_cpu": bool(offload_table_to_cpu),
        "infer_vram_bf16_mb": round(infer_vram_bf16_mb, 3),
        "infer_vram_q8_mb": round(infer_vram_q8_mb, 3),
        "cpu_offload_ram_bf16_mb": round(cpu_ram_bytes_bf16 / (1024.0 ** 2), 3),
        "train_vram_adamw8bit_mb": round(train_vram_adamw8bit_mb, 3),
        "train_vram_fp32_adamw_mb": round(train_vram_fp32_adamw_mb, 3),
        "flops_per_token": int(flops_per_tok),
    }


# ---------------------------------------------------------------------------
# Symbolic Residual Memory: Pure-NumPy Reference `SymbolicResidualLayerNumpy` (Always Available)
# ---------------------------------------------------------------------------


class SymbolicResidualLayerNumpy:
    """NumPy reference implementation of `SymbolicResidualLayer` (works without PyTorch).

    Exact formula at pass `pass_idx`:
        sym_concat = concat_h(mask_h * table[hash_h(input_ids)])    # (B, T, H * head_dim)
        projected  = sym_concat @ out_proj.T                        # (B, T, d_model)
        normed     = RMSNorm(projected) * norm_weight               # (B, T, d_model)
        out        = hidden_states + tanh(gate[pass_idx]) * normed
    At initialization, `gate == 0` -> `out == hidden_states` to exact `0.0` machine precision.
    """

    def __init__(
        self,
        d_model: int,
        *,
        num_heads: int = 4,
        head_buckets: int = 1024,
        head_dim: int = 16,
        ngram_orders: Sequence[int] = (2, 3, 4),
        num_passes: int = 1,
        eps: float = 1e-6,
        seed: int = 20261201,
    ) -> None:
        if np is None:  # pragma: no cover
            raise RuntimeError("NumPy is required for SymbolicResidualLayerNumpy")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_buckets = int(head_buckets)
        self.head_dim = int(head_dim)
        self.head_orders = resolve_head_orders(self.num_heads, ngram_orders)
        self.num_passes = int(max(num_passes, 1))
        self.eps = float(eps)

        rng = np.random.default_rng(int(seed))
        self.embed_dim = self.num_heads * self.head_dim
        self.table = rng.normal(0.0, 0.05, size=(self.num_heads * self.head_buckets, self.head_dim)).astype(np.float64)
        self.out_proj = rng.normal(0.0, 1.0 / math.sqrt(self.embed_dim), size=(self.d_model, self.embed_dim)).astype(np.float64)
        self.norm_weight = np.ones(self.d_model, dtype=np.float64)
        self.gate = np.zeros((self.num_passes, 1), dtype=np.float64)

    def hash_tokens(self, input_ids: Any) -> tuple[Any, Any]:
        arr = np.asarray(input_ids, dtype=np.int64)
        ids_py, msk_py = compute_ngram_hashes_python(
            arr.tolist(),
            num_heads=self.num_heads,
            head_buckets=self.head_buckets,
            ngram_orders=self.head_orders,
        )
        return np.asarray(ids_py, dtype=np.int64), np.asarray(msk_py, dtype=np.float64)

    def forward_with_cache(
        self,
        hidden_states: Any,
        input_ids: Any,
        *,
        pass_idx: int = 0,
    ) -> tuple[Any, dict[str, Any]]:
        h = np.asarray(hidden_states, dtype=np.float64)
        bsz, seq_len = h.shape[0], h.shape[1]
        b_ids, v_mask = self.hash_tokens(input_ids)  # (B, T_ctx, H)
        if b_ids.shape[1] < seq_len:
            raise ValueError(f"input_ids length {b_ids.shape[1]} < hidden_states length {seq_len}")
        if b_ids.shape[1] > seq_len:
            b_ids = b_ids[:, -seq_len:, :]
            v_mask = v_mask[:, -seq_len:, :]
        emb = self.table[b_ids] * v_mask[..., None]  # (B, T, H, head_dim)
        sym_concat = emb.reshape(bsz, seq_len, self.embed_dim)
        projected = sym_concat @ self.out_proj.T  # (B, T, D)
        rms = np.sqrt(np.mean(projected * projected, axis=-1, keepdims=True) + self.eps)
        unit = projected / rms
        normed = unit * self.norm_weight
        g_raw = float(self.gate[pass_idx, 0])
        g_val = math.tanh(g_raw)
        out = h + g_val * normed
        cache = {
            "b_ids": b_ids,
            "v_mask": v_mask,
            "sym_concat": sym_concat,
            "projected": projected,
            "rms": rms,
            "unit": unit,
            "normed": normed,
            "pass_idx": int(pass_idx),
            "g_raw": g_raw,
            "g_val": g_val,
        }
        return out, cache

    def forward(self, hidden_states: Any, input_ids: Any, *, pass_idx: int = 0) -> Any:
        out, _ = self.forward_with_cache(hidden_states, input_ids, pass_idx=pass_idx)
        return out

    def backward(self, grad_out: Any, cache: dict[str, Any]) -> dict[str, Any]:
        """Exact analytical gradients w.r.t. `hidden_states`, `gate`, `norm_weight`, `out_proj`, and `table`."""
        dy = np.asarray(grad_out, dtype=np.float64)
        p_idx = cache["pass_idx"]
        g_val = cache["g_val"]
        sech2 = 1.0 - g_val * g_val

        grad_gate = np.zeros_like(self.gate)
        grad_gate[p_idx, 0] = float(np.sum(dy * cache["normed"]) * sech2)

        d_normed = dy * g_val
        grad_norm_weight = np.sum(d_normed * cache["unit"], axis=(0, 1))

        d_unit = d_normed * self.norm_weight
        rms = cache["rms"]
        unit = cache["unit"]
        dot_mean = np.mean(d_unit * unit, axis=-1, keepdims=True)
        d_proj = (d_unit - unit * dot_mean) / rms

        sym_concat = cache["sym_concat"]
        grad_out_proj = np.einsum("btd,bte->de", d_proj, sym_concat)
        d_sym = d_proj @ self.out_proj  # (B, T, H * head_dim)
        d_emb = d_sym.reshape(dy.shape[0], dy.shape[1], self.num_heads, self.head_dim)
        d_emb = d_emb * cache["v_mask"][..., None]

        grad_table = np.zeros_like(self.table)
        np.add.at(grad_table, cache["b_ids"], d_emb)

        return {
            "grad_hidden": dy.copy(),
            "grad_gate": grad_gate,
            "grad_norm_weight": grad_norm_weight,
            "grad_out_proj": grad_out_proj,
            "grad_table": grad_table,
        }


# ---------------------------------------------------------------------------
# Symbolic Residual Memory: PyTorch `SymbolicResidualLayer` (Optional when `torch` is Installed)
# ---------------------------------------------------------------------------

if torch is not None and nn is not None:

    def compute_ngram_hashes_torch(
        input_ids: "torch.Tensor",
        *,
        num_heads: int = 4,
        head_buckets: int = 16_384,
        ngram_orders: Sequence[int] = (2, 3, 4),
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        """Vectorized, overflow-free (`mod 2^31 - 1`), bit-exact multi-head causal N-gram hashes.

        Bit-identical to `compute_ngram_hashes_python` on CPU/CUDA/ROCm.
        Returns `(bucket_ids: LongTensor[B, T, H], valid_mask: FloatTensor[B, T, H])`.
        """
        if head_buckets < 2:
            raise ValueError("head_buckets must be >= 2")
        if input_ids.ndim != 2:
            raise ValueError(f"Expected input_ids of shape (B, T), got {tuple(input_ids.shape)}")

        head_orders = resolve_head_orders(num_heads, ngram_orders)
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        mod_buckets = head_buckets - 1

        ids_mod = torch.remainder(input_ids.to(torch.int64), _HASH_PRIME_31)
        pos_idx = torch.arange(seq_len, device=device, dtype=torch.int64)

        all_ids: list[torch.Tensor] = []
        all_masks: list[torch.Tensor] = []

        for h_idx, order in enumerate(head_orders):
            offset = h_idx * head_buckets
            mult = _HEAD_MULTS[h_idx]
            salt = _HEAD_SALTS[h_idx]
            acc = torch.full((bsz, seq_len), salt, device=device, dtype=torch.int64)
            for lag in range(order - 1, -1, -1):
                if lag == 0:
                    shifted = ids_mod
                elif lag < seq_len:
                    pad = torch.zeros((bsz, lag), device=device, dtype=torch.int64)
                    shifted = torch.cat([pad, ids_mod[:, :-lag]], dim=1)
                else:
                    shifted = torch.zeros((bsz, seq_len), device=device, dtype=torch.int64)
                acc = torch.remainder((torch.bitwise_xor(acc, shifted) * mult + salt), _HASH_PRIME_31)

            valid_1d = pos_idx >= (order - 1)
            valid = valid_1d.unsqueeze(0).expand(bsz, seq_len)
            buckets = torch.where(valid, 1 + torch.remainder(acc, mod_buckets), torch.zeros_like(acc))
            all_ids.append(buckets + offset)
            all_masks.append(valid.to(torch.float32))

        return torch.stack(all_ids, dim=-1), torch.stack(all_masks, dim=-1)


    class SymbolicResidualLayer(nn.Module):
        """Zero-initialized gated hashed-N-gram symbolic memory residual layer.

        Ready to insert at Inkling-2-Mini's loop entry (`blk.6`) and/or loop exit (`blk.17`):
            h <- h + tanh(gate[pass_idx]) * [sigmoid(W_g h)] * RMSNorm(W_out * E_sym[hash(suffix)])

        Guarantees:
          1. **Exact step-0 identity:** `gate` is initialized to exact zeros -> `output == hidden_states`
             to 0.0 machine precision in FP32, FP16, and BF16 (base weights are never perturbed at init).
          2. **Immediate non-zero escape gradient:** `table` and `out_proj` are non-zero initialized so
             `dL/d(gate) = <dL/dout, normed> != 0` on backward #1, and `table.weight` / `out_proj.weight`
             receive non-zero gradients from step 2 onward with zero dead-saddle pathology.
          3. **Strict token causality:** position `t` hashes ONLY `input_ids[:, t - n + 1 : t + 1]`.
          4. **Optional Abacus `match_len` sidecar (`0..4`)** & **loop-pass-aware gates (`num_passes=3`)**.
        """

        def __init__(
            self,
            d_model: int = INKLING_HIDDEN_SIZE,
            *,
            num_heads: int = 4,
            head_buckets: int = 16_384,
            head_dim: int = 64,
            ngram_orders: Sequence[int] = (2, 3, 4),
            num_passes: int = 1,
            context_gated: bool = False,
            use_match_len_sidecar: bool = False,
            eps: float = 1e-6,
        ) -> None:
            super().__init__()
            self.d_model = int(d_model)
            self.num_heads = int(num_heads)
            self.head_buckets = int(head_buckets)
            self.head_dim = int(head_dim)
            self.head_orders = resolve_head_orders(self.num_heads, ngram_orders)
            self.num_passes = int(max(num_passes, 1))
            self.context_gated = bool(context_gated)
            self.use_match_len_sidecar = bool(use_match_len_sidecar)
            self.eps = float(eps)

            self.embed_dim = self.num_heads * self.head_dim
            self.table = nn.Embedding(self.num_heads * self.head_buckets, self.head_dim)
            nn.init.normal_(self.table.weight, mean=0.0, std=0.02)

            proj_in = self.embed_dim
            if self.use_match_len_sidecar:
                self.match_len_embed = nn.Embedding(5, self.head_dim)
                nn.init.normal_(self.match_len_embed.weight, mean=0.0, std=0.02)
                proj_in += self.head_dim
            else:
                self.match_len_embed = None

            self.out_proj = nn.Linear(proj_in, self.d_model, bias=False)
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(proj_in)))

            self.norm_weight = nn.Parameter(torch.ones(self.d_model))
            self.gate = nn.Parameter(torch.zeros(self.num_passes, 1))

            if self.context_gated:
                self.ctx_gate_proj = nn.Linear(self.d_model, 1, bias=True)
                nn.init.zeros_(self.ctx_gate_proj.weight)
                nn.init.zeros_(self.ctx_gate_proj.bias)
            else:
                self.ctx_gate_proj = None

        def _rms_norm(self, x: "torch.Tensor") -> "torch.Tensor":
            x_f = x.float()
            rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            out = (x_f * rms) * self.norm_weight.float()
            return out.to(x.dtype)

        def forward(
            self,
            hidden_states: "torch.Tensor",
            input_ids: "torch.Tensor",
            *,
            pass_idx: int = 0,
            match_len: "torch.Tensor | None" = None,
            precomputed_hashes: "tuple[torch.Tensor, torch.Tensor] | None" = None,
        ) -> "torch.Tensor":
            if hidden_states.ndim != 3:
                raise ValueError(f"Expected hidden_states (B, T, D), got {tuple(hidden_states.shape)}")
            bsz, seq_len, d_in = hidden_states.shape
            if d_in != self.d_model:
                raise ValueError(f"Expected hidden_states last dim {self.d_model}, got {d_in}")

            if precomputed_hashes is not None:
                bucket_ids, valid_mask = precomputed_hashes
            else:
                if input_ids.shape[0] != bsz or input_ids.shape[1] < seq_len:
                    raise ValueError(
                        f"input_ids shape {tuple(input_ids.shape)} incompatible with hidden_states {(bsz, seq_len, d_in)}"
                    )
                bucket_ids, valid_mask = compute_ngram_hashes_torch(
                    input_ids,
                    num_heads=self.num_heads,
                    head_buckets=self.head_buckets,
                    ngram_orders=self.head_orders,
                )
            # Support KV-cache incremental decode where input_ids carries trailing suffix context (T_ctx >= seq_len)
            if bucket_ids.shape[1] > seq_len:
                bucket_ids = bucket_ids[:, -seq_len:, :]
                valid_mask = valid_mask[:, -seq_len:, :]

            emb = self.table(bucket_ids)  # (B, T, H, head_dim)
            emb = emb * valid_mask.to(emb.dtype).unsqueeze(-1)
            sym_flat = emb.reshape(bsz, seq_len, self.embed_dim)

            if self.match_len_embed is not None:
                if match_len is not None:
                    ml_clamped = torch.clamp(match_len.to(torch.int64), 0, 4)
                    ml_emb = self.match_len_embed(ml_clamped).to(sym_flat.dtype)
                else:
                    ml_emb = torch.zeros(
                        (bsz, seq_len, self.head_dim), device=sym_flat.device, dtype=sym_flat.dtype
                    )
                sym_flat = torch.cat([sym_flat, ml_emb], dim=-1)

            projected = self.out_proj(sym_flat.to(self.out_proj.weight.dtype))
            normed = self._rms_norm(projected).to(hidden_states.dtype)

            p_idx = int(pass_idx) % self.num_passes
            g = torch.tanh(self.gate[p_idx]).to(hidden_states.dtype)
            if self.ctx_gate_proj is not None:
                ctx_g = torch.sigmoid(self.ctx_gate_proj(hidden_states.to(self.ctx_gate_proj.weight.dtype)))
                delta = g * ctx_g.to(hidden_states.dtype) * normed
            else:
                delta = g * normed

            return hidden_states + delta

        def budget_summary(self, *, num_layers: int = 1, offload_table_to_cpu: bool = False) -> dict[str, Any]:
            return estimate_symbolic_residual_budget(
                d_model=self.d_model,
                num_heads=self.num_heads,
                head_buckets=self.head_buckets,
                head_dim=self.head_dim,
                num_layers=num_layers,
                num_passes=self.num_passes,
                context_gated=self.context_gated,
                use_match_len_sidecar=self.use_match_len_sidecar,
                offload_table_to_cpu=offload_table_to_cpu,
            )


    class SymbolicResidualHookHandle:
        """Forward-hook bridge attaching a `SymbolicResidualLayer` onto any Transformer block.

        Call `set_input_ids(input_ids)` once per forward pass; for Inkling's 3-pass looped core
        the internal `pass_idx` automatically advances `0 -> 1 -> 2` across looped calls to the
        hooked block, preserves exact pass identity across BOTH per-block and whole-loop
        gradient checkpointing recomputation (`use_reentrant=False` and `True`), and resets
        cleanly on each new `set_input_ids(...)`.
        """

        def __init__(self, target_module: "nn.Module", sym_layer: SymbolicResidualLayer) -> None:
            self.sym_layer = sym_layer
            self._input_ids: torch.Tensor | None = None
            self._match_len: torch.Tensor | None = None
            self._cached_hashes: tuple[torch.Tensor, torch.Tensor] | None = None
            self._pass_counter: int = 0
            self._ptr_to_pass: dict[tuple[int, int, tuple[int, ...]], int] = {}
            self._pass_sigs: list[torch.Tensor] = []
            self._handle = target_module.register_forward_hook(self._hook_fn)

        def set_input_ids(
            self,
            input_ids: "torch.Tensor",
            *,
            match_len: "torch.Tensor | None" = None,
        ) -> None:
            self._input_ids = input_ids
            self._match_len = match_len
            self._cached_hashes = compute_ngram_hashes_torch(
                input_ids,
                num_heads=self.sym_layer.num_heads,
                head_buckets=self.sym_layer.head_buckets,
                ngram_orders=self.sym_layer.head_orders,
            )
            self._pass_counter = 0
            self._ptr_to_pass.clear()
            self._pass_sigs.clear()

        @property
        def calls_seen(self) -> int:
            return self._pass_counter

        @staticmethod
        def _first_tensor(inputs: Any) -> "torch.Tensor | None":
            if isinstance(inputs, torch.Tensor):
                return inputs
            if isinstance(inputs, (tuple, list)):
                for item in inputs:
                    if isinstance(item, torch.Tensor):
                        return item
            return None

        def _resolve_pass_idx(self, inputs: Any) -> int:
            """Assign pass index during forward and recover exact pass identity on ckpt recompute."""
            n_passes = self.sym_layer.num_passes
            inp = self._first_tensor(inputs)
            if inp is None or n_passes <= 1:
                p_idx = self._pass_counter % n_passes
                self._pass_counter += 1
                return p_idx

            key = (int(inp.data_ptr()), int(inp.storage_offset()), tuple(inp.shape))
            if self._pass_counter < n_passes:
                # Forward sweep: record O(1) storage key + tiny 16-element device signature (0 sync).
                p_idx = self._pass_counter
                self._ptr_to_pass[key] = p_idx
                sig = inp.detach().reshape(-1)[:16].clone()
                self._pass_sigs.append(sig)
                self._pass_counter += 1
                return p_idx

            # Recomputation sweep (per-block reverse `2->1->0`, whole-loop `0->1->2`, or child hook):
            self._pass_counter += 1
            if key in self._ptr_to_pass:
                return self._ptr_to_pass[key]
            # Fallback when checkpoint recomputation freshly allocates an intermediate input tensor
            # (e.g. child submodule inside a checkpointed block or pass >= 1 of whole-loop ckpt):
            if self._pass_sigs:
                cur_sig = inp.detach().reshape(-1)[:16]
                best_p = 0
                best_err = math.inf
                for p_i, saved_sig in enumerate(self._pass_sigs):
                    if saved_sig.shape == cur_sig.shape and saved_sig.device == cur_sig.device:
                        err = float((cur_sig - saved_sig).abs().max().item())
                        if err < best_err:
                            best_err = err
                            best_p = p_i
                            if err == 0.0:
                                break
                if best_err <= 1e-4:
                    return best_p
            return (self._pass_counter - 1) % n_passes

        def _hook_fn(self, _module: "nn.Module", inputs: Any, output: Any) -> Any:
            if self._input_ids is None:
                return output
            p_idx = self._resolve_pass_idx(inputs)
            if isinstance(output, tuple):
                h0 = self.sym_layer(
                    output[0],
                    self._input_ids,
                    pass_idx=p_idx,
                    match_len=self._match_len,
                    precomputed_hashes=self._cached_hashes,
                )
                return (h0,) + output[1:]
            return self.sym_layer(
                output,
                self._input_ids,
                pass_idx=p_idx,
                match_len=self._match_len,
                precomputed_hashes=self._cached_hashes,
            )

        def remove(self) -> None:
            self._ptr_to_pass.clear()
            self._pass_sigs.clear()
            self._handle.remove()


    def attach_symbolic_residual_hook(
        target_module: "nn.Module",
        sym_layer: SymbolicResidualLayer,
    ) -> SymbolicResidualHookHandle:
        """Attach `sym_layer` as a non-invasive post-block residual hook on `target_module`."""
        return SymbolicResidualHookHandle(target_module, sym_layer)


# ---------------------------------------------------------------------------
# Lightweight CLI (Budget Inspection & Smoke Demo)
# ---------------------------------------------------------------------------


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SlideRule Symbolic Suffix Index, Convex Simplex Mixer & Residual Layer CLI"
    )
    parser.add_argument(
        "--budget",
        action="store_true",
        help="Print exact looped-MoE symbolic residual VRAM/RAM/FLOP budgets (Small 16K & Large 131K).",
    )
    args = parser.parse_args(argv)
    if args.budget:
        report = {
            "B_Small_1layer_gpu": estimate_symbolic_residual_budget(
                d_model=INKLING_HIDDEN_SIZE, num_heads=4, head_buckets=16_384, head_dim=64, num_layers=1
            ),
            "B_Small_2layer_gpu": estimate_symbolic_residual_budget(
                d_model=INKLING_HIDDEN_SIZE, num_heads=4, head_buckets=16_384, head_dim=64, num_layers=2
            ),
            "B_Small_2layer_cpu_offload": estimate_symbolic_residual_budget(
                d_model=INKLING_HIDDEN_SIZE, num_heads=4, head_buckets=16_384, head_dim=64, num_layers=2,
                offload_table_to_cpu=True,
            ),
            "B_Large_1layer_gpu": estimate_symbolic_residual_budget(
                d_model=INKLING_HIDDEN_SIZE, num_heads=4, head_buckets=131_072, head_dim=64, num_layers=1
            ),
            "B_Large_1layer_cpu_offload": estimate_symbolic_residual_budget(
                d_model=INKLING_HIDDEN_SIZE, num_heads=4, head_buckets=131_072, head_dim=64, num_layers=1,
                offload_table_to_cpu=True,
            ),
        }
        print(json.dumps(report, indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
