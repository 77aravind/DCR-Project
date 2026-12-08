"""Stage 10 — Dynamic query-aware context compression.

Architecture Position
---------------------
Stage 9 (DSPy Context Optimization) -> Stage 10 (Compression) -> Stage 12 (LLM Generation)

What this stage does
--------------------
Takes the (possibly DSPy-optimised) context string and compresses it further to fit
within a configurable token budget, using one of several query-aware strategies:

  query_aware_sentence  (default)
      Score every sentence by term-overlap with the query, keep the top-scoring
      sentences that together stay under the budget. Deterministic, zero LLM calls.

  top_k_sentences
      Keep the first *k* sentences regardless of query relevance; a cheap baseline
      that is deliberately worse than query_aware_sentence so the two can be compared.

  truncate
      Hard-truncate to the budget at the token boundary. Exactly what a naive RAG
      pipeline does with an oversized context. Kept as a scientific control.

Design rules (identical to Stage 9)
--------------------------------------
1. No fabricated metrics: token counts come exclusively from ``ingestion.tokenizer_utils``
   (tiktoken), and latency from ``time.perf_counter``.
2. Graceful degradation: if compression would produce an empty string (pathological
   input), the module falls back to a truncated version of the original with an
   explicit ``degraded_reason``.
3. Bounded execution: all loops are O(n_sentences) with no network calls.
4. Dependency injection: ``encoding_name`` is configurable for offline testing.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config.settings import Settings, get_settings
from ingestion.tokenizer_utils import count_tokens, encode, decode

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sentence splitter
# ---------------------------------------------------------------------------
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|(?<=\n)\s*")


def _split_sentences(text: str) -> List[str]:
    """Split *text* into sentences, filtering empty strings."""
    parts = _SENTENCE_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def _query_term_set(query: str) -> set:
    """Lower-cased, de-stopworded unigrams from the query."""
    STOPWORDS = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "to", "of", "in", "on",
        "at", "by", "for", "with", "from", "and", "or", "but", "not", "no",
        "how", "what", "when", "where", "why", "which", "who", "that", "this",
        "these", "those", "it", "its", "about", "also",
    }
    tokens = re.findall(r"\b[a-z]{2,}\b", query.lower())
    return {t for t in tokens if t not in STOPWORDS} or set(tokens)


def _sentence_score(sentence: str, query_terms: set) -> float:
    """Fraction of query terms that appear in the sentence (case-insensitive)."""
    if not query_terms:
        return 1.0
    sentence_lower = sentence.lower()
    hits = sum(1 for t in query_terms if t in sentence_lower)
    return hits / len(query_terms)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------
@dataclass
class CompressionResult:
    """Complete, measurement-honest result of Stage 10 compression."""

    query: str
    original_text: str = ""
    compressed_text: str = ""
    strategy: str = ""
    token_budget: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    compression_applied: bool = True
    degraded_reason: Optional[str] = None
    sentences_considered: int = 0
    sentences_kept: int = 0
    latency_ms: float = 0.0

    @property
    def is_empty(self) -> bool:
        return not self.compressed_text.strip()

    @property
    def token_reduction_tokens(self) -> int:
        return max(0, self.input_tokens - self.output_tokens)

    @property
    def token_reduction_ratio(self) -> Optional[float]:
        if self.input_tokens <= 0:
            return None
        return (self.input_tokens - self.output_tokens) / float(self.input_tokens)

    @property
    def compression_ratio(self) -> Optional[float]:
        """output / input  (1.0 = no compression, 0.0 = everything removed)."""
        if self.input_tokens <= 0:
            return None
        return self.output_tokens / float(self.input_tokens)

    def stats(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "token_budget": self.token_budget,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "token_reduction_tokens": self.token_reduction_tokens,
            "token_reduction_ratio": (
                round(self.token_reduction_ratio, 4)
                if self.token_reduction_ratio is not None
                else "N/A"
            ),
            "compression_ratio": (
                round(self.compression_ratio, 4)
                if self.compression_ratio is not None
                else "N/A"
            ),
            "compression_applied": self.compression_applied,
            "degraded_reason": self.degraded_reason or "N/A",
            "sentences_considered": self.sentences_considered,
            "sentences_kept": self.sentences_kept,
            "latency_ms": round(self.latency_ms, 1),
        }


# ---------------------------------------------------------------------------
# Compressor
# ---------------------------------------------------------------------------
class DynamicContextCompressor:
    """Stage 10: query-aware compression of a context string to a token budget.

    Parameters
    ----------
    settings:
        Loaded once and re-used; all tunable parameters come from here.
    strategy:
        One of ``"query_aware_sentence"``, ``"top_k_sentences"``, ``"truncate"``.
        Overrides ``settings.optimization.compression_strategy`` when set.
    token_budget:
        Maximum tokens the output may contain.
        Overrides ``settings.optimization.context_token_budget`` when set.
    target_ratio:
        Alternative to an absolute budget: compress to this fraction of the input.
        Ignored when *token_budget* > 0.
    sentence_keep_threshold:
        A sentence is eligible only if its query-relevance score >= this value.
        0.0 = keep all sentences (ranked only), 1.0 = exact match required.
    enabled:
        When ``False`` the compressor passes the input through unchanged.
    encoding_name:
        tiktoken encoding; must match every other stage's choice.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        strategy: Optional[str] = None,
        token_budget: Optional[int] = None,
        target_ratio: Optional[float] = None,
        sentence_keep_threshold: Optional[float] = None,
        enabled: Optional[bool] = None,
        encoding_name: Optional[str] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.enabled = (
            enabled if enabled is not None
            else self.settings.optimization.compression_enabled
        )
        self.strategy = strategy or self.settings.optimization.compression_strategy
        self._abs_budget = (
            token_budget if token_budget is not None
            else self.settings.optimization.context_token_budget
        )
        self._target_ratio = (
            target_ratio if target_ratio is not None
            else self.settings.optimization.compression_target_ratio
        )
        self.sentence_keep_threshold = float(
            sentence_keep_threshold if sentence_keep_threshold is not None
            else self.settings.optimization.sentence_keep_threshold
        )
        self.encoding_name = encoding_name or self.settings.llm.tokenizer_encoding

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def compress(
        self,
        query: str,
        context: str,
        token_budget: Optional[int] = None,
    ) -> CompressionResult:
        """Compress *context* to fit within the token budget for *query*.

        Parameters
        ----------
        query:
            The user's research question — used by the query-aware strategies.
        context:
            The (possibly DSPy-optimised) context text to compress.
        token_budget:
            Per-call override of the instance budget.

        Returns
        -------
        CompressionResult
        """
        started = time.perf_counter()
        budget = token_budget if token_budget is not None else self._effective_budget(context)

        result = CompressionResult(
            query=query,
            original_text=context,
            strategy=self.strategy,
            token_budget=budget,
        )
        result.input_tokens = count_tokens(context, self.encoding_name)

        # --- disabled check -----------------------------------------------
        if not self.enabled:
            result.compression_applied = False
            result.degraded_reason = "Compression disabled (COMPRESSION_ENABLED=false)"
            result.compressed_text = context
            result.output_tokens = result.input_tokens
            result.latency_ms = (time.perf_counter() - started) * 1000.0
            return result

        # --- empty input --------------------------------------------------
        if not context or not context.strip():
            result.compression_applied = False
            result.degraded_reason = "Empty context — compression not attempted"
            result.compressed_text = context
            result.output_tokens = 0
            result.latency_ms = (time.perf_counter() - started) * 1000.0
            return result

        # --- already within budget ----------------------------------------
        if result.input_tokens <= budget:
            result.compression_applied = False
            result.degraded_reason = (
                f"Already within budget ({result.input_tokens} <= {budget} tokens)"
            )
            result.compressed_text = context
            result.output_tokens = result.input_tokens
            result.latency_ms = (time.perf_counter() - started) * 1000.0
            return result

        # --- dispatch to strategy -----------------------------------------
        try:
            compressed = self._apply_strategy(query, context, budget, result)
        except Exception as exc:
            LOGGER.warning(
                "Compression strategy %r failed (%s: %s); falling back to truncate",
                self.strategy, type(exc).__name__, exc,
            )
            compressed = self._truncate(context, budget)
            result.degraded_reason = f"Strategy failed ({type(exc).__name__}); truncated instead"

        # --- fallback: ensure output is not empty -------------------------
        if not compressed or not compressed.strip():
            compressed = self._truncate(context, budget)
            result.degraded_reason = (
                (result.degraded_reason or "") + "; output was empty, truncated"
            )

        result.compressed_text = compressed
        result.output_tokens = count_tokens(compressed, self.encoding_name)
        result.latency_ms = (time.perf_counter() - started) * 1000.0
        return result

    # ------------------------------------------------------------------ #
    # Strategies
    # ------------------------------------------------------------------ #
    def _apply_strategy(
        self,
        query: str,
        context: str,
        budget: int,
        result: CompressionResult,
    ) -> str:
        if self.strategy == "truncate":
            result.compression_applied = True
            return self._truncate(context, budget)
        if self.strategy == "top_k_sentences":
            return self._top_k_sentences(context, budget, result)
        # default: query_aware_sentence
        return self._query_aware_sentence(query, context, budget, result)

    def _query_aware_sentence(
        self,
        query: str,
        context: str,
        budget: int,
        result: CompressionResult,
    ) -> str:
        """Score sentences by query-term overlap; greedily keep highest-scoring
        ones that together fit within the budget. Preserve reading order in output."""
        sentences = _split_sentences(context)
        query_terms = _query_term_set(query)
        result.sentences_considered = len(sentences)

        scored: List[tuple] = []
        for idx, sent in enumerate(sentences):
            score = _sentence_score(sent, query_terms)
            if score >= self.sentence_keep_threshold:
                scored.append((score, idx, sent))

        # Sort by score descending, then by original position ascending (stable)
        scored.sort(key=lambda x: (-x[0], x[1]))

        kept_indices: set = set()
        budget_remaining = budget
        for _score, idx, sent in scored:
            tok = count_tokens(sent, self.encoding_name)
            if tok <= budget_remaining:
                kept_indices.add(idx)
                budget_remaining -= tok
            if budget_remaining <= 0:
                break

        if not kept_indices:
            LOGGER.debug(
                "No sentence passed threshold %.2f; falling back to top_k_sentences",
                self.sentence_keep_threshold,
            )
            return self._top_k_sentences(context, budget, result)

        result.compression_applied = True
        result.sentences_kept = len(kept_indices)
        kept = [sentences[i] for i in sorted(kept_indices)]
        return " ".join(kept)

    def _top_k_sentences(
        self,
        context: str,
        budget: int,
        result: CompressionResult,
    ) -> str:
        """Keep the first sentences that fit within budget (no query scoring)."""
        sentences = _split_sentences(context)
        result.sentences_considered = len(sentences)
        kept: List[str] = []
        budget_remaining = budget
        for sent in sentences:
            tok = count_tokens(sent, self.encoding_name)
            if tok <= budget_remaining:
                kept.append(sent)
                budget_remaining -= tok
            if budget_remaining <= 0:
                break

        result.compression_applied = True
        result.sentences_kept = len(kept)
        return " ".join(kept) if kept else self._truncate(context, budget)

    def _truncate(self, context: str, budget: int) -> str:
        """Hard-truncate at the tiktoken boundary — naive RAG baseline behaviour."""
        tokens = encode(context, self.encoding_name)
        if len(tokens) <= budget:
            return context
        truncated = decode(tokens[:budget], self.encoding_name)
        return truncated if truncated else context[: budget * 4]  # char fallback

    # ------------------------------------------------------------------ #
    # Budget calculation
    # ------------------------------------------------------------------ #
    def _effective_budget(self, context: str) -> int:
        """Return the absolute token budget, computing it from target_ratio if needed."""
        if self._abs_budget and self._abs_budget > 0:
            return self._abs_budget
        input_tok = count_tokens(context, self.encoding_name)
        return max(1, int(input_tok * self._target_ratio))

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def describe(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "strategy": self.strategy,
            "token_budget": self._abs_budget,
            "target_ratio": self._target_ratio,
            "sentence_keep_threshold": self.sentence_keep_threshold,
            "encoding": self.encoding_name,
        }
