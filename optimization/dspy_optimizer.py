"""Stage 9 — DSPy programmatic context optimization.

Architecture Position
---------------------
Stage 8 (Cross-Encoder Re-ranking) -> Stage 9 (DSPy Context Optimization) -> Stage 10 (Compression) -> Stage 12 (LLM Generation)

Technology Note & Design Rationale
-----------------------------------
Section 12 of the project spec requires DSPy to have an actual functional role,
rather than existing merely as an architectural ornament.

In this pipeline, DSPy performs programmatic, query-focused context restructuring:
1. It takes the top-k re-ranked chunks from Stage 8 (CrossEncoderReranker hits).
2. It restructures and filters that context into a concise, query-targeted format
   strictly grounded in the retrieved chunks.
3. It preserves chunk provenance (e.g. [Chunk 1], [Chunk 2]) so citations remain
   traceable for downstream stages and RAGAS evaluation.
4. It operates under a strict anti-hallucination constraint: no external facts may
   be introduced, because downstream Stage 10 (Compression) and Stage 12 (Generation)
   depend on ground-truth fidelity.

Conventions & Research Integrity
--------------------------------
1. No fabricated metrics: input tokens, output tokens, token reduction, and latency
   are strictly measured via `count_tokens` (tiktoken / encoding) and `perf_counter`.
   If optimization is skipped or fails, metrics report honest measurements or "N/A".
2. Dependency injection: the LM / predictor can be injected for 100% offline,
   deterministic testing (via FakeDSPyLM or custom predictor).
3. Graceful degradation: if API calls fail (missing key, 429 rate limit, timeout,
   malformed output), the module falls back to passthrough with an explicit
   `degraded_reason` recorded without crashing the application.
4. Bounded timeouts: request timeouts are explicitly passed to prevent indefinite hangs.
5. Lazy initialization: no API or model connection occurs at module import or constructor time.
"""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence

import numpy as np
import dspy

from config.settings import Settings, get_settings
from ingestion.tokenizer_utils import count_tokens

LOGGER = logging.getLogger(__name__)

CHUNK_REF_RE = re.compile(r"\[Chunk\s+(\d+)\]", re.IGNORECASE)


class LMCallable(Protocol):
    """Protocol for an injectable Language Model in DSPy."""

    def __call__(self, prompt: Optional[str] = None, messages: Optional[List[Dict[str, str]]] = None, **kwargs: Any) -> Any:
        ...


class QueryContextOptimization(dspy.Signature):
    """Restructure, filter, and organize retrieved context chunks into a clean, query-focused representation.

    Rules:
    1. Extract and synthesize only facts directly stated in the input chunks that answer or relate to the query.
    2. Strictly eliminate conversational filler, redundant phrasing, and irrelevant background tangents.
    3. Retain chunk source citations (e.g. [Chunk 1], [Chunk 2]) for provenance.
    4. DO NOT invent, assume, or extrapolate any facts outside the provided chunks.
    """

    query: str = dspy.InputField(desc="The user research question")
    retrieved_chunks: str = dspy.InputField(desc="Numbered and ranked context chunks from the retrieval/re-ranking stage")
    optimized_context: str = dspy.OutputField(desc="Structured, query-focused context grounded strictly in the retrieved chunks with provenance citations")


@dataclass
class OptimizedHit:
    """One chunk's representation within the optimized context."""

    chunk_id: str
    original_rank: int
    source_title: str
    text: str
    token_count: int
    retained_in_output: bool = True

    def as_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "original_rank": self.original_rank,
            "source_title": self.source_title,
            "token_count": self.token_count,
            "retained_in_output": self.retained_in_output,
        }


@dataclass
class DSPyOptimizationResult:
    """Complete result and provenance of Stage 9 context optimization."""

    query: str
    raw_context: str = ""
    optimized_context: str = ""
    hits: List[OptimizedHit] = field(default_factory=list)
    input_chunks: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    optimization_applied: bool = True
    degraded_reason: Optional[str] = None
    model: str = ""
    provider: str = ""
    latency_ms: Dict[str, float] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.optimized_context.strip()

    @property
    def token_reduction_tokens(self) -> int:
        return max(0, self.input_tokens - self.output_tokens)

    @property
    def token_reduction_ratio(self) -> Optional[float]:
        if self.input_tokens <= 0:
            return None
        return (self.input_tokens - self.output_tokens) / float(self.input_tokens)

    @property
    def chunks_referenced(self) -> List[int]:
        """Indices of chunks cited in the optimized output."""
        matches = CHUNK_REF_RE.findall(self.optimized_context)
        return sorted(list({int(m) for m in matches}))

    def stats(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "provider": self.provider,
            "input_chunks": self.input_chunks,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "token_reduction_tokens": self.token_reduction_tokens,
            "token_reduction_ratio": (
                round(self.token_reduction_ratio, 4) if self.token_reduction_ratio is not None else "N/A"
            ),
            "optimization_applied": self.optimization_applied,
            "degraded_reason": self.degraded_reason or "N/A",
            "chunks_cited": len(self.chunks_referenced),
            "latency_ms": {k: round(v, 1) for k, v in self.latency_ms.items()},
        }


def _extract_chunk_fields(chunk: Any, index: int) -> Dict[str, Any]:
    """Tolerantly extract standard fields from HybridHit, RerankedHit, dict, or object."""
    if isinstance(chunk, Mapping):
        text = chunk.get("text") or chunk.get("document") or ""
        meta = chunk.get("metadata") or {}
        chunk_id = chunk.get("chunk_id") or chunk.get("id") or f"chunk_{index}"
        rank = chunk.get("new_rank") or chunk.get("rank") or index
    else:
        text = getattr(chunk, "text", "") or ""
        meta = getattr(chunk, "metadata", {}) or {}
        chunk_id = getattr(chunk, "chunk_id", "") or getattr(chunk, "id", f"chunk_{index}")
        rank = getattr(chunk, "new_rank", getattr(chunk, "rank", index))

    source_title = meta.get("source_title", "Unknown Source") if isinstance(meta, Mapping) else "Unknown Source"
    return {
        "chunk_id": str(chunk_id),
        "text": text,
        "source_title": source_title,
        "rank": int(rank) if isinstance(rank, int) else index,
        "metadata": dict(meta) if isinstance(meta, Mapping) else {},
    }


def format_context_for_prompt(chunks: Sequence[Dict[str, Any]]) -> str:
    """Format candidate chunks with numbered headers for DSPy input."""
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(
            f"[Chunk {i}] (Source: {c['source_title']}, Rank: {c['rank']})\n{c['text'].strip()}"
        )
    return "\n\n".join(blocks)


class DSPyContextOptimizer:
    """Stage 9 optimizer: programmatically refines retrieved/re-ranked context for the query."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        lm: Optional[Any] = None,
        predictor: Optional[Any] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout_s: Optional[float] = None,
        enabled: Optional[bool] = None,
        encoding_name: Optional[str] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.enabled = (
            enabled
            if enabled is not None
            else getattr(self.settings.optimization, "dspy_enabled", True)
        )
        self.provider = (
            provider
            or getattr(self.settings.llm, "provider", "openai")
        )
        self.model = (
            model
            or getattr(self.settings.optimization, "dspy_model", None)
            or getattr(self.settings.llm, "model", "gpt-4o-mini")
        )
        self.base_url = (
            base_url
            if base_url is not None
            else getattr(self.settings.llm, "base_url", None)
        )
        self._api_key = api_key  # if None, read dynamically from settings.llm.api_key
        self.max_tokens = int(
            max_tokens
            if max_tokens is not None
            else getattr(self.settings.optimization, "dspy_max_tokens", 800)
        )
        self.temperature = float(
            temperature
            if temperature is not None
            else getattr(self.settings.optimization, "dspy_temperature", 0.0)
        )
        self.timeout_s = float(
            timeout_s
            if timeout_s is not None
            else getattr(self.settings.optimization, "dspy_timeout_s", 30.0)
        )
        self.encoding_name = (
            encoding_name
            or getattr(self.settings.llm, "tokenizer_encoding", "o200k_base")
        )

        self._injected_lm = lm
        self._injected_predictor = predictor
        self._predictor = predictor or dspy.Predict(QueryContextOptimization)
        self._lm_instance: Optional[Any] = lm

    @property
    def api_key(self) -> Optional[str]:
        """Lazily fetch the API key so it is never hardcoded."""
        return self._api_key if self._api_key is not None else self.settings.llm.api_key

    def _get_lm(self) -> Any:
        """Lazily initialize the DSPy LM instance."""
        if self._injected_lm is not None:
            return self._injected_lm
        if self._lm_instance is not None:
            return self._lm_instance

        key = self.api_key
        if not key:
            raise ValueError(
                "No LLM API key configured. Set LLM_API_KEY in .env or environment variables."
            )

        # DSPy / LiteLLM model string format
        # Prefix with provider unless already prefixed
        model_name = self.model
        if not model_name.startswith(f"{self.provider}/"):
            model_name = f"{self.provider}/{model_name}"

        LOGGER.info(
            "Initializing DSPy LM with model=%s, provider=%s, base_url=%s, timeout=%.1fs",
            model_name, self.provider, self.base_url, self.timeout_s
        )

        kwargs: Dict[str, Any] = {
            "api_key": key,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout_s,
        }
        if self.base_url:
            kwargs["api_base"] = self.base_url

        self._lm_instance = dspy.LM(model_name, **kwargs)
        return self._lm_instance

    def optimize(
        self,
        query: str,
        candidates: Sequence[Any],
    ) -> DSPyOptimizationResult:
        """Optimize and restructure retrieved candidates for the given query.

        Parameters
        ----------
        query:
            The user query to focus the context against.
        candidates:
            List of chunks (e.g. from RerankResult.hits or HybridResult.hits).

        Returns
        -------
        DSPyOptimizationResult
            Contains the optimized text, token metrics, latency, and degradation info.
        """
        started = time.perf_counter()
        result = DSPyOptimizationResult(
            query=query,
            model=self.model,
            provider=self.provider,
            input_chunks=len(candidates),
        )

        # 1. Disabled check
        if not self.enabled:
            result.optimization_applied = False
            result.degraded_reason = "DSPy optimization disabled (DSPY_ENABLED=false)"
            return self._passthrough(query, candidates, result, started)

        # 2. Empty query check
        if not query or not query.strip():
            result.optimization_applied = False
            result.degraded_reason = "Empty query — context optimization was not attempted"
            return self._passthrough(query, candidates, result, started)

        # 3. Empty candidates check
        if not candidates:
            result.latency_ms["total"] = (time.perf_counter() - started) * 1000.0
            return result

        # 4. Extract and format candidates
        extracted = [_extract_chunk_fields(c, idx) for idx, c in enumerate(candidates, start=1)]
        valid_chunks = [c for c in extracted if c["text"].strip()]
        if not valid_chunks:
            result.optimization_applied = False
            result.degraded_reason = "No candidate carried non-empty text"
            return self._passthrough(query, candidates, result, started)

        formatted_input = format_context_for_prompt(valid_chunks)
        result.raw_context = formatted_input
        result.input_tokens = count_tokens(formatted_input, self.encoding_name)

        # Build initial hit list
        result.hits = [
            OptimizedHit(
                chunk_id=c["chunk_id"],
                original_rank=c["rank"],
                source_title=c["source_title"],
                text=c["text"],
                token_count=count_tokens(c["text"], self.encoding_name),
                retained_in_output=True,
            )
            for c in valid_chunks
        ]

        # 5. Execute DSPy Call with bounded timeout and honest error handling
        try:
            call_start = time.perf_counter()
            if self._injected_predictor is not None:
                prediction = self._injected_predictor(query=query, retrieved_chunks=formatted_input)
            else:
                lm = self._get_lm()
                with dspy.context(lm=lm):
                    prediction = self._predictor(query=query, retrieved_chunks=formatted_input)
            result.latency_ms["dspy_call"] = (time.perf_counter() - call_start) * 1000.0

            opt_text = getattr(prediction, "optimized_context", None)
            if not opt_text or not isinstance(opt_text, str) or not opt_text.strip():
                result.optimization_applied = False
                result.degraded_reason = "DSPy returned empty or unparseable optimized_context"
                return self._passthrough(query, candidates, result, started)

            result.optimized_context = opt_text.strip()
            result.output_tokens = count_tokens(result.optimized_context, self.encoding_name)
            result.optimization_applied = True

            # Mark retained status based on chunk references if citations are present
            cited = result.chunks_referenced
            if cited:
                for idx, hit in enumerate(result.hits, start=1):
                    hit.retained_in_output = idx in cited

        except Exception as exc:
            # Covers authentication error, 429 rate limit, network timeout, DSPy parse errors
            LOGGER.warning("DSPy optimization failed (%s: %s); degrading to passthrough", type(exc).__name__, exc)
            result.optimization_applied = False
            result.degraded_reason = f"{type(exc).__name__}: {exc}"
            return self._passthrough(query, candidates, result, started)

        result.latency_ms["total"] = (time.perf_counter() - started) * 1000.0
        return result

    def _passthrough(
        self,
        query: str,
        candidates: Sequence[Any],
        result: DSPyOptimizationResult,
        started: float,
    ) -> DSPyOptimizationResult:
        """Degraded path: concatenate raw chunks without modification."""
        extracted = [_extract_chunk_fields(c, idx) for idx, c in enumerate(candidates, start=1)]
        formatted = format_context_for_prompt(extracted)
        tok_count = count_tokens(formatted, self.encoding_name)

        result.raw_context = formatted
        result.optimized_context = formatted
        result.input_tokens = tok_count
        result.output_tokens = tok_count
        result.hits = [
            OptimizedHit(
                chunk_id=c["chunk_id"],
                original_rank=c["rank"],
                source_title=c["source_title"],
                text=c["text"],
                token_count=count_tokens(c["text"], self.encoding_name),
                retained_in_output=True,
            )
            for c in extracted
        ]
        result.latency_ms["total"] = (time.perf_counter() - started) * 1000.0
        return result

    def describe(self) -> Dict[str, Any]:
        """Introspection dictionary for dashboard display."""
        return {
            "enabled": self.enabled,
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url or "provider default",
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "timeout_s": self.timeout_s,
            "has_api_key": self.api_key is not None,
        }
