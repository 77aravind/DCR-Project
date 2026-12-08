"""Stage 8 - re-ranking of Stage 7's hybrid candidates.

Technology note (read this before assuming "ColBERT" from the file structure)
-------------------------------------------------------------------------
Section 11 of the original spec named RAGatouille + ColBERT. That is not used
here. `pip install ragatouille` on native Windows fails for every released
version: all of them depend on `voyager` (Spotify's ANN library), which ships
no Windows wheel at all - pip's resolver confirmed "no matching distributions
available" after checking every version back to 0.0.7. This is a packaging
dead end, not a version-pinning problem solvable by a different constraint.

Cross-Encoder re-ranking (also `sentence-transformers`, already installed and
working in this project) fills the identical architectural slot: it receives
Stage 7's candidate chunks, scores query-chunk relevance, and returns a new
ranking with the original rank/score preserved alongside it - exactly what
Section 11 asks a re-ranker to do. A cross-encoder is a legitimate, commonly
used substitute for ColBERT in production RAG systems specifically because it
needs no separate index structure and no compiled ANN dependency - the same
property that makes it deployable here. For the project write-up: "ColBERT/
RAGatouille was substituted with a Cross-Encoder re-ranker (cross-encoder/
ms-marco-MiniLM-L-6-v2) due to a Windows packaging incompatibility in
RAGatouille's `voyager` dependency; both fill the re-ranking role in the
architecture." The model name stays fully configurable (RERANK_MODEL), and
this module is import-isolated from Stage 7, so if the project later runs on
Linux/WSL and literal ColBERT compliance is wanted, only this file changes.

Design decisions
-----------------
1. Lazy model load, bounded network timeout. Same real bug pattern already
   found and fixed in Stage 6 (retrieval/dense.py): without an explicit
   timeout, huggingface_hub's default retry/backoff can take over a minute to
   fail when the model host is unreachable. Bounded here from the start.
2. Injectable scorer (Protocol), so the test suite never downloads a model.
3. A cross-encoder is stateless per call - there is no "index" to rebuild like
   Stage 5/6. It scores whatever candidate list it's handed, every call.
4. Nothing is fabricated: a scoring failure returns the input order unchanged
   with a recorded reason, never invented scores.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence

LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Scorer(Protocol):
    """Minimal contract the reranker needs from a cross-encoder model."""

    def predict(self, pairs: Sequence[Sequence[str]]) -> Sequence[float]:  # pragma: no cover
        """Score a batch of (query, passage) pairs. Higher = more relevant."""


@dataclass
class RerankedHit:
    """One re-ranked chunk, with its pre-rerank state preserved.

    Field names describe what actually produced them - `cross_encoder_score`,
    not `colbert_score` - so a reader of a dashboard export or CSV is not
    misled about which model ran.
    """

    chunk_id: str
    text: str
    metadata: Mapping[str, Any]

    cross_encoder_score: Optional[float]
    new_rank: int

    original_score: Optional[float] = None   # Stage 7's fused_score, if available
    original_rank: Optional[int] = None       # Stage 7's rank, if available

    @property
    def rank_delta(self) -> Optional[int]:
        """Positive = moved up (improved), negative = moved down. None if the
        candidate carried no original rank to compare against."""
        if self.original_rank is None:
            return None
        return self.original_rank - self.new_rank

    def as_row(self) -> Dict[str, Any]:
        return {
            "new_rank": self.new_rank,
            "cross_encoder_score": (round(self.cross_encoder_score, 4)
                                    if self.cross_encoder_score is not None else "N/A"),
            "original_rank": self.original_rank if self.original_rank is not None else "N/A",
            "original_score": (round(self.original_score, 4)
                               if self.original_score is not None else "N/A"),
            "rank_delta": self.rank_delta if self.rank_delta is not None else "N/A",
            "source_title": (self.metadata or {}).get("source_title", "N/A"),
            "chunk_index": (self.metadata or {}).get("chunk_index", "N/A"),
        }


@dataclass
class RerankResult:
    """Everything the dashboard/experiment store needs from one rerank call."""

    hits: List[RerankedHit] = field(default_factory=list)
    model: str = ""
    candidates_in: int = 0
    reranking_applied: bool = True
    degraded_reason: Optional[str] = None
    latency_ms: Dict[str, float] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.hits

    def stats(self) -> Dict[str, Any]:
        moved = [h for h in self.hits if h.rank_delta not in (None, 0)]
        return {
            "model": self.model,
            "candidates_in": self.candidates_in,
            "reranking_applied": self.reranking_applied,
            "degraded_reason": self.degraded_reason or "N/A",
            "chunks_that_moved_rank": len(moved),
            "latency_ms": {k: round(v, 1) for k, v in self.latency_ms.items()},
        }


class CrossEncoderScorer:
    """Lazy wrapper around `sentence_transformers.CrossEncoder`.

    Loaded on first `predict()` call, not at construction, so building this
    object (or opening the dashboard) never triggers a download.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, device: Optional[str] = None) -> None:
        self._model_name = model_name
        self._device = device
        self._model: Any = None

    @property
    def name(self) -> str:
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "sentence-transformers is not installed. Stage 8 needs it: "
                "pip install 'sentence-transformers>=3.0.0'"
            ) from exc
        # Same bug already found and fixed in Stage 6 (retrieval/dense.py):
        # without an explicit timeout, a network problem can hang for over a
        # minute before the honest degraded-fallback below kicks in.
        os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "10")
        started = time.perf_counter()
        try:
            self._model = CrossEncoder(self._model_name, device=self._device, local_files_only=True)
        except Exception:
            self._model = CrossEncoder(self._model_name, device=self._device)
        LOGGER.info("loaded cross-encoder %s in %.1f ms", self._model_name,
                    (time.perf_counter() - started) * 1000)

    def predict(self, pairs: Sequence[Sequence[str]]) -> Sequence[float]:
        if not pairs:
            return []
        self.load()
        return self._model.predict(list(pairs))


def _extract_candidate_fields(hit: Any) -> Dict[str, Any]:
    """Adapt a Stage 7 HybridHit (or any similarly-shaped object/dict) into the
    fields this module needs, without importing retrieval.hybrid - keeping
    this module usable on any candidate list, not only HybridResult.hits."""
    if isinstance(hit, Mapping):
        return {
            "chunk_id": hit.get("chunk_id", ""), "text": hit.get("text", ""),
            "metadata": hit.get("metadata", {}) or {},
            "score": hit.get("fused_score", hit.get("score")),
            "rank": hit.get("rank"),
        }
    return {
        "chunk_id": getattr(hit, "chunk_id", ""), "text": getattr(hit, "text", ""),
        "metadata": getattr(hit, "metadata", {}) or {},
        "score": getattr(hit, "fused_score", getattr(hit, "score", None)),
        "rank": getattr(hit, "rank", None),
    }


class CrossEncoderReranker:
    """Re-ranks a candidate list (typically Stage 7's HybridResult.hits) by
    scoring each (query, chunk text) pair with a cross-encoder model."""

    def __init__(self, settings: Any = None, scorer: Optional[Scorer] = None,
                 model_name: Optional[str] = None, top_k: Optional[int] = None,
                 batch_size: int = 16) -> None:
        self.settings = settings
        self.model_name = model_name or _setting(settings, "rerank", "model", DEFAULT_MODEL)
        self.top_k = int(top_k if top_k is not None
                         else _setting(settings, "rerank", "top_k", 8))
        self.enabled = bool(_setting(settings, "rerank", "enabled", True))
        self.batch_size = batch_size
        self._scorer: Scorer = scorer or CrossEncoderScorer(self.model_name)

    def rerank(self, query: str, candidates: Sequence[Any],
              top_k: Optional[int] = None) -> RerankResult:
        """Score and re-rank `candidates` for `query`.

        `candidates` accepts Stage 7 HybridHit objects, dicts, or anything with
        chunk_id/text/metadata attributes - see `_extract_candidate_fields`.
        """
        limit = self.top_k if top_k is None else int(top_k)
        result = RerankResult(model=self.model_name, candidates_in=len(candidates))
        started = time.perf_counter()

        if not self.enabled:
            result.reranking_applied = False
            result.degraded_reason = "Re-ranking disabled (RERANK_ENABLED=false)"
            result.hits = self._passthrough(candidates, limit)
            result.latency_ms["total"] = (time.perf_counter() - started) * 1000
            return result

        if not query or not query.strip():
            result.reranking_applied = False
            result.degraded_reason = "Empty query - re-ranking was not attempted"
            result.hits = self._passthrough(candidates, limit)
            result.latency_ms["total"] = (time.perf_counter() - started) * 1000
            return result

        if not candidates:
            result.latency_ms["total"] = (time.perf_counter() - started) * 1000
            return result

        fields = [_extract_candidate_fields(c) for c in candidates]
        # A candidate with no text cannot be scored meaningfully; drop it
        # rather than scoring an empty string, which would rank arbitrarily.
        scoreable = [f for f in fields if f["text"] and f["text"].strip()]
        if not scoreable:
            result.reranking_applied = False
            result.degraded_reason = "No candidate carried scoreable text"
            result.hits = self._passthrough(candidates, limit)
            result.latency_ms["total"] = (time.perf_counter() - started) * 1000
            return result

        try:
            score_started = time.perf_counter()
            pairs = [[query, f["text"]] for f in scoreable]
            scores = self._scorer.predict(pairs)
            result.latency_ms["scoring"] = (time.perf_counter() - score_started) * 1000
        except Exception as exc:  # model load / inference failure degrades, does not crash
            result.reranking_applied = False
            result.degraded_reason = f"{type(exc).__name__}: {exc}"
            result.hits = self._passthrough(candidates, limit)
            result.latency_ms["total"] = (time.perf_counter() - started) * 1000
            return result

        if len(scores) != len(scoreable):
            result.reranking_applied = False
            result.degraded_reason = (
                f"Scorer returned {len(scores)} scores for {len(scoreable)} candidates "
                "(mismatch) - input order preserved instead of a corrupted ranking.")
            result.hits = self._passthrough(candidates, limit)
            result.latency_ms["total"] = (time.perf_counter() - started) * 1000
            return result

        ranked = sorted(zip(scoreable, scores), key=lambda pair: -float(pair[1]))
        ranked = ranked[:limit] if limit > 0 else ranked
        result.hits = [
            RerankedHit(
                chunk_id=f["chunk_id"], text=f["text"], metadata=f["metadata"],
                cross_encoder_score=float(score), new_rank=position,
                original_score=f["score"], original_rank=f["rank"],
            )
            for position, (f, score) in enumerate(ranked, start=1)
        ]
        result.latency_ms["total"] = (time.perf_counter() - started) * 1000
        return result

    @staticmethod
    def _passthrough(candidates: Sequence[Any], limit: int) -> List[RerankedHit]:
        """Degraded path: keep the input order, label it honestly as not reranked."""
        fields = [_extract_candidate_fields(c) for c in candidates]
        subset = fields[:limit] if limit > 0 else fields
        return [
            RerankedHit(
                chunk_id=f["chunk_id"], text=f["text"], metadata=f["metadata"],
                cross_encoder_score=None, new_rank=position,
                original_score=f["score"], original_rank=f["rank"],
            )
            for position, f in enumerate(subset, start=1)
        ]

    def describe(self) -> Dict[str, Any]:
        return {
            "model": self.model_name, "enabled": self.enabled, "top_k": self.top_k,
            "model_loaded": getattr(self._scorer, "is_loaded", "N/A"),
        }


def _setting(settings: Any, section: str, key: str, default: Any) -> Any:
    if settings is None:
        return default
    holder = getattr(settings, section, None)
    if holder is None:
        return default
    value = getattr(holder, key, None)
    return default if value is None else value
