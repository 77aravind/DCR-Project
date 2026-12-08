"""Shared result types and score helpers for Stages 5-7.

Why this module exists
----------------------
BM25 (Stage 5), the ChromaDB vector search (Stage 4) and the dense retriever
(Stage 6) each return their own hit object with slightly different field names
(`score` vs `distance`, `chunk_id` present or only inside `metadata`). Stage 7
has to fuse them, so it needs one normalised shape.

Research-integrity notes
------------------------
* `Candidate.score` is always the RAW score produced by that retriever. Nothing
  is rescaled here; normalisation is a separate, explicitly labelled step.
* A candidate that a retriever never returned is represented by absence, never
  by a fabricated 0.0 score. Stage 7 records that as `None` and labels it.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

# Normalisation methods accepted by HYBRID_NORMALISATION.
MIN_MAX = "min_max"
Z_SCORE = "z_score"
NONE = "none"
NORMALISATIONS = (MIN_MAX, Z_SCORE, NONE)


@dataclass(frozen=True)
class Candidate:
    """One chunk returned by one retriever, with its raw score preserved."""

    chunk_id: str
    text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    score: float = 0.0
    rank: int = 0
    origin: str = ""  # "bm25" | "dense"


def stable_chunk_id(text: str) -> str:
    """Deterministic fallback id for hits that carry no id of their own.

    Content-addressed, so the same chunk text always maps to the same id across
    processes and runs - which is what makes fusion by id safe.
    """
    return "sha1:" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:20]


def extract_chunk_id(hit: Any, text: str) -> str:
    """Find the most trustworthy id available on a retriever hit."""
    for attr in ("chunk_id", "id", "doc_id"):
        value = getattr(hit, attr, None)
        if isinstance(value, str) and value:
            return value
    meta = getattr(hit, "metadata", None) or {}
    if isinstance(meta, Mapping):
        for key in ("chunk_id", "id", "doc_id"):
            value = meta.get(key)
            if isinstance(value, str) and value:
                return value
    return stable_chunk_id(text)


def extract_score(hit: Any) -> float:
    """Return a similarity-oriented score (higher = more relevant).

    Accepts either a `.score` (BM25, dense cosine) or a `.distance` (ChromaDB).
    A cosine *distance* is converted with 1 - d so that direction of "better"
    is consistent; the conversion is noted wherever it is displayed.
    """
    score = getattr(hit, "score", None)
    if isinstance(score, (int, float)):
        return float(score)
    distance = getattr(hit, "distance", None)
    if isinstance(distance, (int, float)):
        return 1.0 - float(distance)
    raise TypeError(
        f"hit {hit!r} exposes neither a numeric .score nor a numeric .distance"
    )


def to_candidates(hits: Iterable[Any], origin: str) -> List[Candidate]:
    """Adapt any Stage 4-6 hit objects into the common `Candidate` shape."""
    candidates: List[Candidate] = []
    for position, hit in enumerate(hits, start=1):
        text = getattr(hit, "text", None)
        if text is None:
            text = getattr(hit, "document", "") or ""
        meta = getattr(hit, "metadata", None) or {}
        rank = getattr(hit, "rank", None)
        candidates.append(
            Candidate(
                chunk_id=extract_chunk_id(hit, text),
                text=text,
                metadata=dict(meta) if isinstance(meta, Mapping) else {},
                score=extract_score(hit),
                rank=int(rank) if isinstance(rank, int) and rank > 0 else position,
                origin=origin,
            )
        )
    return candidates


def normalise(values: Sequence[float], method: str = MIN_MAX) -> List[float]:
    """Map raw scores onto a comparable scale.

    Degenerate cases are handled explicitly rather than silently producing NaN:
    a single candidate, or an all-equal list, normalises to 1.0 - it is the best
    (and only) evidence that retriever offered, so it is not down-weighted.
    """
    if method not in NORMALISATIONS:
        raise ValueError(f"unknown normalisation {method!r}; expected one of {NORMALISATIONS}")
    if not values:
        return []
    if method == NONE:
        return [float(v) for v in values]

    if method == MIN_MAX:
        lo, hi = min(values), max(values)
        if math.isclose(hi, lo):
            return [1.0] * len(values)
        span = hi - lo
        return [(float(v) - lo) / span for v in values]

    # Z_SCORE
    n = len(values)
    mean = sum(values) / n
    variance = sum((float(v) - mean) ** 2 for v in values) / n
    sd = math.sqrt(variance)
    if math.isclose(sd, 0.0):
        return [1.0] * n
    return [(float(v) - mean) / sd for v in values]


def index_by_chunk_id(candidates: Iterable[Candidate]) -> Dict[str, Candidate]:
    """Keep the best-ranked candidate per chunk id (retrievers may repeat ids)."""
    best: Dict[str, Candidate] = {}
    for cand in candidates:
        existing: Optional[Candidate] = best.get(cand.chunk_id)
        if existing is None or cand.rank < existing.rank:
            best[cand.chunk_id] = cand
    return best
