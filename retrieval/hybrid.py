"""Stage 7 - hybrid retrieval: weighted fusion of BM25 (lexical) and dense (semantic).

                        Query
                          |
                 +--------+--------+
                 |                 |
               BM25              Dense
             (lexical)         (semantic)
                 |                 |
            raw scores         raw scores
                 |                 |
                 +--------+--------+
                          |
                normalise, then fuse
                          |
                   Hybrid ranking

Both component scores are preserved on every hit, exactly as the project brief
requires - the fused score is never reported on its own.

Two fusion methods
------------------
* `weighted_sum` (default, matches HYBRID_ALPHA_BM25 / HYBRID_BETA_DENSE):
  normalise each retriever's candidate scores, then
  `fused = alpha * bm25_norm + beta * dense_norm`.
  Comparable magnitudes, but sensitive to the normalisation window.
* `rrf` (reciprocal rank fusion): `fused = sum 1 / (k + rank)`. Ignores score
  magnitudes entirely, so it is immune to BM25 and cosine living on different
  scales. Useful as a robustness check for the write-up.

Honest handling of partial evidence
-----------------------------------
One consequence of min-max normalisation to keep in mind when reading the
dashboard: the *lowest-scoring* candidate in each list normalises to exactly
0.0, so a chunk sitting at the bottom of both lists can end up with a fused
score of 0.0 even though both its components were genuinely measured. The fused
score is a within-run ranking quantity, not an absolute relevance measure -
which is why `bm25_score` / `dense_score` are always displayed beside it, and
why `z_score` is offered as an alternative for the write-up.

A chunk retrieved by only one retriever has no score from the other. That is
recorded as `None` with an explicit status string ("not in dense candidate
pool"), *not* as 0.0. For the arithmetic it contributes 0 to the fused sum,
which is a stated property of weighted-sum fusion rather than a measurement -
`HybridHit.fusion_note` carries that caveat to the dashboard.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from retrieval.results import (
    MIN_MAX,
    NORMALISATIONS,
    Candidate,
    index_by_chunk_id,
    normalise,
    to_candidates,
)

WEIGHTED_SUM = "weighted_sum"
RRF = "rrf"
FUSION_METHODS = (WEIGHTED_SUM, RRF)

DEFAULT_RRF_K = 60  # the constant from the original RRF paper


@dataclass
class HybridHit:
    """One fused result, with both component scores kept visible."""

    chunk_id: str
    text: str
    metadata: Mapping[str, Any]
    fused_score: float
    rank: int

    bm25_score: Optional[float] = None     # raw BM25 score, None = not retrieved
    bm25_norm: Optional[float] = None
    bm25_rank: Optional[int] = None
    dense_score: Optional[float] = None    # raw cosine similarity, None = not retrieved
    dense_norm: Optional[float] = None
    dense_rank: Optional[int] = None

    @property
    def sources(self) -> List[str]:
        found = []
        if self.bm25_score is not None:
            found.append("bm25")
        if self.dense_score is not None:
            found.append("dense")
        return found

    @property
    def found_by_both(self) -> bool:
        return self.bm25_score is not None and self.dense_score is not None

    @property
    def bm25_status(self) -> str:
        return "measured" if self.bm25_score is not None else "not in BM25 candidate pool"

    @property
    def dense_status(self) -> str:
        return "measured" if self.dense_score is not None else "not in dense candidate pool"

    @property
    def fusion_note(self) -> str:
        if self.found_by_both:
            return "both components measured"
        missing = "dense" if self.dense_score is None else "BM25"
        return (f"{missing} component absent; contributed 0 to the fused score "
                "by definition of the fusion rule, not as a measurement")

    def as_row(self) -> Dict[str, Any]:
        """Flat, display-ready dict. Absent components render as N/A, never 0."""
        return {
            "rank": self.rank,
            "fused_score": round(self.fused_score, 6),
            "bm25_score": round(self.bm25_score, 4) if self.bm25_score is not None else "N/A",
            "bm25_rank": self.bm25_rank if self.bm25_rank is not None else "N/A",
            "dense_score": round(self.dense_score, 4) if self.dense_score is not None else "N/A",
            "dense_rank": self.dense_rank if self.dense_rank is not None else "N/A",
            "found_by": "+".join(self.sources) or "N/A",
            "source_title": (self.metadata or {}).get("source_title", "N/A"),
            "chunk_index": (self.metadata or {}).get("chunk_index", "N/A"),
        }


@dataclass
class HybridResult:
    """Fusion output plus the provenance needed to reproduce it."""

    hits: List[HybridHit] = field(default_factory=list)
    method: str = WEIGHTED_SUM
    normalisation: str = MIN_MAX
    alpha_bm25: float = 0.0
    beta_dense: float = 0.0
    rrf_k: Optional[int] = None
    bm25_candidates: int = 0
    dense_candidates: int = 0
    overlap: int = 0
    latency_ms: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.hits

    @property
    def union_size(self) -> int:
        return len(self.hits)

    def config_snapshot(self) -> Dict[str, Any]:
        snapshot: Dict[str, Any] = {
            "fusion_method": self.method,
            "normalisation": self.normalisation if self.method == WEIGHTED_SUM else "N/A (rank-based)",
            "alpha_bm25": self.alpha_bm25 if self.method == WEIGHTED_SUM else "N/A",
            "beta_dense": self.beta_dense if self.method == WEIGHTED_SUM else "N/A",
        }
        if self.method == RRF:
            snapshot["rrf_k"] = self.rrf_k
        return snapshot

    def stats(self) -> Dict[str, Any]:
        return {
            "bm25_candidates": self.bm25_candidates,
            "dense_candidates": self.dense_candidates,
            "union": self.union_size,
            "overlap_both_retrievers": self.overlap,
            "latency_ms": {k: round(v, 1) for k, v in self.latency_ms.items()},
        }


class HybridRetriever:
    """Runs BM25 (Stage 5) and dense (Stage 6) retrieval and fuses their rankings.

    Both retrievers are injected; this class does no indexing of its own, so it
    can never disagree with them about what the corpus contains.
    """

    def __init__(self, settings: Any = None, bm25: Any = None, dense: Any = None,
                 method: Optional[str] = None, normalisation: Optional[str] = None,
                 alpha: Optional[float] = None, beta: Optional[float] = None,
                 rrf_k: int = DEFAULT_RRF_K) -> None:
        self.settings = settings
        self.bm25 = bm25
        self.dense = dense

        self.method = (method or _resolve(settings, "fusion_method",
                                          "HYBRID_FUSION_METHOD", WEIGHTED_SUM)).lower()
        if self.method not in FUSION_METHODS:
            raise ValueError(f"unknown fusion method {self.method!r}; expected {FUSION_METHODS}")

        self.normalisation = (normalisation or _resolve(settings, "normalisation",
                                                        "HYBRID_NORMALISATION", MIN_MAX)).lower()
        if self.normalisation not in NORMALISATIONS:
            raise ValueError(
                f"unknown normalisation {self.normalisation!r}; expected {NORMALISATIONS}")

        self.alpha = float(alpha if alpha is not None
                           else _resolve(settings, "alpha_bm25", "HYBRID_ALPHA_BM25", 0.4))
        self.beta = float(beta if beta is not None
                          else _resolve(settings, "beta_dense", "HYBRID_BETA_DENSE", 0.6))
        self.rrf_k = int(rrf_k)

        self.bm25_top_k = int(_resolve(settings, "bm25_top_k", "BM25_TOP_K", 20))
        self.dense_top_k = int(_resolve(settings, "dense_top_k", "DENSE_TOP_K", 20))
        self.hybrid_top_k = int(_resolve(settings, "hybrid_top_k", "HYBRID_TOP_K", 20))

    # -- introspection ---------------------------------------------------
    @property
    def weights_sum_to_one(self) -> bool:
        return abs((self.alpha + self.beta) - 1.0) < 1e-9

    def describe(self) -> Dict[str, Any]:
        return {
            "fusion_method": self.method,
            "normalisation": self.normalisation,
            "alpha_bm25": self.alpha,
            "beta_dense": self.beta,
            "bm25_top_k": self.bm25_top_k,
            "dense_top_k": self.dense_top_k,
            "hybrid_top_k": self.hybrid_top_k,
            "bm25_index_size": getattr(self.bm25, "index_size", "N/A"),
            "dense_index_size": getattr(self.dense, "index_size", "N/A"),
        }

    # -- retrieval -------------------------------------------------------
    def search(self, query: str, top_k: Optional[int] = None,
               bm25_top_k: Optional[int] = None,
               dense_top_k: Optional[int] = None,
               allowed_doc_ids: Optional[Iterable[str]] = None) -> HybridResult:
        result = HybridResult(
            method=self.method,
            normalisation=self.normalisation,
            alpha_bm25=self.alpha,
            beta_dense=self.beta,
            rrf_k=self.rrf_k if self.method == RRF else None,
        )
        if not query or not query.strip():
            result.warnings.append("Empty query - no retrieval was attempted.")
            return result
        if not self.weights_sum_to_one and self.method == WEIGHTED_SUM:
            result.warnings.append(
                f"alpha + beta = {self.alpha + self.beta:.2f}, not 1.00. Fused scores stay "
                "comparable within this run but not across runs with different weights."
            )

        bm25_started = time.perf_counter()
        bm25_candidates = self._run(
            self.bm25, query,
            self.bm25_top_k if bm25_top_k is None else int(bm25_top_k), "bm25", result,
            allowed_doc_ids=allowed_doc_ids)
        result.latency_ms["bm25_search"] = (time.perf_counter() - bm25_started) * 1000

        dense_started = time.perf_counter()
        dense_candidates = self._run(
            self.dense, query,
            self.dense_top_k if dense_top_k is None else int(dense_top_k), "dense", result,
            allowed_doc_ids=allowed_doc_ids)
        result.latency_ms["dense_search"] = (time.perf_counter() - dense_started) * 1000

        fusion_started = time.perf_counter()
        result.hits = self.fuse(bm25_candidates, dense_candidates, top_k=top_k)
        result.latency_ms["fusion"] = (time.perf_counter() - fusion_started) * 1000
        result.latency_ms["total"] = sum(result.latency_ms.values())

        result.bm25_candidates = len(bm25_candidates)
        result.dense_candidates = len(dense_candidates)
        result.overlap = len(
            {c.chunk_id for c in bm25_candidates} & {c.chunk_id for c in dense_candidates}
        )
        if bm25_candidates and not dense_candidates:
            result.warnings.append(
                "Dense retrieval returned nothing - the Stage 6 index is probably not built "
                "for the current cache. Results below are effectively BM25-only.")
        if dense_candidates and not bm25_candidates:
            result.warnings.append(
                "BM25 returned nothing above zero score - no query term appears in the cache. "
                "Results below are effectively dense-only.")
        return result

    def _run(self, retriever: Any, query: str, top_k: int, origin: str,
             result: HybridResult,
             allowed_doc_ids: Optional[Iterable[str]] = None) -> List[Candidate]:
        if retriever is None:
            result.warnings.append(f"No {origin} retriever was supplied; it contributed nothing.")
            return []
        try:
            try:
                hits = retriever.search(query, top_k=top_k, allowed_doc_ids=allowed_doc_ids)
            except TypeError:
                try:
                    hits = retriever.search(query, top_k=top_k)
                except TypeError:
                    hits = retriever.search(query, top_k)  # positional-only signatures
        except Exception as exc:  # a failing retriever degrades, it does not crash the app
            result.warnings.append(f"{origin} retrieval failed: {type(exc).__name__}: {exc}")
            return []
        return to_candidates(hits or [], origin)

    # -- fusion ----------------------------------------------------------
    def fuse(self, bm25_candidates: Sequence[Candidate],
             dense_candidates: Sequence[Candidate],
             top_k: Optional[int] = None) -> List[HybridHit]:
        """Fuse two candidate lists. Pure function of its inputs - easy to test."""
        bm25_by_id = index_by_chunk_id(bm25_candidates)
        dense_by_id = index_by_chunk_id(dense_candidates)
        if not bm25_by_id and not dense_by_id:
            return []

        bm25_ids = list(bm25_by_id)
        dense_ids = list(dense_by_id)
        bm25_norms = dict(zip(bm25_ids, normalise([bm25_by_id[i].score for i in bm25_ids],
                                                  self.normalisation)))
        dense_norms = dict(zip(dense_ids, normalise([dense_by_id[i].score for i in dense_ids],
                                                    self.normalisation)))

        # Union, keeping first-seen order for deterministic tie-breaking.
        union_ids: List[str] = bm25_ids + [i for i in dense_ids if i not in bm25_by_id]

        hits: List[HybridHit] = []
        for chunk_id in union_ids:
            lexical = bm25_by_id.get(chunk_id)
            semantic = dense_by_id.get(chunk_id)
            reference = lexical or semantic
            assert reference is not None  # guaranteed by construction of union_ids

            if self.method == WEIGHTED_SUM:
                fused = (self.alpha * (bm25_norms.get(chunk_id, 0.0) if lexical else 0.0)
                         + self.beta * (dense_norms.get(chunk_id, 0.0) if semantic else 0.0))
            else:  # RRF
                fused = 0.0
                if lexical:
                    fused += 1.0 / (self.rrf_k + lexical.rank)
                if semantic:
                    fused += 1.0 / (self.rrf_k + semantic.rank)

            hits.append(HybridHit(
                chunk_id=chunk_id,
                text=reference.text,
                metadata=reference.metadata,
                fused_score=float(fused),
                rank=0,  # assigned after sorting
                bm25_score=lexical.score if lexical else None,
                bm25_norm=bm25_norms.get(chunk_id) if lexical else None,
                bm25_rank=lexical.rank if lexical else None,
                dense_score=semantic.score if semantic else None,
                dense_norm=dense_norms.get(chunk_id) if semantic else None,
                dense_rank=semantic.rank if semantic else None,
            ))

        # Sort by fused score; break ties by best available component rank so the
        # ordering is stable and reproducible rather than dict-insertion dependent.
        def tie_break(hit: HybridHit) -> tuple:
            ranks = [r for r in (hit.bm25_rank, hit.dense_rank) if r is not None]
            return (-hit.fused_score, min(ranks) if ranks else 10**6, hit.chunk_id)

        hits.sort(key=tie_break)
        # None -> configured HYBRID_TOP_K; <= 0 -> return the whole fused union.
        limit = self.hybrid_top_k if top_k is None else int(top_k)
        hits = hits[:limit] if limit > 0 else hits
        for position, hit in enumerate(hits, start=1):
            hit.rank = position
        return hits


# ---------------------------------------------------------------------------
def _resolve(settings: Any, attr: str, env_var: str, default: Any) -> Any:
    """settings.retrieval.<attr> -> os.environ[<env_var>] -> default.

    The environment fallback exists because HYBRID_TOP_K / HYBRID_NORMALISATION
    may not be exposed as attributes by the Stage 1 settings object yet; once
    they are, `settings` wins and nothing here changes.
    """
    retrieval = getattr(settings, "retrieval", None) if settings is not None else None
    if retrieval is not None:
        value = getattr(retrieval, attr, None)
        if value is not None:
            return value
    raw = os.getenv(env_var)
    if raw is None or raw == "":
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(default, int) and not isinstance(default, bool):
        try:
            return int(raw)
        except ValueError:
            return default
    if isinstance(default, float):
        try:
            return float(raw)
        except ValueError:
            return default
    return raw
