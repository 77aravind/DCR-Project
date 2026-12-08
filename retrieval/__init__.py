"""Retrieval package for DCR (Stages 5-7).

Stages:
  * Stage 5: BM25 lexical retrieval (BM25Retriever)
  * Stage 6: Dense semantic retrieval via Sentence Transformers (DenseRetriever)
  * Stage 7: Hybrid retrieval via weighted fusion or RRF (HybridRetriever)
"""

from __future__ import annotations

from retrieval.bm25 import BM25Hit, BM25Retriever, tokenize
from retrieval.dense import (
    DenseHit,
    DenseIndexReport,
    DenseRetriever,
    EmbeddingCache,
    Encoder,
    SentenceTransformerEncoder,
)
from retrieval.hybrid import (
    FUSION_METHODS,
    RRF,
    WEIGHTED_SUM,
    HybridHit,
    HybridResult,
    HybridRetriever,
)
from retrieval.results import (
    MIN_MAX,
    NONE,
    NORMALISATIONS,
    Z_SCORE,
    Candidate,
    extract_chunk_id,
    extract_score,
    index_by_chunk_id,
    normalise,
    stable_chunk_id,
    to_candidates,
)

__all__ = [
    # Stage 5
    "BM25Hit",
    "BM25Retriever",
    "tokenize",
    # Stage 6
    "DenseHit",
    "DenseIndexReport",
    "DenseRetriever",
    "EmbeddingCache",
    "Encoder",
    "SentenceTransformerEncoder",
    # Stage 7
    "FUSION_METHODS",
    "RRF",
    "WEIGHTED_SUM",
    "HybridHit",
    "HybridResult",
    "HybridRetriever",
    # Shared results & helpers
    "MIN_MAX",
    "NONE",
    "NORMALISATIONS",
    "Z_SCORE",
    "Candidate",
    "extract_chunk_id",
    "extract_score",
    "index_by_chunk_id",
    "normalise",
    "stable_chunk_id",
    "to_candidates",
]
