"""Stage 8 re-ranker tests — 100 % offline, no model download.

All tests use a KeywordScorer fake that scores by keyword frequency in the
passage text, making scores deterministic and predictable without any network
or GPU access.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pytest

from reranking.reranker import (
    CrossEncoderReranker,
    RerankedHit,
    RerankResult,
    _extract_candidate_fields,
)


# --------------------------------------------------------------------------- #
# Fake scorer — injectable via CrossEncoderReranker(scorer=...)
# --------------------------------------------------------------------------- #

class KeywordScorer:
    """Scores (query, passage) by counting how many query words appear in passage.

    Entirely offline. Returned values are counts so descending sort produces a
    predictable ordering.
    """

    def predict(self, pairs: Sequence[Sequence[str]]) -> List[float]:
        scores = []
        for query, passage in pairs:
            words = set(query.lower().split())
            count = sum(1 for w in words if w in passage.lower())
            scores.append(float(count))
        return scores


FAKE = KeywordScorer()


def _make_hit(chunk_id: str, text: str, score: float = 1.0,
              rank: int = 1, metadata: Optional[dict] = None) -> Dict[str, Any]:
    """Return a plain dict shaped like a HybridHit so tests stay dep-free."""
    return {
        "chunk_id": chunk_id,
        "text": text,
        "fused_score": score,
        "rank": rank,
        "metadata": metadata or {"source_title": "Test Doc", "chunk_index": rank},
    }


def _reranker(**kwargs) -> CrossEncoderReranker:
    return CrossEncoderReranker(scorer=FAKE, **kwargs)


# --------------------------------------------------------------------------- #
# Test 1 – basic happy path: top result should be the best keyword match
# --------------------------------------------------------------------------- #

def test_basic_rerank_order():
    candidates = [
        _make_hit("c1", "Paris is the capital city", score=0.9, rank=1),
        _make_hit("c2", "France Paris France France", score=0.8, rank=2),
        _make_hit("c3", "The Eiffel Tower stands tall", score=0.7, rank=3),
    ]
    result = _reranker(top_k=3).rerank("France Paris", candidates)
    assert result.reranking_applied
    # c2 matches both query words; c1 matches only "paris"; c3 matches neither
    assert result.hits[0].chunk_id == "c2"


# --------------------------------------------------------------------------- #
# Test 2 – top_k truncates to requested number
# --------------------------------------------------------------------------- #

def test_top_k_truncation():
    candidates = [_make_hit(f"c{i}", f"word{i}", score=float(i), rank=i) for i in range(1, 11)]
    result = _reranker(top_k=4).rerank("word", candidates)
    assert len(result.hits) == 4


# --------------------------------------------------------------------------- #
# Test 3 – top_k=0 returns all candidates
# --------------------------------------------------------------------------- #

def test_top_k_zero_returns_all():
    candidates = [_make_hit(f"c{i}", f"text {i}", score=1.0, rank=i) for i in range(1, 6)]
    result = _reranker(top_k=0).rerank("text", candidates)
    assert len(result.hits) == 5


# --------------------------------------------------------------------------- #
# Test 4 – empty candidates -> empty result, no crash
# --------------------------------------------------------------------------- #

def test_empty_candidates():
    result = _reranker().rerank("any query", [])
    assert result.hits == []
    assert result.candidates_in == 0


# --------------------------------------------------------------------------- #
# Test 5 – empty query -> passthrough (degraded), no crash
# --------------------------------------------------------------------------- #

def test_empty_query_degrades():
    candidates = [_make_hit("c1", "some text", rank=1)]
    result = _reranker().rerank("", candidates)
    assert not result.reranking_applied
    assert result.degraded_reason is not None
    assert len(result.hits) == 1
    assert result.hits[0].cross_encoder_score is None


# --------------------------------------------------------------------------- #
# Test 6 – whitespace-only query -> same degraded path
# --------------------------------------------------------------------------- #

def test_whitespace_query_degrades():
    candidates = [_make_hit("c1", "some text", rank=1)]
    result = _reranker().rerank("   ", candidates)
    assert not result.reranking_applied


# --------------------------------------------------------------------------- #
# Test 7 – reranking disabled via settings flag
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class _FakeRerankCfg:
    enabled: bool = False
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 8
    batch_size: int = 16


@dataclass(frozen=True)
class _FakeSettings:
    rerank: _FakeRerankCfg = field(default_factory=_FakeRerankCfg)


def test_disabled_degrades_to_passthrough():
    candidates = [_make_hit("c1", "text", rank=1), _make_hit("c2", "text", rank=2)]
    result = CrossEncoderReranker(
        settings=_FakeSettings(), scorer=FAKE
    ).rerank("text", candidates)
    assert not result.reranking_applied
    assert "disabled" in (result.degraded_reason or "").lower()
    assert all(h.cross_encoder_score is None for h in result.hits)


# --------------------------------------------------------------------------- #
# Test 8 – candidates with no text -> passthrough
# --------------------------------------------------------------------------- #

def test_no_text_degrades():
    candidates = [
        {"chunk_id": "c1", "text": "", "fused_score": 1.0, "rank": 1, "metadata": {}},
        {"chunk_id": "c2", "text": "   ", "fused_score": 0.5, "rank": 2, "metadata": {}},
    ]
    result = _reranker().rerank("query", candidates)
    assert not result.reranking_applied
    assert result.degraded_reason is not None


# --------------------------------------------------------------------------- #
# Test 9 – scorer raising an exception -> honest degradation, no crash
# --------------------------------------------------------------------------- #

class _BrokenScorer:
    def predict(self, pairs):
        raise RuntimeError("simulated model failure")


def test_scorer_failure_degrades():
    candidates = [_make_hit("c1", "text", rank=1)]
    result = CrossEncoderReranker(scorer=_BrokenScorer()).rerank("query", candidates)
    assert not result.reranking_applied
    assert "RuntimeError" in (result.degraded_reason or "")
    assert result.hits[0].cross_encoder_score is None


# --------------------------------------------------------------------------- #
# Test 10 – scorer returns wrong number of scores -> mismatch guard
# --------------------------------------------------------------------------- #

class _MismatchScorer:
    def predict(self, pairs):
        return [1.0]  # always 1 result regardless of input length


def test_score_count_mismatch_degrades():
    candidates = [_make_hit(f"c{i}", "text", rank=i) for i in range(1, 4)]
    result = CrossEncoderReranker(scorer=_MismatchScorer()).rerank("query", candidates)
    assert not result.reranking_applied
    assert "mismatch" in (result.degraded_reason or "").lower()


# --------------------------------------------------------------------------- #
# Test 11 – original_rank and original_score are preserved faithfully
# --------------------------------------------------------------------------- #

def test_original_rank_score_preserved():
    candidates = [
        _make_hit("c1", "alpha beta gamma", score=0.9, rank=1),
        _make_hit("c2", "alpha", score=0.3, rank=2),
    ]
    result = _reranker(top_k=2).rerank("alpha beta", candidates)
    assert result.reranking_applied
    by_id = {h.chunk_id: h for h in result.hits}
    assert by_id["c1"].original_rank == 1
    assert by_id["c1"].original_score == pytest.approx(0.9)
    assert by_id["c2"].original_rank == 2
    assert by_id["c2"].original_score == pytest.approx(0.3)


# --------------------------------------------------------------------------- #
# Test 12 – rank_delta is computed correctly
# --------------------------------------------------------------------------- #

def test_rank_delta_computation():
    # c2 matches all three query words; c1 matches none -> c2 moves up from rank 2 to rank 1
    candidates = [
        _make_hit("c1", "completely unrelated content", score=0.9, rank=1),
        _make_hit("c2", "apple orange banana", score=0.3, rank=2),
    ]
    result = _reranker(top_k=2).rerank("apple orange banana", candidates)
    assert result.reranking_applied
    top = result.hits[0]
    assert top.chunk_id == "c2"
    # original_rank=2, new_rank=1 -> delta = 2-1 = +1
    assert top.rank_delta == 1
    second = result.hits[1]
    assert second.chunk_id == "c1"
    assert second.rank_delta == -1


# --------------------------------------------------------------------------- #
# Test 13 – as_row() produces all required keys
# --------------------------------------------------------------------------- #

def test_as_row_keys():
    hit = RerankedHit(
        chunk_id="x", text="t",
        metadata={"source_title": "S", "chunk_index": 0},
        cross_encoder_score=0.75, new_rank=1,
        original_score=0.5, original_rank=2,
    )
    row = hit.as_row()
    for key in ("new_rank", "cross_encoder_score", "original_rank",
                "original_score", "rank_delta", "source_title", "chunk_index"):
        assert key in row, f"Missing key: {key}"


# --------------------------------------------------------------------------- #
# Test 14 – RerankResult.stats() returns expected shape
# --------------------------------------------------------------------------- #

def test_stats_shape():
    candidates = [_make_hit("c1", "text", rank=1)]
    result = _reranker().rerank("text", candidates)
    s = result.stats()
    for key in ("model", "candidates_in", "reranking_applied",
                "degraded_reason", "chunks_that_moved_rank", "latency_ms"):
        assert key in s, f"Missing stats key: {key}"


# --------------------------------------------------------------------------- #
# Test 15 – _extract_candidate_fields works for both dict and object inputs
# --------------------------------------------------------------------------- #

def test_extract_candidate_fields_dict():
    d = {"chunk_id": "id1", "text": "hello", "metadata": {"k": "v"},
         "fused_score": 0.7, "rank": 3}
    f = _extract_candidate_fields(d)
    assert f["chunk_id"] == "id1"
    assert f["text"] == "hello"
    assert f["score"] == pytest.approx(0.7)
    assert f["rank"] == 3


@dataclass
class _FakeHybridHit:
    chunk_id: str
    text: str
    metadata: Mapping[str, Any]
    fused_score: float
    rank: int


def test_extract_candidate_fields_object():
    obj = _FakeHybridHit(chunk_id="id2", text="world", metadata={"k": "v"},
                         fused_score=0.5, rank=1)
    f = _extract_candidate_fields(obj)
    assert f["chunk_id"] == "id2"
    assert f["text"] == "world"
    assert f["score"] == pytest.approx(0.5)
    assert f["rank"] == 1
