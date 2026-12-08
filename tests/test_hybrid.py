"""Stage 7 tests - fusion behaviour, with fake retrievers so nothing is downloaded."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import pytest

from retrieval.hybrid import RRF, WEIGHTED_SUM, HybridRetriever
from retrieval.results import MIN_MAX, Z_SCORE, normalise


@dataclass
class FakeHit:
    chunk_id: str
    text: str
    score: float
    rank: int
    metadata: Dict[str, Any] = field(default_factory=dict)


class FakeRetriever:
    def __init__(self, hits: List[FakeHit], index_size: int = 0) -> None:
        self._hits = hits
        self.index_size = index_size or len(hits)
        self.last_top_k = None

    def search(self, query, top_k=None):
        self.last_top_k = top_k
        return self._hits[: top_k or len(self._hits)]


class BrokenRetriever:
    index_size = 3

    def search(self, query, top_k=None):
        raise RuntimeError("index file is locked")


def hit(chunk_id, score, rank, title="Doc"):
    return FakeHit(chunk_id=chunk_id, text=f"text of {chunk_id}", score=score, rank=rank,
                   metadata={"source_title": title, "chunk_index": rank - 1})


# BM25 finds c1, c2, c3 | dense finds c2, c3, c4 -> overlap {c2, c3}
BM25_HITS = [hit("c1", 9.0, 1), hit("c2", 4.0, 2), hit("c3", 1.0, 3)]
DENSE_HITS = [hit("c2", 0.90, 1), hit("c3", 0.60, 2), hit("c4", 0.30, 3)]


def make(**kwargs):
    params = dict(settings=None, bm25=FakeRetriever(BM25_HITS), dense=FakeRetriever(DENSE_HITS),
                  method=WEIGHTED_SUM, normalisation=MIN_MAX, alpha=0.4, beta=0.6)
    params.update(kwargs)
    return HybridRetriever(**params)


def test_union_is_ranked_and_components_are_preserved():
    result = make().search("query")

    assert result.bm25_candidates == 3
    assert result.dense_candidates == 3
    assert result.overlap == 2
    assert result.union_size == 4
    assert [h.rank for h in result.hits] == [1, 2, 3, 4]

    by_id = {h.chunk_id: h for h in result.hits}
    # raw component scores survive fusion untouched
    assert by_id["c1"].bm25_score == pytest.approx(9.0)
    assert by_id["c2"].dense_score == pytest.approx(0.90)
    assert by_id["c2"].bm25_rank == 2 and by_id["c2"].dense_rank == 1
    assert by_id["c2"].found_by_both
    assert sorted(by_id["c2"].sources) == ["bm25", "dense"]


def test_missing_component_is_none_not_zero():
    result = make().search("query")
    by_id = {h.chunk_id: h for h in result.hits}

    # c4 was never returned by BM25
    assert by_id["c4"].bm25_score is None
    assert by_id["c4"].bm25_norm is None
    assert by_id["c4"].bm25_rank is None
    assert by_id["c4"].bm25_status == "not in BM25 candidate pool"
    assert by_id["c4"].as_row()["bm25_score"] == "N/A"
    assert "contributed 0 to the fused score" in by_id["c4"].fusion_note
    assert not by_id["c4"].found_by_both

    # c1 was never returned by dense
    assert by_id["c1"].dense_score is None
    assert by_id["c1"].as_row()["dense_score"] == "N/A"


def test_weights_shift_the_ranking():
    lexical_only = make(alpha=1.0, beta=0.0).search("query")
    semantic_only = make(alpha=0.0, beta=1.0).search("query")

    # alpha=1 reproduces the BM25 ordering at the top
    assert lexical_only.hits[0].chunk_id == "c1"
    # beta=1 reproduces the dense ordering at the top
    assert semantic_only.hits[0].chunk_id == "c2"
    assert lexical_only.hits[0].chunk_id != semantic_only.hits[0].chunk_id


def test_weighted_sum_uses_normalised_components():
    retriever = make(alpha=0.5, beta=0.5)
    result = retriever.search("query")
    by_id = {h.chunk_id: h for h in result.hits}

    expected_bm25 = dict(zip(["c1", "c2", "c3"], normalise([9.0, 4.0, 1.0], MIN_MAX)))
    expected_dense = dict(zip(["c2", "c3", "c4"], normalise([0.90, 0.60, 0.30], MIN_MAX)))

    assert by_id["c2"].bm25_norm == pytest.approx(expected_bm25["c2"])
    assert by_id["c2"].fused_score == pytest.approx(
        0.5 * expected_bm25["c2"] + 0.5 * expected_dense["c2"])
    # c1 is top of BM25 but absent from dense: only the lexical half contributes
    assert by_id["c1"].fused_score == pytest.approx(0.5 * 1.0)


def test_non_normalised_weights_raise_a_warning_not_an_error():
    result = make(alpha=0.8, beta=0.8).search("query")

    assert any("not 1.00" in w for w in result.warnings)
    assert result.hits  # still usable


def test_rrf_ignores_score_magnitudes():
    result = make(method=RRF, rrf_k=60).search("query")
    by_id = {h.chunk_id: h for h in result.hits}

    assert by_id["c2"].fused_score == pytest.approx(1 / 61 + 1 / 62)  # ranks 2 and 1
    assert by_id["c1"].fused_score == pytest.approx(1 / 61)           # rank 1, BM25 only
    assert result.hits[0].chunk_id == "c2"  # found by both -> highest
    assert result.config_snapshot()["rrf_k"] == 60
    assert result.config_snapshot()["normalisation"] == "N/A (rank-based)"


def test_zscore_normalisation_is_selectable():
    result = make(normalisation=Z_SCORE).search("query")

    assert result.normalisation == Z_SCORE
    assert result.hits


def test_top_k_limits_the_fused_list_and_pools_are_passed_down():
    bm25 = FakeRetriever(BM25_HITS)
    dense = FakeRetriever(DENSE_HITS)
    retriever = make(bm25=bm25, dense=dense)

    result = retriever.search("query", top_k=2, bm25_top_k=3, dense_top_k=2)

    assert len(result.hits) == 2
    assert bm25.last_top_k == 3
    assert dense.last_top_k == 2


def test_missing_dense_index_degrades_with_a_warning():
    result = make(dense=FakeRetriever([])).search("query")

    assert result.dense_candidates == 0
    assert result.bm25_candidates == 3
    assert any("Dense retrieval returned nothing" in w for w in result.warnings)
    assert all(h.dense_score is None for h in result.hits)


def test_zero_bm25_matches_degrades_with_a_warning():
    result = make(bm25=FakeRetriever([])).search("query")

    assert any("BM25 returned nothing" in w for w in result.warnings)
    assert result.hits[0].chunk_id == "c2"


def test_failing_retriever_is_caught_and_reported():
    result = make(bm25=BrokenRetriever()).search("query")

    assert any("bm25 retrieval failed" in w for w in result.warnings)
    assert result.hits  # dense side still produced results


def test_both_retrievers_empty_gives_empty_result():
    result = make(bm25=FakeRetriever([]), dense=FakeRetriever([])).search("query")

    assert result.is_empty
    assert result.hits == []


def test_empty_query_is_not_retrieved_for():
    result = make().search("   ")

    assert result.is_empty
    assert any("Empty query" in w for w in result.warnings)


def test_missing_retriever_object_is_reported():
    result = HybridRetriever(settings=None, bm25=None, dense=FakeRetriever(DENSE_HITS)).search("q")

    assert any("No bm25 retriever" in w for w in result.warnings)


def test_fuse_is_deterministic_for_tied_scores():
    tied_bm25 = [hit("a", 5.0, 1), hit("b", 5.0, 2)]
    tied_dense = [hit("a", 0.5, 1), hit("b", 0.5, 2)]
    retriever = make(bm25=FakeRetriever(tied_bm25), dense=FakeRetriever(tied_dense))

    first = [h.chunk_id for h in retriever.search("query").hits]
    second = [h.chunk_id for h in retriever.search("query").hits]

    assert first == second == ["a", "b"]  # tie broken by best component rank


def test_unknown_method_and_normalisation_fail_fast():
    with pytest.raises(ValueError, match="fusion method"):
        make(method="magic")
    with pytest.raises(ValueError, match="normalisation"):
        make(normalisation="softmax")


def test_normalise_handles_degenerate_inputs():
    assert normalise([], MIN_MAX) == []
    assert normalise([7.0], MIN_MAX) == [1.0]        # single candidate is not zeroed
    assert normalise([3.0, 3.0], MIN_MAX) == [1.0, 1.0]
    assert normalise([2.0, 2.0], Z_SCORE) == [1.0, 1.0]
