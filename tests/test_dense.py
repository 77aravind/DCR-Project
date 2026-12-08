"""Stage 6 tests.

These run offline and in milliseconds: the encoder is injected, so no
Sentence Transformers model is ever downloaded or loaded here. That keeps the
suite runnable on a fresh clone and on CI without network access.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from retrieval.dense import DenseRetriever, _l2_normalise

DIM = 24


class FakeEncoder:
    """Deterministic bag-of-words hashing encoder. Same text -> same vector."""

    def __init__(self) -> None:
        self.calls = 0
        self.texts_encoded = 0

    @property
    def name(self) -> str:
        return "fake-hashing-encoder"

    def encode(self, texts):
        self.calls += 1
        self.texts_encoded += len(texts)
        vectors = np.zeros((len(texts), DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                digest = hashlib.md5(token.encode("utf-8")).hexdigest()
                vectors[row, int(digest, 16) % DIM] += 1.0
        return vectors


CORPUS = {
    "ids": ["c1", "c2", "c3"],
    "documents": [
        "photosynthesis converts light energy into chemical energy in chloroplasts",
        "tcp congestion control uses slow start and congestion avoidance",
        "bm25 is a lexical ranking function based on term frequency",
    ],
    "metadatas": [
        {"source_title": "Photosynthesis", "chunk_index": 0},
        {"source_title": "TCP congestion control", "chunk_index": 0},
        {"source_title": "Okapi BM25", "chunk_index": 0},
    ],
}


def build(tmp_path, encoder=None):
    return DenseRetriever(
        settings=None,
        encoder=encoder or FakeEncoder(),
        cache_dir=tmp_path / "embeddings",
        model_name="fake-hashing-encoder",
        default_top_k=5,
    )


def test_rebuild_reports_measured_counts(tmp_path):
    retriever = build(tmp_path)
    report = retriever.rebuild(CORPUS)

    assert report.chunks_indexed == 3
    assert report.newly_embedded == 3
    assert report.reused_from_cache == 0
    assert report.embedding_dim == DIM
    assert retriever.index_size == 3
    assert retriever.embedding_dim == DIM
    assert report.latency_ms["total"] >= 0.0


def test_search_returns_ranked_semantic_matches(tmp_path):
    retriever = build(tmp_path)
    retriever.rebuild(CORPUS)

    hits = retriever.search("congestion control slow start", top_k=3)

    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits[0].chunk_id == "c2"
    assert hits[0].metadata["source_title"] == "TCP congestion control"
    # cosine similarity over non-negative vectors stays in [0, 1]
    assert all(-1.0001 <= h.score <= 1.0001 for h in hits)
    # scores are monotonically non-increasing down the ranking
    assert all(a.score >= b.score for a, b in zip(hits, hits[1:]))


def test_top_k_is_respected_and_clamped(tmp_path):
    retriever = build(tmp_path)
    retriever.rebuild(CORPUS)

    assert len(retriever.search("energy", top_k=1)) == 1
    # asking for more than the corpus holds returns the whole corpus, not an error
    assert len(retriever.search("energy", top_k=50)) == 3
    assert retriever.search("energy", top_k=0) == []


def test_empty_index_and_empty_query_return_nothing(tmp_path):
    retriever = build(tmp_path)

    # never rebuilt
    assert retriever.search("anything") == []
    assert retriever.index_size == 0
    assert retriever.embedding_dim is None
    assert retriever.stats()["embedding_dim"] == "N/A"  # never reported as 0

    retriever.rebuild(CORPUS)
    assert retriever.search("") == []
    assert retriever.search("   ") == []


def test_rebuild_reuses_cached_embeddings_in_memory(tmp_path):
    encoder = FakeEncoder()
    retriever = build(tmp_path, encoder)
    retriever.rebuild(CORPUS)
    encoded_after_first = encoder.texts_encoded

    second = retriever.rebuild(CORPUS)

    assert second.newly_embedded == 0
    assert second.reused_from_cache == 3
    assert encoder.texts_encoded == encoded_after_first  # nothing re-embedded


def test_embedding_cache_persists_across_instances(tmp_path):
    first = build(tmp_path)
    first.rebuild(CORPUS)

    encoder = FakeEncoder()
    second = DenseRetriever(
        settings=None, encoder=encoder, cache_dir=tmp_path / "embeddings",
        model_name="fake-hashing-encoder",
    )
    report = second.rebuild(CORPUS)

    assert report.newly_embedded == 0
    assert report.reused_from_cache == 3
    assert encoder.texts_encoded == 0  # served entirely from the .npz on disk


def test_incremental_corpus_only_embeds_the_new_chunk(tmp_path):
    encoder = FakeEncoder()
    retriever = build(tmp_path, encoder)
    retriever.rebuild(CORPUS)

    grown = {
        "ids": CORPUS["ids"] + ["c4"],
        "documents": CORPUS["documents"] + ["dense retrieval encodes text into vectors"],
        "metadatas": CORPUS["metadatas"] + [{"source_title": "Dense retrieval"}],
    }
    report = retriever.rebuild(grown)

    assert report.chunks_indexed == 4
    assert report.newly_embedded == 1
    assert report.reused_from_cache == 3


def test_accepts_tuple_and_object_corpus_shapes(tmp_path):
    retriever = build(tmp_path)
    tuples = [(cid, doc, meta) for cid, doc, meta in
              zip(CORPUS["ids"], CORPUS["documents"], CORPUS["metadatas"])]

    report = retriever.rebuild(tuples)

    assert report.chunks_indexed == 3
    assert retriever.search("lexical ranking function")[0].chunk_id == "c3"


def test_blank_chunks_are_skipped_not_embedded(tmp_path):
    retriever = build(tmp_path)
    report = retriever.rebuild({
        "ids": ["c1", "blank"],
        "documents": [CORPUS["documents"][0], "   \n  "],
        "metadatas": [{}, {}],
    })

    assert report.chunks_indexed == 1


def test_as_candidates_tags_origin(tmp_path):
    retriever = build(tmp_path)
    retriever.rebuild(CORPUS)

    candidates = retriever.as_candidates("chloroplasts", top_k=2)

    assert [c.origin for c in candidates] == ["dense", "dense"]
    assert candidates[0].rank == 1


def test_dimension_mismatch_is_reported_clearly(tmp_path):
    retriever = build(tmp_path)
    retriever.rebuild(CORPUS)

    class WrongDimEncoder(FakeEncoder):
        def encode(self, texts):
            return np.ones((len(texts), DIM + 5), dtype=np.float32)

    retriever._encoder = WrongDimEncoder()
    with pytest.raises(RuntimeError, match="dimension"):
        retriever.search("anything")


def test_l2_normalise_handles_zero_vectors():
    matrix = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32)

    normalised = _l2_normalise(matrix)

    assert not np.isnan(normalised).any()
    assert np.allclose(np.linalg.norm(normalised[1]), 1.0)
