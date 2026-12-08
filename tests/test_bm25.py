"""Stage 5 tests."""

from retrieval.bm25 import BM25Retriever, tokenize


def test_tokenize_lowercases_and_strips_stopwords():
    tokens = tokenize("The TCP protocol is a reliable transport.")
    assert "the" not in tokens
    assert "is" not in tokens
    assert "tcp" in tokens
    assert "reliable" in tokens


def test_tokenize_empty_string():
    assert tokenize("") == []


def make_corpus():
    ids = ["c1", "c2", "c3"]
    docs = [
        "TCP congestion control avoids network collapse using slow start.",
        "Photosynthesis converts light energy into chemical energy in plants.",
        "TCP slow start increases the congestion window exponentially.",
    ]
    metas = [{"doc_id": "d1"}, {"doc_id": "d2"}, {"doc_id": "d1"}]
    return ids, docs, metas


def test_empty_index_returns_no_results():
    retriever = BM25Retriever()
    assert retriever.index_size == 0
    assert retriever.search("tcp congestion", top_k=5) == []


def test_build_and_search_ranks_relevant_chunks_higher():
    retriever = BM25Retriever()
    ids, docs, metas = make_corpus()
    retriever.build_from_corpus(ids, docs, metas)
    assert retriever.index_size == 3

    hits = retriever.search("tcp congestion control slow start", top_k=3)
    assert len(hits) >= 2
    hit_ids = [h.chunk_id for h in hits]
    assert hit_ids[0] in {"c1", "c3"}         # TCP-related chunks should rank above photosynthesis
    assert "c2" not in hit_ids[:1]


def test_search_respects_top_k():
    retriever = BM25Retriever()
    ids, docs, metas = make_corpus()
    retriever.build_from_corpus(ids, docs, metas)
    hits = retriever.search("tcp congestion", top_k=1)
    assert len(hits) == 1


def test_search_with_no_scoreable_query_terms_returns_empty():
    retriever = BM25Retriever()
    ids, docs, metas = make_corpus()
    retriever.build_from_corpus(ids, docs, metas)
    hits = retriever.search("the a of is", top_k=5)  # all stopwords
    assert hits == []


def test_search_for_unrelated_query_does_not_force_matches():
    retriever = BM25Retriever()
    ids, docs, metas = make_corpus()
    retriever.build_from_corpus(ids, docs, metas)
    hits = retriever.search("quantum entanglement superconductor", top_k=5)
    assert hits == []  # zero-score results are dropped, not padded in


def test_hits_carry_rank_and_metadata():
    retriever = BM25Retriever()
    ids, docs, metas = make_corpus()
    retriever.build_from_corpus(ids, docs, metas)
    hits = retriever.search("tcp congestion window", top_k=3)
    assert hits[0].rank == 0
    assert hits[0].metadata["doc_id"] in {"d1"}
    assert all(hits[i].rank == i for i in range(len(hits)))


def test_rebuild_replaces_previous_index():
    # rank_bm25's IDF for a term present in exactly N/2 of the documents comes
    # out to exactly zero (log(N-f+0.5) - log(f+0.5) with N=2, f=1 is log(1.5)-
    # log(1.5)). That is correct BM25 behaviour, not a bug, but it means this
    # test needs a term confined to 1-of-3 documents to get a positive score.
    retriever = BM25Retriever()
    ids, docs, metas = make_corpus()
    retriever.build_from_corpus(ids, docs, metas)
    retriever.build_from_corpus(
        ["x1", "x2", "x3"],
        ["Completely different content about cooking pasta.",
         "A second unrelated document about gardening tools.",
         "A third document about painting walls."],
        [{"doc_id": "dX"}, {"doc_id": "dY"}, {"doc_id": "dZ"}],
    )
    assert retriever.index_size == 3
    assert retriever.search("tcp", top_k=5) == []
    hits = retriever.search("cooking pasta", top_k=5)
    assert len(hits) == 1
    assert hits[0].chunk_id == "x1"
