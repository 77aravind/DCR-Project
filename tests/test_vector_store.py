"""Stage 4 tests. Uses a real ephemeral ChromaDB (in-memory-ish, temp dir) and the
deterministic placeholder embedder - no network, no real model download."""

import pytest

from ingestion.chunker import Chunk
from vector_store.chroma_store import ChromaKnowledgeStore
from vector_store.embedding_functions import DeterministicHashEmbedding


def make_chunk(chunk_id, doc_id, text, title="T", url="https://example.com", idx=0):
    return Chunk(chunk_id=chunk_id, doc_id=doc_id, chunk_index=idx, text=text,
                 token_count=len(text.split()), source_title=title, source_url=url,
                 source_type="wikipedia", source_name="Wikipedia (en)", retrieved_at="2026-01-01T00:00:00")


@pytest.fixture
def store(tmp_path):
    return ChromaKnowledgeStore(
        persist_dir=tmp_path / "chroma", collection_name="test_col",
        distance_metric="cosine", embedding_fn=DeterministicHashEmbedding(16), persist=True,
    )


# --------------------------------------------------------------------- #
def test_empty_store_starts_at_zero(store):
    assert store.count() == 0


def test_upsert_inserts_new_chunks(store):
    chunks = [make_chunk("c1", "d1", "TCP congestion control avoids collapse.")]
    report = store.upsert_chunks(chunks)
    assert report.inserted == 1
    assert report.already_present == 0
    assert store.count() == 1


def test_upsert_skips_already_present_without_reembedding(store):
    chunks = [make_chunk("c1", "d1", "TCP congestion control avoids collapse.")]
    store.upsert_chunks(chunks)
    report = store.upsert_chunks(chunks)
    assert report.inserted == 0
    assert report.already_present == 1
    assert report.embedding_latency_ms is None  # no embedding call was made
    assert store.count() == 1


def test_upsert_empty_list_is_a_noop(store):
    report = store.upsert_chunks([])
    assert report.requested == 0
    assert store.count() == 0


def test_existing_ids_reports_correctly(store):
    store.upsert_chunks([make_chunk("c1", "d1", "Some content about TCP.")])
    assert store.existing_ids(["c1", "c2"]) == {"c1"}
    assert store.existing_ids([]) == set()


def test_get_by_ids_returns_text_and_metadata(store):
    store.upsert_chunks([make_chunk("c1", "d1", "Some content about TCP.", title="TCP article")])
    results = store.get_by_ids(["c1"])
    assert results[0]["text"] == "Some content about TCP."
    assert results[0]["metadata"]["source_title"] == "TCP article"
    assert results[0]["metadata"]["doc_id"] == "d1"


def test_query_returns_nearest_chunks(store):
    store.upsert_chunks([
        make_chunk("c1", "d1", "TCP congestion control avoids network collapse."),
        make_chunk("c2", "d1", "Photosynthesis converts light into chemical energy."),
    ])
    hits = store.query("TCP congestion control", top_k=2)
    assert len(hits) == 2
    assert {h.chunk_id for h in hits} == {"c1", "c2"}
    for h in hits:
        assert isinstance(h.distance, float)


def test_query_on_empty_store_returns_empty_list(store):
    assert store.query("anything", top_k=5) == []


def test_query_respects_top_k(store):
    store.upsert_chunks([make_chunk(f"c{i}", "d1", f"Sentence number {i} about TCP.") for i in range(5)])
    hits = store.query("TCP", top_k=2)
    assert len(hits) == 2


def test_metadata_filter_where_clause(store):
    store.upsert_chunks([
        Chunk(chunk_id="c1", doc_id="d1", chunk_index=0, text="TCP content",
              token_count=2, source_title="T1", source_url="https://a.com",
              source_type="wikipedia", source_name="Wikipedia (en)", retrieved_at="t"),
        Chunk(chunk_id="c2", doc_id="d2", chunk_index=0, text="TCP content too",
              token_count=3, source_title="T2", source_url="https://b.com",
              source_type="web", source_name="Web/API (urls)", retrieved_at="t"),
    ])
    hits = store.query("TCP", top_k=5, where={"source_type": "web"})
    assert len(hits) == 1
    assert hits[0].metadata["source_type"] == "web"


def test_all_documents_and_ids_returns_full_corpus(store):
    store.upsert_chunks([make_chunk("c1", "d1", "A"), make_chunk("c2", "d2", "B")])
    corpus = store.all_documents_and_ids()
    assert set(corpus["ids"]) == {"c1", "c2"}
    assert len(corpus["documents"]) == 2


def test_delete_collection_resets_count(store):
    store.upsert_chunks([make_chunk("c1", "d1", "A")])
    assert store.count() == 1
    store.delete_collection()
    assert store.count() == 0


def test_persistence_across_reopen(tmp_path):
    path = tmp_path / "chroma"
    embed_fn = DeterministicHashEmbedding(16)
    store1 = ChromaKnowledgeStore(path, "persist_col", "cosine", embed_fn, persist=True)
    store1.upsert_chunks([make_chunk("c1", "d1", "Persistent content about TCP.")])
    assert store1.count() == 1

    store2 = ChromaKnowledgeStore(path, "persist_col", "cosine", embed_fn, persist=True)
    assert store2.count() == 1  # reopened from disk, not re-created empty
