"""Stage 3-5 integration test: gateway -> chunk -> ChromaDB -> BM25, in one call."""

from retrieval_gateway.models import RetrievedDocument, SourceMetadata

from ingestion.pipeline import IngestionPipeline
from retrieval_gateway.gateway import RetrievalGateway


class StubSource:
    name = "StubWiki"
    source_type = "stub"

    def __init__(self, text):
        self.text = text

    def is_enabled(self):
        return True

    def fetch(self, query, limit):
        return [RetrievedDocument(
            doc_id="stub_doc_1", text=self.text,
            metadata=SourceMetadata(title="Stub Article", url="https://example.com/stub",
                                    source_type="stub", source_name="StubWiki"))]


def make_pipeline(tmp_path, text):
    from config.settings import Settings
    settings = Settings()
    gateway = RetrievalGateway(settings, sources=[StubSource(text)])
    pipeline = IngestionPipeline(settings=settings, gateway=gateway)
    # Force an isolated store per test so runs don't share state via lru_cache paths.
    from vector_store.chroma_store import ChromaKnowledgeStore
    from vector_store.embedding_functions import DeterministicHashEmbedding
    pipeline.store = ChromaKnowledgeStore(
        tmp_path / "chroma", "test_pipeline_col", "cosine", DeterministicHashEmbedding(16))
    # A small chunk_size forces LONG_TEXT to split into several chunks. With a
    # single-chunk corpus, BM25's IDF for every term is mathematically negative
    # (a term "in every document" of a 1-document corpus is, correctly,
    # non-discriminative) - so a realistic multi-chunk corpus is required for
    # this fixture, not a special case in the retriever.
    from ingestion.chunker import TokenAwareChunker
    pipeline.chunker = TokenAwareChunker(
        chunk_size_tokens=40, overlap_tokens=8, min_chunk_chars=20,
        encoding_name=settings.llm.tokenizer_encoding)
    pipeline._refresh_bm25()
    return pipeline


LONG_TEXT = (
    "TCP congestion control prevents network collapse under heavy load. "
    "Slow start increases the congestion window exponentially at first, doubling "
    "the number of segments sent for every round trip that completes successfully. "
    "Once a slow start threshold is reached, congestion avoidance takes over and "
    "grows the window linearly instead of exponentially, adding roughly one "
    "segment per round trip to probe available capacity more cautiously. "
    "Fast retransmit reacts to duplicate acknowledgements by resending a segment "
    "before a retransmission timer expires, which shortens recovery time. "
    "Fast recovery then avoids returning all the way to slow start after a single "
    "lost segment, instead halving the window and resuming linear growth. "
    "Modern variants such as Cubic and BBR replace the linear growth rule with "
    "different models of available bandwidth and queueing delay on the path. "
    "Explicit congestion notification lets routers mark packets instead of "
    "dropping them, giving senders an earlier signal of incipient congestion."
)


def test_ingest_populates_store_and_bm25(tmp_path):
    pipeline = make_pipeline(tmp_path, LONG_TEXT)
    result = pipeline.ingest("TCP congestion control")

    assert not result.is_empty
    assert result.chunks_produced > 0
    assert result.upsert_report.inserted == result.chunks_produced
    assert result.bm25_index_size == result.chunks_produced
    assert pipeline.store.count() == result.chunks_produced
    assert "gateway" in result.latency_ms
    assert "chunking" in result.latency_ms


def test_ingest_is_idempotent_on_repeat_query(tmp_path):
    pipeline = make_pipeline(tmp_path, LONG_TEXT)
    first = pipeline.ingest("TCP congestion control")
    second = pipeline.ingest("TCP congestion control")

    assert second.upsert_report.inserted == 0
    assert second.upsert_report.already_present == first.chunks_produced
    assert pipeline.store.count() == first.chunks_produced  # no duplicate growth


def test_ingest_result_is_searchable_via_bm25(tmp_path):
    # "congestion" and "window" each happen to appear in exactly half of this
    # fixture's 6 chunks, which is the one case where this IDF formula is
    # mathematically exactly zero (see retrieval/bm25.py's design notes and
    # tests/test_bm25.py). Query on terms confined to a single chunk instead,
    # which is the realistic case this feature is meant to serve.
    pipeline = make_pipeline(tmp_path, LONG_TEXT)
    pipeline.ingest("TCP congestion control")
    hits = pipeline.bm25.search("fast retransmit duplicate acknowledgements", top_k=3)
    assert len(hits) > 0
    assert "retransmit" in hits[0].text.lower()


def test_ingest_result_is_searchable_via_vector_store(tmp_path):
    pipeline = make_pipeline(tmp_path, LONG_TEXT)
    pipeline.ingest("TCP congestion control")
    hits = pipeline.store.query("fast retransmit packet loss", top_k=3)
    assert len(hits) > 0


def test_empty_gateway_result_produces_no_chunks(tmp_path):
    class EmptySource(StubSource):
        def fetch(self, query, limit):
            return []

    from config.settings import Settings
    settings = Settings()
    gateway = RetrievalGateway(settings, sources=[EmptySource("")])
    pipeline = IngestionPipeline(settings=settings, gateway=gateway)
    from vector_store.chroma_store import ChromaKnowledgeStore
    from vector_store.embedding_functions import DeterministicHashEmbedding
    pipeline.store = ChromaKnowledgeStore(
        tmp_path / "chroma2", "test_pipeline_col2", "cosine", DeterministicHashEmbedding(16))

    result = pipeline.ingest("nonsense query with no results")
    assert result.is_empty
    assert result.chunks_produced == 0
    assert result.upsert_report is None
