"""Stage 9 DSPy context optimizer tests — 100% offline, no network/API calls.

All tests use a FakePredictor or MockLM that transforms context deterministically,
ensuring the test suite runs fast, reproducibly, and without calling any remote API.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

import dspy
import pytest

from config.settings import Settings
from ingestion.pipeline import IngestionPipeline
from optimization.dspy_optimizer import (
    DSPyContextOptimizer,
    DSPyOptimizationResult,
    OptimizedHit,
    QueryContextOptimization,
    _extract_chunk_fields,
    format_context_for_prompt,
)
from reranking.reranker import RerankedHit, RerankResult


# --------------------------------------------------------------------------- #
# Fake Predictor & Mock LM for test isolation
# --------------------------------------------------------------------------- #

class FakePredictor:
    """Deterministic predictor returning a structured, query-focused summary."""

    def __init__(self, response_text: Optional[str] = None) -> None:
        self.response_text = response_text
        self.call_count = 0
        self.last_query = ""
        self.last_retrieved_chunks = ""

    def __call__(self, query: str, retrieved_chunks: str) -> Any:
        self.call_count += 1
        self.last_query = query
        self.last_retrieved_chunks = retrieved_chunks
        if self.response_text is not None:
            text = self.response_text
        else:
            # Deterministic restructuring extracting lines that match query words
            lines = [line.strip() for line in retrieved_chunks.splitlines() if line.strip()]
            q_words = set(query.lower().split())
            relevant = [l for l in lines if any(w in l.lower() for w in q_words)]
            text = f"[Chunk 1] Query-focused summary for '{query}': " + " ".join(relevant[:3])
        return dspy.Prediction(optimized_context=text)


class BrokenPredictor:
    """Simulates an API error (e.g. 429 Rate Limit, timeout, auth failure)."""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def __call__(self, query: str, retrieved_chunks: str) -> Any:
        raise self.exc


def _make_hit(chunk_id: str, text: str, rank: int = 1, score: float = 0.9,
              source_title: str = "Test Doc") -> Dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "rank": rank,
        "score": score,
        "metadata": {"source_title": source_title, "chunk_index": rank},
    }


def _optimizer(predictor: Optional[Any] = None, **kwargs) -> DSPyContextOptimizer:
    pred = predictor or FakePredictor()
    return DSPyContextOptimizer(predictor=pred, **kwargs)


# --------------------------------------------------------------------------- #
# Test 1 – basic happy path: successful context optimization
# --------------------------------------------------------------------------- #

def test_basic_optimization_happy_path():
    candidates = [
        _make_hit("c1", "TCP congestion control avoids collapse by adjusting congestion window.", rank=1),
        _make_hit("c2", "Slow start increases window exponentially during connection ramp-up.", rank=2),
    ]
    pred = FakePredictor(
        response_text="[Chunk 1] TCP adjusts congestion window to avoid collapse. [Chunk 2] Slow start ramps up window."
    )
    opt = _optimizer(predictor=pred)
    result = opt.optimize("TCP congestion", candidates)

    assert result.optimization_applied
    assert result.degraded_reason is None
    assert "[Chunk 1]" in result.optimized_context
    assert result.input_tokens > 0
    assert result.output_tokens > 0
    assert len(result.hits) == 2
    assert result.hits[0].chunk_id == "c1"
    assert result.hits[1].chunk_id == "c2"
    assert result.chunks_referenced == [1, 2]
    assert result.token_reduction_tokens >= 0


# --------------------------------------------------------------------------- #
# Test 2 – empty candidates -> empty result, no crash
# --------------------------------------------------------------------------- #

def test_empty_candidates():
    opt = _optimizer()
    result = opt.optimize("any query", [])
    assert result.hits == []
    assert result.input_chunks == 0
    assert result.is_empty
    assert result.optimization_applied


# --------------------------------------------------------------------------- #
# Test 3 – empty query -> passthrough (degraded), no crash
# --------------------------------------------------------------------------- #

def test_empty_query_degrades():
    candidates = [_make_hit("c1", "some content", rank=1)]
    opt = _optimizer()
    result = opt.optimize("", candidates)
    assert not result.optimization_applied
    assert result.degraded_reason is not None
    assert "empty query" in result.degraded_reason.lower()
    assert result.optimized_context == result.raw_context
    assert result.input_tokens == result.output_tokens


# --------------------------------------------------------------------------- #
# Test 4 – whitespace-only query -> same degraded path
# --------------------------------------------------------------------------- #

def test_whitespace_query_degrades():
    candidates = [_make_hit("c1", "some content", rank=1)]
    opt = _optimizer()
    result = opt.optimize("   ", candidates)
    assert not result.optimization_applied
    assert result.degraded_reason is not None


# --------------------------------------------------------------------------- #
# Test 5 – optimization disabled via settings flag
# --------------------------------------------------------------------------- #

def test_disabled_degrades_to_passthrough():
    candidates = [_make_hit("c1", "first content", rank=1), _make_hit("c2", "second content", rank=2)]
    opt = _optimizer(enabled=False)
    result = opt.optimize("query", candidates)
    assert not result.optimization_applied
    assert "disabled" in (result.degraded_reason or "").lower()
    assert result.optimized_context == result.raw_context


# --------------------------------------------------------------------------- #
# Test 6 – candidates with no text -> passthrough
# --------------------------------------------------------------------------- #

def test_no_text_candidates_degrade():
    candidates = [
        {"chunk_id": "c1", "text": "", "rank": 1, "metadata": {}},
        {"chunk_id": "c2", "text": "   ", "rank": 2, "metadata": {}},
    ]
    opt = _optimizer()
    result = opt.optimize("query", candidates)
    assert not result.optimization_applied
    assert result.degraded_reason is not None


# --------------------------------------------------------------------------- #
# Test 7 – LM failure (generic Exception) -> graceful degradation
# --------------------------------------------------------------------------- #

def test_lm_failure_degrades():
    candidates = [_make_hit("c1", "some content", rank=1)]
    opt = _optimizer(predictor=BrokenPredictor(RuntimeError("API connection reset")))
    result = opt.optimize("query", candidates)
    assert not result.optimization_applied
    assert "RuntimeError" in (result.degraded_reason or "")
    assert result.optimized_context == result.raw_context


# --------------------------------------------------------------------------- #
# Test 8 – Rate Limit (429) simulation -> graceful degradation
# --------------------------------------------------------------------------- #

def test_rate_limit_429_degrades():
    class RateLimitException(Exception):
        pass

    candidates = [_make_hit("c1", "content text", rank=1)]
    opt = _optimizer(predictor=BrokenPredictor(RateLimitException("429 Rate limit exceeded: 30 RPM limit reached")))
    result = opt.optimize("query", candidates)
    assert not result.optimization_applied
    assert "RateLimitException" in (result.degraded_reason or "")
    assert "429" in (result.degraded_reason or "")
    assert result.optimized_context == result.raw_context


# --------------------------------------------------------------------------- #
# Test 9 – Empty or malformed output from LM -> graceful degradation
# --------------------------------------------------------------------------- #

def test_empty_lm_output_degrades():
    candidates = [_make_hit("c1", "content text", rank=1)]
    opt = _optimizer(predictor=FakePredictor(response_text="   "))
    result = opt.optimize("query", candidates)
    assert not result.optimization_applied
    assert "empty" in (result.degraded_reason or "").lower()


# --------------------------------------------------------------------------- #
# Test 10 – format_context_for_prompt helper
# --------------------------------------------------------------------------- #

def test_format_context_for_prompt():
    chunks = [
        {"chunk_id": "c1", "text": "Hello world", "source_title": "Doc A", "rank": 1},
        {"chunk_id": "c2", "text": "Another chunk", "source_title": "Doc B", "rank": 2},
    ]
    formatted = format_context_for_prompt(chunks)
    assert "[Chunk 1] (Source: Doc A, Rank: 1)" in formatted
    assert "Hello world" in formatted
    assert "[Chunk 2] (Source: Doc B, Rank: 2)" in formatted
    assert "Another chunk" in formatted


# --------------------------------------------------------------------------- #
# Test 11 – _extract_chunk_fields handles dicts and objects (RerankedHit)
# --------------------------------------------------------------------------- #

def test_extract_chunk_fields():
    # Dict
    d = {"chunk_id": "d1", "text": "Sample text", "rank": 2, "metadata": {"source_title": "Doc Title"}}
    f1 = _extract_chunk_fields(d, 1)
    assert f1["chunk_id"] == "d1"
    assert f1["text"] == "Sample text"
    assert f1["source_title"] == "Doc Title"
    assert f1["rank"] == 2

    # RerankedHit object
    obj = RerankedHit(
        chunk_id="r1", text="Reranked text", metadata={"source_title": "Rerank Doc"},
        cross_encoder_score=0.95, new_rank=1
    )
    f2 = _extract_chunk_fields(obj, 1)
    assert f2["chunk_id"] == "r1"
    assert f2["text"] == "Reranked text"
    assert f2["source_title"] == "Rerank Doc"
    assert f2["rank"] == 1


# --------------------------------------------------------------------------- #
# Test 12 – stats() method returns expected keys and types
# --------------------------------------------------------------------------- #

def test_stats_shape():
    candidates = [_make_hit("c1", "sample text", rank=1)]
    opt = _optimizer(predictor=FakePredictor(response_text="[Chunk 1] Summary text"))
    result = opt.optimize("sample", candidates)
    s = result.stats()

    for key in (
        "model", "provider", "input_chunks", "input_tokens", "output_tokens",
        "token_reduction_tokens", "token_reduction_ratio", "optimization_applied",
        "degraded_reason", "chunks_cited", "latency_ms"
    ):
        assert key in s, f"Missing key in stats: {key}"
    assert s["chunks_cited"] == 1


# --------------------------------------------------------------------------- #
# Test 13 – Settings integration (OptimizationSettings attributes)
# --------------------------------------------------------------------------- #

def test_settings_integration():
    settings = Settings()
    opt = DSPyContextOptimizer(settings=settings, predictor=FakePredictor())
    desc = opt.describe()
    assert "enabled" in desc
    assert "provider" in desc
    assert "model" in desc
    assert "max_tokens" in desc
    assert "temperature" in desc
    assert "timeout_s" in desc
    assert desc["enabled"] is True


# --------------------------------------------------------------------------- #
# Test 14 – IngestionPipeline.dspy_optimize integration
# --------------------------------------------------------------------------- #

def test_ingestion_pipeline_dspy_optimize_integration(tmp_path):
    from retrieval_gateway.models import RetrievedDocument, SourceMetadata
    from retrieval_gateway.gateway import RetrievalGateway
    from vector_store.chroma_store import ChromaKnowledgeStore
    from vector_store.embedding_functions import DeterministicHashEmbedding
    from ingestion.chunker import TokenAwareChunker
    from retrieval.dense import DenseRetriever
    from reranking.reranker import CrossEncoderReranker
    from tests.test_dense import FakeEncoder
    from tests.test_reranker import KeywordScorer

    LONG_TEXT = (
        "TCP congestion control prevents network collapse under heavy load. "
        "Slow start increases the congestion window exponentially at first, doubling "
        "the number of segments sent for every round trip that completes successfully. "
        "Once a slow start threshold is reached, congestion avoidance takes over and "
        "grows the window linearly instead of exponentially, adding roughly one "
        "segment per round trip to probe available capacity more cautiously. "
        "Fast retransmit reacts to duplicate acknowledgements by resending a segment "
        "before a retransmission timer expires, which shortens recovery time."
    )

    class TestSource:
        name = "TestSource"
        source_type = "test"
        def is_enabled(self): return True
        def fetch(self, query, limit):
            return [RetrievedDocument(
                doc_id="d1",
                text=LONG_TEXT,
                metadata=SourceMetadata(title="TCP Doc", url="", source_type="test", source_name="TestSource")
            )]

    settings = Settings()
    gateway = RetrievalGateway(settings, sources=[TestSource()])
    store = ChromaKnowledgeStore(tmp_path / "chroma_test", "test_col", "cosine", DeterministicHashEmbedding(16))
    fake_opt = DSPyContextOptimizer(
        settings=settings,
        predictor=FakePredictor(response_text="[Chunk 1] Fast retransmit reacts to duplicate acknowledgements.")
    )
    fake_dense = DenseRetriever(settings=settings, encoder=FakeEncoder())
    fake_reranker = CrossEncoderReranker(settings=settings, scorer=KeywordScorer())

    pipeline = IngestionPipeline(
        settings=settings,
        gateway=gateway,
        store=store,
        dense=fake_dense,
        reranker=fake_reranker,
        optimizer=fake_opt,
    )
    pipeline.chunker = TokenAwareChunker(
        chunk_size_tokens=40, overlap_tokens=8, min_chunk_chars=20,
        encoding_name=settings.llm.tokenizer_encoding
    )
    pipeline.ingest("fast retransmit")

    opt_result = pipeline.dspy_optimize("fast retransmit")
    assert isinstance(opt_result, DSPyOptimizationResult)
    assert opt_result.optimization_applied
    assert "[Chunk 1]" in opt_result.optimized_context
