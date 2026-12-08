"""Stage 14 tests — Optimized DCR pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import pytest

from config.settings import Settings
from llm.client import LLMResponse
from optimization.compressor import CompressionResult
from optimization.dspy_optimizer import DSPyOptimizationResult, OptimizedHit
from pipelines.dcr_rag import DCRRAGPipeline, DCRRAGResult
from reranking.reranker import RerankResult, RerankedHit
from retrieval.hybrid import HybridHit, HybridResult


@dataclass
class FakeHybridRetriever:
    hits: List[HybridHit]

    def search(self, query: str, top_k: Optional[int] = None) -> HybridResult:
        limit = top_k or len(self.hits)
        return HybridResult(hits=self.hits[:limit])


@dataclass
class FakeReranker:
    hits: List[RerankedHit]
    applied: bool = True
    reason: Optional[str] = None

    def rerank(self, query: str, candidates: Any, top_k: Optional[int] = None) -> RerankResult:
        limit = top_k or len(self.hits)
        return RerankResult(
            hits=self.hits[:limit],
            reranking_applied=self.applied,
            degraded_reason=self.reason,
        )


@dataclass
class FakeDSPyOptimizer:
    opt_context: str = "DSPy optimized context summary. [Chunk 1]"
    raw_context: str = "Raw context from candidate chunks."
    applied: bool = True
    reason: Optional[str] = None

    def optimize(self, query: str, candidates: Any) -> DSPyOptimizationResult:
        hits = [
            OptimizedHit(
                chunk_id=getattr(c, "chunk_id", f"c_{i}"),
                original_rank=i,
                source_title="Source",
                text=getattr(c, "text", ""),
                token_count=10,
            )
            for i, c in enumerate(candidates, start=1)
        ]
        return DSPyOptimizationResult(
            query=query,
            raw_context=self.raw_context,
            optimized_context=self.opt_context,
            hits=hits,
            optimization_applied=self.applied,
            degraded_reason=self.reason,
        )


@dataclass
class FakeCompressor:
    compressed_text: str = "Compressed context output. [Chunk 1]"
    applied: bool = True
    reason: Optional[str] = None

    def compress(self, query: str, context: str, token_budget: Optional[int] = None) -> CompressionResult:
        return CompressionResult(
            query=query,
            original_text=context,
            compressed_text=self.compressed_text if self.applied else context,
            strategy="query_aware_sentence",
            token_budget=token_budget or 1200,
            compression_applied=self.applied,
            degraded_reason=self.reason,
        )


class FakeLLMClient:
    def __init__(self, answer: str = "DCR generates a factual answer.") -> None:
        self.answer = answer
        self.last_system = None
        self.last_user = None

    def complete(self, system: str, user: str, temperature=None, max_tokens=None) -> LLMResponse:
        self.last_system = system
        self.last_user = user
        return LLMResponse(
            answer=self.answer,
            prompt_tokens=30,
            completion_tokens=12,
            total_tokens=42,
            prompt_tokens_tiktoken=28,
            latency_ms=95.0,
            model="test-llm-model",
            cost_usd=0.00003,
            finish_reason="stop",
        )


def _make_hybrid_hits() -> List[HybridHit]:
    return [
        HybridHit(
            chunk_id="ch_1",
            text="TCP congestion control avoids network collapse.",
            metadata={"source_title": "TCP"},
            fused_score=0.92,
            rank=1,
            bm25_score=4.2,
            dense_score=0.88,
        ),
        HybridHit(
            chunk_id="ch_2",
            text="Slow start doubles the congestion window every RTT.",
            metadata={"source_title": "TCP"},
            fused_score=0.85,
            rank=2,
            bm25_score=3.8,
            dense_score=0.81,
        ),
    ]


def _make_rerank_hits() -> List[RerankedHit]:
    return [
        RerankedHit(
            chunk_id="ch_1",
            text="TCP congestion control avoids network collapse.",
            metadata={"source_title": "TCP"},
            cross_encoder_score=2.85,
            new_rank=1,
            original_score=0.92,
            original_rank=1,
        ),
        RerankedHit(
            chunk_id="ch_2",
            text="Slow start doubles the congestion window every RTT.",
            metadata={"source_title": "TCP"},
            cross_encoder_score=2.10,
            new_rank=2,
            original_score=0.85,
            original_rank=2,
        ),
    ]


def test_dcr_rag_prompt_construction():
    pipeline = DCRRAGPipeline(
        hybrid_retriever=FakeHybridRetriever([]),
        reranker=FakeReranker([]),
        optimizer=FakeDSPyOptimizer(),
        compressor=FakeCompressor(),
        llm_client=FakeLLMClient(),
    )

    empty_prompt = pipeline.build_user_prompt("What is X?", "")
    assert "No context available" in empty_prompt
    assert "Question: What is X?" in empty_prompt

    full_prompt = pipeline.build_user_prompt("How does TCP work?", "Optimized context.")
    assert "Context information is below." in full_prompt
    assert "Optimized context." in full_prompt
    assert "answer the question: How does TCP work?" in full_prompt


def test_dcr_rag_run_pipeline_offline():
    hybrid_hits = _make_hybrid_hits()
    rerank_hits = _make_rerank_hits()

    pipeline = DCRRAGPipeline(
        hybrid_retriever=FakeHybridRetriever(hybrid_hits),
        reranker=FakeReranker(rerank_hits),
        optimizer=FakeDSPyOptimizer(
            opt_context="Structured TCP summary. [Chunk 1]",
            raw_context="Raw candidates text",
        ),
        compressor=FakeCompressor(compressed_text="Final compressed TCP summary. [Chunk 1]"),
        llm_client=FakeLLMClient(answer="TCP uses AIMD and slow start."),
    )

    res = pipeline.run("Explain TCP congestion control", candidate_k=10, rerank_top_k=5)

    assert isinstance(res, DCRRAGResult)
    assert res.query == "Explain TCP congestion control"
    assert res.answer == "TCP uses AIMD and slow start."
    assert res.context == "Final compressed TCP summary. [Chunk 1]"
    assert res.dspy_context == "Structured TCP summary. [Chunk 1]"
    assert len(res.hybrid_hits) == 2
    assert len(res.reranked_hits) == 2
    assert res.prompt_tokens == 30
    assert res.completion_tokens == 12
    assert res.total_tokens == 42
    assert res.cost_usd == 0.00003
    assert res.cost_display == "$0.000030"
    assert "total" in res.latency_ms
    assert "hybrid_search" in res.latency_ms
    assert "reranking" in res.latency_ms
    assert "dspy_optimization" in res.latency_ms
    assert "compression" in res.latency_ms
    assert "generation" in res.latency_ms


def test_dcr_rag_token_reduction_calculation():
    raw_text = "This is a very long text with many words repeated to simulate uncompressed raw chunks retrieved from multiple candidate passages in Stage 7 and Stage 8."
    opt_text = "Short summary."
    comp_text = "Short summary."

    pipeline = DCRRAGPipeline(
        hybrid_retriever=FakeHybridRetriever(_make_hybrid_hits()),
        reranker=FakeReranker(_make_rerank_hits()),
        optimizer=FakeDSPyOptimizer(opt_context=opt_text, raw_context=raw_text),
        compressor=FakeCompressor(compressed_text=comp_text),
        llm_client=FakeLLMClient(),
    )

    res = pipeline.run("query")
    assert res.raw_context_tokens > res.final_context_tokens
    assert res.token_reduction_tokens == res.raw_context_tokens - res.final_context_tokens
    assert res.token_reduction_ratio is not None
    assert 0.0 < res.token_reduction_ratio <= 1.0


def test_dcr_rag_empty_candidates_warning():
    pipeline = DCRRAGPipeline(
        hybrid_retriever=FakeHybridRetriever([]),
        reranker=FakeReranker([]),
        optimizer=FakeDSPyOptimizer(opt_context="", raw_context=""),
        compressor=FakeCompressor(compressed_text=""),
        llm_client=FakeLLMClient(answer="I have no context to answer."),
    )

    res = pipeline.run("What is quantum entanglement?")
    assert res.is_empty_context is True
    assert any("empty candidate pool" in w.lower() for w in res.warnings)


def test_dcr_rag_degraded_reasons_preserved():
    pipeline = DCRRAGPipeline(
        hybrid_retriever=FakeHybridRetriever(_make_hybrid_hits()),
        reranker=FakeReranker(_make_rerank_hits(), applied=False, reason="Scorer connection error"),
        optimizer=FakeDSPyOptimizer(applied=False, reason="LLM rate limit 429"),
        compressor=FakeCompressor(applied=False, reason="Budget already satisfied"),
        llm_client=FakeLLMClient(),
    )

    res = pipeline.run("query")
    assert res.degraded_reasons.get("reranking") == "Scorer connection error"
    assert res.degraded_reasons.get("dspy_optimization") == "LLM rate limit 429"
    assert res.degraded_reasons.get("compression") == "Budget already satisfied"


def test_dcr_rag_as_dict_serializable():
    pipeline = DCRRAGPipeline(
        hybrid_retriever=FakeHybridRetriever(_make_hybrid_hits()),
        reranker=FakeReranker(_make_rerank_hits()),
        optimizer=FakeDSPyOptimizer(),
        compressor=FakeCompressor(),
        llm_client=FakeLLMClient(),
    )

    res = pipeline.run("query")
    d = res.as_dict()

    assert d["query"] == "query"
    assert "answer" in d
    assert "raw_context_tokens" in d
    assert "final_context_tokens" in d
    assert "token_reduction_tokens" in d
    assert "latency_ms" in d
    assert "config" in d
