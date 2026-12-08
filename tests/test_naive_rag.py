"""Stage 13 tests — Naive RAG baseline pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest

from config.settings import Settings
from llm.client import LLMResponse
from pipelines.naive_rag import NaiveRAGHit, NaiveRAGPipeline, NaiveRAGResult


@dataclass
class FakeHit:
    chunk_id: str
    text: str
    score: float
    rank: int = 1
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {"doc_id": "doc_" + self.chunk_id}


class FakeRetriever:
    def __init__(self, hits: List[FakeHit]) -> None:
        self.hits = hits
        self.last_query = None
        self.last_top_k = None

    def search(self, query: str, top_k: int = 5) -> List[FakeHit]:
        self.last_query = query
        self.last_top_k = top_k
        return self.hits[:top_k]


class FakeLLMClient:
    def __init__(self, answer: str = "TCP uses slow start and congestion avoidance.") -> None:
        self.answer = answer
        self.last_system = None
        self.last_user = None

    def complete(self, system: str, user: str, temperature=None, max_tokens=None) -> LLMResponse:
        self.last_system = system
        self.last_user = user
        return LLMResponse(
            answer=self.answer,
            prompt_tokens=45,
            completion_tokens=15,
            total_tokens=60,
            prompt_tokens_tiktoken=42,
            latency_ms=120.5,
            model="test-llm-model",
            cost_usd=0.00005,
            finish_reason="stop",
        )


def test_naive_rag_hit_conversion():
    hit = FakeHit(chunk_id="chunk_101", text="Sample chunk text", score=0.88, metadata={"doc_id": "d1"})
    rag_hit = NaiveRAGHit.from_hit(hit, rank=1)

    assert rag_hit.chunk_id == "chunk_101"
    assert rag_hit.doc_id == "d1"
    assert rag_hit.text == "Sample chunk text"
    assert rag_hit.score == 0.88
    assert rag_hit.rank == 1


def test_naive_rag_format_context():
    hits = [
        NaiveRAGHit(chunk_id="c1", doc_id="d1", text="First chunk content.", score=0.9, rank=1),
        NaiveRAGHit(chunk_id="c2", doc_id="d2", text="Second chunk content.", score=0.7, rank=2),
    ]
    pipeline = NaiveRAGPipeline(retriever=FakeRetriever(hits), llm_client=FakeLLMClient())
    context = pipeline.format_context(hits)

    assert "[Chunk 1 | ID: c1]" in context
    assert "First chunk content." in context
    assert "[Chunk 2 | ID: c2]" in context
    assert "Second chunk content." in context


def test_naive_rag_prompt_construction():
    pipeline = NaiveRAGPipeline(retriever=FakeRetriever([]), llm_client=FakeLLMClient())

    empty_prompt = pipeline.build_user_prompt("What is X?", "")
    assert "No context available" in empty_prompt
    assert "Question: What is X?" in empty_prompt

    full_prompt = pipeline.build_user_prompt("What is TCP?", "TCP context details")
    assert "TCP context details" in full_prompt
    assert "answer the question: What is TCP?" in full_prompt


def test_naive_rag_run_pipeline():
    hits = [
        FakeHit(chunk_id="c1", text="Slow start exponential growth", score=0.95),
        FakeHit(chunk_id="c2", text="Congestion avoidance linear growth", score=0.85),
    ]
    retriever = FakeRetriever(hits)
    llm = FakeLLMClient()
    pipeline = NaiveRAGPipeline(retriever=retriever, llm_client=llm)

    result = pipeline.run("Explain TCP congestion control", top_k=2)

    assert isinstance(result, NaiveRAGResult)
    assert result.query == "Explain TCP congestion control"
    assert result.answer == "TCP uses slow start and congestion avoidance."
    assert len(result.hits) == 2
    assert retriever.last_top_k == 2
    assert result.prompt_tokens == 45
    assert result.completion_tokens == 15
    assert result.total_tokens == 60
    assert result.context_tokens > 0
    assert result.cost_usd == 0.00005
    assert result.cost_display == "$0.000050"
    assert not result.is_empty_context
    assert "retrieval" in result.latency_ms
    assert "generation" in result.latency_ms
    assert "total" in result.latency_ms

    serial = result.as_dict()
    assert serial["num_hits"] == 2
    assert serial["config"]["pipeline"] == "naive_rag"


def test_naive_rag_empty_retrieval_warning():
    retriever = FakeRetriever([])
    llm = FakeLLMClient(answer="I do not have enough context.")
    pipeline = NaiveRAGPipeline(retriever=retriever, llm_client=llm)

    result = pipeline.run("Unknown concept", top_k=5)

    assert result.is_empty_context
    assert len(result.hits) == 0
    assert any("0 chunks" in w for w in result.warnings)
    assert result.answer == "I do not have enough context."
