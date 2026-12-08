"""Stage 15 tests — Comparison Engine."""

from __future__ import annotations

import pytest

from pipelines.comparison import ComparisonEngine, PipelineComparison
from pipelines.dcr_rag import DCRRAGResult
from pipelines.naive_rag import NaiveRAGHit, NaiveRAGResult


def _make_naive_result(
    context_tokens: int = 1200,
    prompt_tokens: int = 1350,
    completion_tokens: int = 250,
    cost_usd: float | None = 0.001600,
    total_latency: float = 4200.0,
    gen_latency: float = 4000.0,
) -> NaiveRAGResult:
    hits = [
        NaiveRAGHit(chunk_id=f"c_{i}", doc_id="d1", text=f"Chunk text {i}", score=0.8, rank=i)
        for i in range(1, 6)
    ]
    return NaiveRAGResult(
        query="What is photosynthesis?",
        answer="Photosynthesis converts light into chemical energy.",
        context="Raw concatenated context text.",
        hits=hits,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        context_tokens=context_tokens,
        latency_ms={"retrieval": total_latency - gen_latency, "generation": gen_latency, "total": total_latency},
        model="test-llm-model",
        cost_usd=cost_usd,
        finish_reason="stop",
    )


def _make_dcr_result(
    context_tokens: int = 300,
    prompt_tokens: int = 450,
    completion_tokens: int = 250,
    cost_usd: float | None = 0.000700,
    total_latency: float = 6500.0,
    gen_latency: float = 2800.0,
) -> DCRRAGResult:
    return DCRRAGResult(
        query="What is photosynthesis?",
        answer="Photosynthesis is light-driven synthesis of glucose.",
        context="Optimized context. [Chunk 1]",
        raw_context="Raw context before DSPy.",
        dspy_context="Optimized context. [Chunk 1]",
        hybrid_hits=[],
        reranked_hits=[],
        optimized_hits=[],
        raw_context_tokens=1200,
        dspy_context_tokens=300,
        final_context_tokens=context_tokens,
        context_tokens=context_tokens,
        token_reduction_tokens=1200 - context_tokens,
        token_reduction_ratio=(1200 - context_tokens) / 1200.0,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        cost_usd=cost_usd,
        model="test-llm-model",
        finish_reason="stop",
        latency_ms={
            "hybrid_search": 150.0,
            "reranking": 500.0,
            "dspy_optimization": 2800.0,
            "compression": 250.0,
            "generation": gen_latency,
            "total": total_latency,
        },
    )


def test_comparison_deltas_and_percentages():
    naive = _make_naive_result(context_tokens=1000, prompt_tokens=1100, completion_tokens=200)
    dcr = _make_dcr_result(context_tokens=250, prompt_tokens=350, completion_tokens=200)

    comp = PipelineComparison(query="test query", naive_result=naive, dcr_result=dcr)

    # Context tokens
    assert comp.naive_context_tokens == 1000
    assert comp.dcr_context_tokens == 250
    assert comp.context_token_delta == 750
    assert comp.context_token_reduction_pct == pytest.approx(75.0)

    # Prompt tokens
    assert comp.naive_prompt_tokens == 1100
    assert comp.dcr_prompt_tokens == 350
    assert comp.prompt_token_delta == 750
    assert comp.prompt_token_reduction_pct == pytest.approx((750 / 1100) * 100.0)

    # Total tokens
    assert comp.naive_total_tokens == 1300
    assert comp.dcr_total_tokens == 550
    assert comp.total_token_delta == 750
    assert comp.total_token_reduction_pct == pytest.approx((750 / 1300) * 100.0)


def test_comparison_unconfigured_pricing_reports_na():
    naive = _make_naive_result(cost_usd=None)
    dcr = _make_dcr_result(cost_usd=None)

    comp = PipelineComparison(query="test", naive_result=naive, dcr_result=dcr)

    assert comp.cost_delta_usd is None
    assert comp.cost_savings_pct is None
    assert comp.cost_delta_display == "N/A"


def test_comparison_configured_pricing_calculates_savings():
    naive = _make_naive_result(cost_usd=0.002000)
    dcr = _make_dcr_result(cost_usd=0.000800)

    comp = PipelineComparison(query="test", naive_result=naive, dcr_result=dcr)

    assert comp.cost_delta_usd == pytest.approx(0.001200)
    assert comp.cost_savings_pct == pytest.approx(60.0)
    assert comp.cost_delta_display == "$0.001200"


def test_comparison_summary_table_structure():
    naive = _make_naive_result()
    dcr = _make_dcr_result()

    comp = PipelineComparison(query="test query", naive_result=naive, dcr_result=dcr)
    table = comp.summary_table()

    assert isinstance(table, list)
    assert len(table) >= 6

    metrics = [row["Metric"] for row in table]
    assert "Context Tokens (tiktoken)" in metrics
    assert "Prompt Tokens (LLM)" in metrics
    assert "Total Tokens" in metrics
    assert "Cost" in metrics
    assert "Total Latency" in metrics


def test_comparison_trade_offs_neutral_reporting():
    """Verify Rule 4: Neutral trade-off reporting, zero winner language."""
    naive = _make_naive_result(total_latency=3000.0, gen_latency=2800.0)
    dcr = _make_dcr_result(total_latency=5500.0, gen_latency=1800.0)

    comp = PipelineComparison(query="test query", naive_result=naive, dcr_result=dcr)
    to = comp.trade_offs()

    assert "context_token_reduction_pct" in to
    assert "context_token_reduction_tokens" in to
    assert "latency_overhead_ms" in to
    assert to["latency_overhead_ms"] == pytest.approx(2500.0)
    assert to["generation_latency_delta_ms"] == pytest.approx(1000.0)

    # Ensure no subjective "winner" keys exist
    for k in to.keys():
        assert "winner" not in k.lower()
        assert "better" not in k.lower()
        assert "beats" not in k.lower()


def test_comparison_serialization_as_dict():
    naive = _make_naive_result()
    dcr = _make_dcr_result()

    comp = PipelineComparison(query="test query", naive_result=naive, dcr_result=dcr)
    d = comp.as_dict()

    assert d["query"] == "test query"
    assert "naive" in d
    assert "dcr" in d
    assert "trade_offs" in d
    assert "summary_table" in d


class FakeNaivePipeline:
    def __init__(self, result: NaiveRAGResult) -> None:
        self.result = result
        self.last_query = None

    def run(self, query: str, **kwargs) -> NaiveRAGResult:
        self.last_query = query
        return self.result


class FakeDCRPipeline:
    def __init__(self, result: DCRRAGResult) -> None:
        self.result = result
        self.last_query = None

    def run(self, query: str, **kwargs) -> DCRRAGResult:
        self.last_query = query
        return self.result


def test_comparison_engine_run_offline():
    naive = _make_naive_result()
    dcr = _make_dcr_result()

    engine = ComparisonEngine(
        naive_pipeline=FakeNaivePipeline(naive),
        dcr_pipeline=FakeDCRPipeline(dcr),
    )

    comp = engine.compare("Explain Photosynthesis", sync_ingest=False)
    assert isinstance(comp, PipelineComparison)
    assert comp.query == "Explain Photosynthesis"
    assert comp.naive_result.answer == naive.answer
    assert comp.dcr_result.answer == dcr.answer
    assert comp.context_token_delta == naive.context_tokens - dcr.final_context_tokens


def test_retrieval_doc_id_isolation():
    from retrieval.bm25 import BM25Retriever
    from retrieval.dense import DenseRetriever

    class FakeEncoder:
        @property
        def name(self):
            return "fake"

        def encode(self, texts):
            import numpy as np
            return np.ones((len(texts), 4), dtype=np.float32)

    bm25 = BM25Retriever()
    dense = DenseRetriever(encoder=FakeEncoder())

    corpus = [
        {"chunk_id": "c1", "text": "photosynthesis in plants", "metadata": {"doc_id": "doc_photo"}},
        {"chunk_id": "c2", "text": "rag retrieval augmented", "metadata": {"doc_id": "doc_rag"}},
        {"chunk_id": "c3", "text": "unrelated tcp window", "metadata": {"doc_id": "doc_tcp"}},
    ]
    bm25.build_from_corpus(["c1", "c2", "c3"], [c["text"] for c in corpus], [c["metadata"] for c in corpus])
    dense.rebuild(corpus)

    # BM25 filtered: must ONLY return c1
    hits_bm25 = bm25.search("photosynthesis", top_k=5, allowed_doc_ids=["doc_photo"])
    assert len(hits_bm25) == 1
    assert hits_bm25[0].chunk_id == "c1"

    # Dense filtered: must ONLY return c1
    hits_dense = dense.search("photosynthesis", top_k=5, allowed_doc_ids=["doc_photo"])
    assert len(hits_dense) == 1
    assert hits_dense[0].chunk_id == "c1"

