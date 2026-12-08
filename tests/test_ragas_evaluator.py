"""Stage 16 tests — RAGAS Evaluator."""

from __future__ import annotations

import pytest

from evaluation.ragas_evaluator import RagasEvaluationResult, RagasEvaluator
from pipelines.comparison import PipelineComparison
from pipelines.dcr_rag import DCRRAGResult
from pipelines.naive_rag import NaiveRAGResult


def test_ragas_result_deltas():
    res = RagasEvaluationResult(
        query="Test query",
        naive_faithfulness=0.80,
        naive_answer_relevance=0.85,
        dcr_faithfulness=0.92,
        dcr_answer_relevance=0.95,
        evaluation_applied=True,
    )
    assert res.faithfulness_delta == pytest.approx(0.12)
    assert res.answer_relevance_delta == pytest.approx(0.10)

    rows = res.summary_table()
    assert len(rows) == 2
    assert "Faithfulness" in rows[0]["RAGAS Metric"]
    assert "0.800" in rows[0]["Naive RAG (Baseline)"]
    assert "0.920" in rows[0]["Optimized DCR"]
    assert "+0.120" in rows[0]["Delta (DCR - Naive)"]


def test_ragas_evaluator_degrades_gracefully_when_no_api_key(monkeypatch):
    from config.settings import Settings
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    settings = Settings()

    evaluator = RagasEvaluator(settings=settings)
    naive = NaiveRAGResult(
        query="q", answer="a", context="c", hits=[],
        prompt_tokens=10, completion_tokens=10, total_tokens=20, context_tokens=10,
        cost_usd=None, latency_ms={}, model="m", finish_reason="stop"
    )
    dcr = DCRRAGResult(
        query="q", answer="a", context="c", raw_context="rc", dspy_context="dc",
        hybrid_hits=[], reranked_hits=[], optimized_hits=[],
        raw_context_tokens=10, dspy_context_tokens=10, final_context_tokens=10,
        context_tokens=10, token_reduction_tokens=0, token_reduction_ratio=0.0,
        prompt_tokens=10, completion_tokens=10, total_tokens=20, cost_usd=None,
        model="m", finish_reason="stop", latency_ms={}
    )
    comp = PipelineComparison(query="q", naive_result=naive, dcr_result=dcr)

    res = evaluator.evaluate_comparison(comp)
    assert res.evaluation_applied is False
    assert "LLM_API_KEY" in res.degraded_reason
