"""Stage 17 tests — Experiment Storage (SQLite)."""

from __future__ import annotations

import tempfile
from pathlib import Path
import pytest

from pipelines.comparison import PipelineComparison
from pipelines.dcr_rag import DCRRAGResult
from pipelines.naive_rag import NaiveRAGHit, NaiveRAGResult
from storage.experiment_store import ExperimentStore


def _make_dummy_comparison(query: str = "What is quantum mechanics?") -> PipelineComparison:
    naive_hits = [
        NaiveRAGHit(chunk_id=f"nc_{i}", doc_id="nd1", text=f"Naive text {i}", score=0.8, rank=i)
        for i in range(1, 4)
    ]
    naive = NaiveRAGResult(
        query=query,
        answer="Naive answer about quantum mechanics.",
        context="Naive context text.",
        hits=naive_hits,
        prompt_tokens=1000,
        completion_tokens=200,
        total_tokens=1200,
        context_tokens=900,
        latency_ms={"total": 2500.0, "generation": 2000.0},
        model="gpt-4o-mini",
        cost_usd=0.0015,
        finish_reason="stop",
    )
    dcr = DCRRAGResult(
        query=query,
        answer="DCR answer about quantum mechanics.",
        context="DCR context text.",
        raw_context="Raw context",
        dspy_context="DSPy context",
        hybrid_hits=[],
        reranked_hits=[],
        optimized_hits=[],
        raw_context_tokens=900,
        dspy_context_tokens=300,
        final_context_tokens=250,
        context_tokens=250,
        token_reduction_tokens=650,
        token_reduction_ratio=650 / 900.0,
        prompt_tokens=350,
        completion_tokens=200,
        total_tokens=550,
        cost_usd=0.0006,
        model="gpt-4o-mini",
        finish_reason="stop",
        latency_ms={"total": 3100.0, "generation": 1200.0},
    )
    return PipelineComparison(query=query, naive_result=naive, dcr_result=dcr)


def test_experiment_store_crud():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_exp.sqlite3"
        store = ExperimentStore(db_path=db_path)

        assert store.count() == 0

        # Save experiment
        comp = _make_dummy_comparison()
        exp_id = store.save_comparison(
            comp,
            ragas_scores={"naive_faithfulness": 0.85, "dcr_faithfulness": 0.95},
        )
        assert exp_id > 0
        assert store.count() == 1

        # Fetch experiment
        item = store.get_experiment(exp_id)
        assert item is not None
        assert item["query"] == "What is quantum mechanics?"
        assert item["naive_context_tokens"] == 900
        assert item["dcr_context_tokens"] == 250
        assert item["context_token_delta"] == 650
        assert item["ragas_naive_faithfulness"] == pytest.approx(0.85)
        assert item["ragas_dcr_faithfulness"] == pytest.approx(0.95)

        # List experiments
        items = store.list_experiments()
        assert len(items) == 1
        assert items[0]["id"] == exp_id

        # Aggregates
        stats = store.aggregate_statistics()
        assert stats["count"] == 1
        assert stats["avg_context_reduction_pct"] > 0
        assert stats["avg_ragas_dcr_faithfulness"] == pytest.approx(0.95)

        # Delete experiment
        deleted = store.delete_experiment(exp_id)
        assert deleted is True
        assert store.count() == 0

        # Test update_ragas_scores and exports
        exp_id2 = store.save_comparison(comp)
        assert exp_id2 > 0
        updated = store.update_ragas_scores(exp_id2, {
            "naive_faithfulness": 0.77,
            "dcr_faithfulness": 0.88,
            "naive_answer_relevance": 0.80,
            "dcr_answer_relevance": 0.90,
        })
        assert updated is True

        item2 = store.get_experiment(exp_id2)
        assert item2["ragas_naive_faithfulness"] == pytest.approx(0.77)
        assert item2["ragas_dcr_faithfulness"] == pytest.approx(0.88)

        csv_str = store.export_csv()
        assert "What is quantum mechanics?" in csv_str
        assert "naive_context_tokens" in csv_str

        jsonl_str = store.export_jsonl()
        assert "What is quantum mechanics?" in jsonl_str
        assert "naive_context_tokens" in jsonl_str

        cleared = store.clear_all()
        assert cleared == 1
        assert store.count() == 0

