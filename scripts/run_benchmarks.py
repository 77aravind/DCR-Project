"""Stage 21 — Batch Experiment & Benchmark Runner.

Runs controlled side-by-side benchmark evaluations across a standardized set
of scientific queries, recording token reductions, latencies, LLM decoding times,
and RAGAS scores directly into SQLite storage.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import get_settings
from evaluation.ragas_evaluator import RagasEvaluator
from pipelines.comparison import ComparisonEngine
from storage.experiment_store import ExperimentStore

BENCHMARK_QUERIES = [
    "Explain how TCP congestion control works.",
    "Describe the process of photosynthesis in plants.",
    "What are the foundational principles of quantum mechanics?",
    "How does neural network backpropagation calculate gradients?",
    "What is the role of mitochondria in cellular respiration?",
]


def run_benchmarks(queries: list[str], eval_ragas: bool = False) -> None:
    settings = get_settings()
    engine = ComparisonEngine(settings=settings)
    store = ExperimentStore(settings=settings)
    evaluator = RagasEvaluator(settings=settings) if eval_ragas else None

    print(f"\n=======================================================")
    print(f" DCR Research Benchmark Runner — {len(queries)} Queries")
    print(f" LLM: {settings.llm.provider} / {settings.llm.model}")
    print(f" SQLite DB: {store.db_path}")
    print(f"=======================================================\n")

    for idx, query in enumerate(queries, 1):
        print(f"[{idx}/{len(queries)}] Running: '{query}'...")
        try:
            comparison = engine.compare(query=query, sync_ingest=True)
            ragas_scores = None

            if evaluator is not None:
                print("  -> Computing RAGAS evaluation metrics...")
                ragas_res = evaluator.evaluate_comparison(comparison)
                ragas_scores = ragas_res.as_dict()
                print(f"     Faithfulness: Naive={ragas_res.naive_faithfulness} DCR={ragas_res.dcr_faithfulness}")
                print(f"     Relevance:    Naive={ragas_res.naive_answer_relevance} DCR={ragas_res.dcr_answer_relevance}")

            exp_id = store.save_comparison(comparison, ragas_scores=ragas_scores)
            
            ctx_pct = comparison.context_token_reduction_pct
            tot_delta = comparison.total_token_delta
            speedup = comparison.naive_generation_latency_ms - comparison.dcr_generation_latency_ms

            print(f"  -> Saved Exp #{exp_id}:")
            print(f"     Context Tokens: Naive={comparison.naive_context_tokens} -> DCR={comparison.dcr_context_tokens} ({ctx_pct:.1f}% reduction)")
            print(f"     Total Saved:    {tot_delta} tokens")
            print(f"     Overhead:       {comparison.latency_overhead_ms:+.0f} ms | LLM Speedup: {speedup:+.0f} ms\n")

        except Exception as exc:
            print(f"  [ERROR] Failed to run query '{query}': {exc}\n")

    print("Benchmark complete! Computing aggregate statistics...")
    stats = store.aggregate_statistics()
    print(f"Total Stored Runs:       {stats['count']}")
    print(f"Avg Context Reduction:   {stats['avg_context_reduction_pct']}%")
    print(f"Avg Total Tokens Saved:  {stats['avg_total_tokens_saved']}")
    print(f"Avg Latency Overhead:    {stats['avg_latency_overhead_ms']} ms")
    print(f"Avg LLM Speedup:         {stats['avg_generation_speedup_ms']} ms")
    if stats.get("avg_ragas_dcr_faithfulness") is not None:
        print(f"Avg Baseline Faithfulness: {stats['avg_ragas_naive_faithfulness']}")
        print(f"Avg DCR Faithfulness:      {stats['avg_ragas_dcr_faithfulness']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run DCR benchmark evaluation.")
    parser.add_argument("--eval-ragas", action="store_true", help="Run RAGAS evaluation on each query")
    parser.add_argument("--query", type=str, default=None, help="Optional single query override")
    args = parser.parse_args()

    queries = [args.query] if args.query else BENCHMARK_QUERIES
    run_benchmarks(queries=queries, eval_ragas=args.eval_ragas)
