"""Stage 15 — Comparison Engine.

Architecture & Research Integrity
----------------------------------
The Comparison Engine provides direct, controlled side-by-side evaluation of:
    1. Naive RAG Baseline (Stage 13)
    2. Optimized DCR Pipeline (Stage 14)

Both pipelines operate against the exact same research query, with:
- The exact same underlying LLM provider, model, decoding temperature, and max tokens.
- The exact same system prompt.
- The exact same tiktoken tokenizer encoding.
- The exact same corpus/cache state.

Research Rules Enforced:
1. Every delta is an arithmetic subtraction of measured numbers; never fabricated.
2. If pricing is unconfigured, cost delta is reported as N/A, never $0.00.
3. Reports objective trade-offs; NEVER uses winner/loser language ("winner", "superior", "beats").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config.settings import Settings, get_settings
from ingestion.pipeline import IngestionPipeline
from llm.client import LLMClient
from llm.token_counter import TokenCounter
from pipelines.dcr_rag import DCRRAGPipeline, DCRRAGResult
from pipelines.naive_rag import NaiveRAGPipeline, NaiveRAGResult
from utils.helpers import Stopwatch


@dataclass
class PipelineComparison:
    """Side-by-side comparative analysis of Naive RAG vs Optimized DCR."""

    query: str
    naive_result: NaiveRAGResult
    dcr_result: DCRRAGResult

    # Context Token Comparison
    @property
    def naive_context_tokens(self) -> int:
        return self.naive_result.context_tokens

    @property
    def dcr_context_tokens(self) -> int:
        return self.dcr_result.final_context_tokens

    @property
    def context_token_delta(self) -> int:
        """Naive context tokens minus DCR context tokens (positive = DCR used fewer tokens)."""
        return self.naive_context_tokens - self.dcr_context_tokens

    @property
    def context_token_reduction_pct(self) -> Optional[float]:
        if self.naive_context_tokens <= 0:
            return None
        return (self.context_token_delta / float(self.naive_context_tokens)) * 100.0

    # Prompt Token Comparison
    @property
    def naive_prompt_tokens(self) -> int:
        return self.naive_result.prompt_tokens

    @property
    def dcr_prompt_tokens(self) -> int:
        return self.dcr_result.prompt_tokens

    @property
    def prompt_token_delta(self) -> int:
        return self.naive_prompt_tokens - self.dcr_prompt_tokens

    @property
    def prompt_token_reduction_pct(self) -> Optional[float]:
        if self.naive_prompt_tokens <= 0:
            return None
        return (self.prompt_token_delta / float(self.naive_prompt_tokens)) * 100.0

    # Total Token Comparison
    @property
    def naive_total_tokens(self) -> int:
        return self.naive_result.total_tokens

    @property
    def dcr_total_tokens(self) -> int:
        return self.dcr_result.total_tokens

    @property
    def total_token_delta(self) -> int:
        return self.naive_total_tokens - self.dcr_total_tokens

    @property
    def total_token_reduction_pct(self) -> Optional[float]:
        if self.naive_total_tokens <= 0:
            return None
        return (self.total_token_delta / float(self.naive_total_tokens)) * 100.0

    # Cost Comparison
    @property
    def naive_cost_usd(self) -> Optional[float]:
        return self.naive_result.cost_usd

    @property
    def dcr_cost_usd(self) -> Optional[float]:
        return self.dcr_result.cost_usd

    @property
    def cost_delta_usd(self) -> Optional[float]:
        if self.naive_cost_usd is None or self.dcr_cost_usd is None:
            return None
        return self.naive_cost_usd - self.dcr_cost_usd

    @property
    def cost_savings_pct(self) -> Optional[float]:
        if self.naive_cost_usd is None or self.dcr_cost_usd is None or self.naive_cost_usd <= 0:
            return None
        return ((self.naive_cost_usd - self.dcr_cost_usd) / self.naive_cost_usd) * 100.0

    @property
    def cost_delta_display(self) -> str:
        delta = self.cost_delta_usd
        if delta is None:
            return "N/A"
        return f"${delta:.6f}" if delta >= 0 else f"-${abs(delta):.6f}"

    # Latency Comparison
    @property
    def naive_latency_ms(self) -> float:
        return self.naive_result.latency_ms.get("total", 0.0)

    @property
    def dcr_latency_ms(self) -> float:
        return self.dcr_result.latency_ms.get("total", 0.0)

    @property
    def latency_overhead_ms(self) -> float:
        """DCR total latency minus Naive total latency."""
        return self.dcr_latency_ms - self.naive_latency_ms

    @property
    def naive_generation_latency_ms(self) -> float:
        return self.naive_result.latency_ms.get("generation", 0.0)

    @property
    def dcr_generation_latency_ms(self) -> float:
        return self.dcr_result.latency_ms.get("generation", 0.0)

    # Retrieval Comparison
    @property
    def naive_chunks_retrieved(self) -> int:
        return len(self.naive_result.hits)

    @property
    def dcr_chunks_retrieved(self) -> int:
        return len(self.dcr_result.reranked_hits)

    # Objective Trade-Off Reporting (Rule 4: strictly neutral)
    def trade_offs(self) -> Dict[str, Any]:
        """Neutral trade-off metrics comparing efficiency gains against latency costs."""
        return {
            "context_token_reduction_pct": (
                round(self.context_token_reduction_pct, 2)
                if self.context_token_reduction_pct is not None else "N/A"
            ),
            "context_token_reduction_tokens": self.context_token_delta,
            "prompt_token_reduction_pct": (
                round(self.prompt_token_reduction_pct, 2)
                if self.prompt_token_reduction_pct is not None else "N/A"
            ),
            "total_token_reduction_tokens": self.total_token_delta,
            "cost_delta_usd": (
                round(self.cost_delta_usd, 6) if self.cost_delta_usd is not None else "N/A"
            ),
            "latency_overhead_ms": round(self.latency_overhead_ms, 1),
            "naive_generation_latency_ms": round(self.naive_generation_latency_ms, 1),
            "dcr_generation_latency_ms": round(self.dcr_generation_latency_ms, 1),
            "generation_latency_delta_ms": round(
                self.naive_generation_latency_ms - self.dcr_generation_latency_ms, 1
            ),
        }

    def summary_table(self) -> List[Dict[str, Any]]:
        """Structured comparison table ready for Streamlit or pandas DataFrame."""
        pct_ctx = (
            f"{self.context_token_reduction_pct:+.1f}%"
            if self.context_token_reduction_pct is not None else "N/A"
        )
        pct_prompt = (
            f"{self.prompt_token_reduction_pct:+.1f}%"
            if self.prompt_token_reduction_pct is not None else "N/A"
        )
        pct_total = (
            f"{self.total_token_reduction_pct:+.1f}%"
            if self.total_token_reduction_pct is not None else "N/A"
        )
        pct_cost = (
            f"{self.cost_savings_pct:+.1f}%"
            if self.cost_savings_pct is not None else "N/A"
        )

        return [
            {
                "Metric": "Context Tokens (tiktoken)",
                "Naive RAG (Baseline)": self.naive_context_tokens,
                "Optimized DCR": self.dcr_context_tokens,
                "Delta (Naive - DCR)": f"{self.context_token_delta:+d} ({pct_ctx})",
            },
            {
                "Metric": "Prompt Tokens (LLM)",
                "Naive RAG (Baseline)": self.naive_prompt_tokens,
                "Optimized DCR": self.dcr_prompt_tokens,
                "Delta (Naive - DCR)": f"{self.prompt_token_delta:+d} ({pct_prompt})",
            },
            {
                "Metric": "Completion Tokens",
                "Naive RAG (Baseline)": self.naive_result.completion_tokens,
                "Optimized DCR": self.dcr_result.completion_tokens,
                "Delta (Naive - DCR)": f"{self.naive_result.completion_tokens - self.dcr_result.completion_tokens:+d}",
            },
            {
                "Metric": "Total Tokens",
                "Naive RAG (Baseline)": self.naive_total_tokens,
                "Optimized DCR": self.dcr_total_tokens,
                "Delta (Naive - DCR)": f"{self.total_token_delta:+d} ({pct_total})",
            },
            {
                "Metric": "Cost",
                "Naive RAG (Baseline)": self.naive_result.cost_display,
                "Optimized DCR": self.dcr_result.cost_display,
                "Delta (Naive - DCR)": f"{self.cost_delta_display} ({pct_cost})",
            },
            {
                "Metric": "Total Latency",
                "Naive RAG (Baseline)": f"{self.naive_latency_ms:.1f} ms",
                "Optimized DCR": f"{self.dcr_latency_ms:.1f} ms",
                "Delta (Naive - DCR)": f"{-self.latency_overhead_ms:+.1f} ms",
            },
            {
                "Metric": "LLM Generation Latency",
                "Naive RAG (Baseline)": f"{self.naive_generation_latency_ms:.1f} ms",
                "Optimized DCR": f"{self.dcr_generation_latency_ms:.1f} ms",
                "Delta (Naive - DCR)": f"{self.naive_generation_latency_ms - self.dcr_generation_latency_ms:+.1f} ms",
            },
            {
                "Metric": "Chunks Passed to Stage",
                "Naive RAG (Baseline)": self.naive_chunks_retrieved,
                "Optimized DCR": self.dcr_chunks_retrieved,
                "Delta (Naive - DCR)": f"{self.naive_chunks_retrieved - self.dcr_chunks_retrieved:+d}",
            },
        ]

    def as_dict(self) -> Dict[str, Any]:
        """Complete dictionary serialization for experiment databases or JSON files."""
        return {
            "query": self.query,
            "naive": self.naive_result.as_dict(),
            "dcr": self.dcr_result.as_dict(),
            "trade_offs": self.trade_offs(),
            "summary_table": self.summary_table(),
        }


# --------------------------------------------------------------------------- #
# Engine implementation
# --------------------------------------------------------------------------- #

class ComparisonEngine:
    """Stage 15 engine orchestrating side-by-side execution and analysis."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        naive_pipeline: Optional[NaiveRAGPipeline] = None,
        dcr_pipeline: Optional[DCRRAGPipeline] = None,
        ingestion_pipeline: Optional[IngestionPipeline] = None,
        llm_client: Optional[LLMClient] = None,
        token_counter: Optional[TokenCounter] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.token_counter = token_counter or TokenCounter(self.settings.llm.tokenizer_encoding)
        self.llm_client = llm_client or LLMClient(
            llm_settings=self.settings.llm,
            pricing=self.settings.pricing,
            token_counter=self.token_counter,
        )
        self.ingestion_pipeline = ingestion_pipeline or IngestionPipeline(self.settings)

        self.naive_pipeline = naive_pipeline or NaiveRAGPipeline(
            settings=self.settings,
            ingestion_pipeline=self.ingestion_pipeline,
            llm_client=self.llm_client,
            token_counter=self.token_counter,
        )
        self.dcr_pipeline = dcr_pipeline or DCRRAGPipeline(
            settings=self.settings,
            ingestion_pipeline=self.ingestion_pipeline,
            llm_client=self.llm_client,
            token_counter=self.token_counter,
        )

    def compare(
        self,
        query: str,
        naive_top_k: Optional[int] = None,
        dcr_candidate_k: Optional[int] = None,
        dcr_rerank_top_k: Optional[int] = None,
        dcr_token_budget: Optional[int] = None,
        sync_ingest: bool = True,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> PipelineComparison:
        """Execute both pipelines on query and return side-by-side comparison.

        If sync_ingest is True, runs gateway acquisition and indexing once before
        invoking either pipeline, ensuring both pipelines see the exact same corpus.
        """
        if sync_ingest and self.ingestion_pipeline is not None:
            # Sync once centrally so neither pipeline has an ingestion timing bias
            self.ingestion_pipeline.ingest(query, sync_dense=True)

        # 1. Run Naive RAG baseline (sync_ingest=False since already synced if requested)
        naive_result = self.naive_pipeline.run(
            query=query,
            top_k=naive_top_k,
            sync_ingest=False,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        # 2. Run Optimized DCR pipeline (sync_ingest=False since already synced)
        dcr_result = self.dcr_pipeline.run(
            query=query,
            candidate_k=dcr_candidate_k,
            rerank_top_k=dcr_rerank_top_k,
            token_budget=dcr_token_budget,
            sync_ingest=False,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        return PipelineComparison(
            query=query,
            naive_result=naive_result,
            dcr_result=dcr_result,
        )
