"""Stage 14 — Optimized DCR pipeline.

Architecture
------------
The Optimized DCR pipeline implements the full end-to-end multi-stage pipeline:
    Query -> Retrieval Gateway / Cache -> Hybrid Retrieval (BM25 + Dense)
          -> Cross-Encoder Re-Ranking -> DSPy Context Optimization
          -> Dynamic Query-Aware Compression & Token Budgeting
          -> Shared LLM Client -> Answer

Research integrity contract (Section 15):
----------------------------------------
1. Must use the exact same ``LLMClient`` (Stage 12), same model, decoding
   temperature, max output tokens, and system prompt as Naive RAG (Stage 13).
2. Must use the exact same ``TokenCounter`` (Stage 11) to count tokens, ensuring
   side-by-side metrics are measured strictly on the identical code path.
3. Every intermediate stage (Hybrid, Re-ranking, DSPy, Compression) is
   tracked with honest latency, token counts, and degradation status.
4. If optimization or compression degrades to passthrough, it is honestly
   recorded in ``degraded_reasons`` without crashing or fabricating outputs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from config.settings import Settings, get_settings
from ingestion.pipeline import IngestionPipeline
from llm.client import LLMClient, LLMResponse
from llm.token_counter import TokenCounter
from optimization.compressor import CompressionResult, DynamicContextCompressor
from optimization.dspy_optimizer import DSPyOptimizationResult, DSPyContextOptimizer, OptimizedHit
from reranking.reranker import CrossEncoderReranker, RerankResult, RerankedHit
from retrieval.hybrid import HybridHit, HybridResult, HybridRetriever
from utils.helpers import Stopwatch


# --------------------------------------------------------------------------- #
# Public result data structure
# --------------------------------------------------------------------------- #

@dataclass
class DCRRAGResult:
    """Complete, traceable record of one Optimized DCR pipeline execution."""
    query: str
    answer: str
    context: str                     # final context passed to LLM
    raw_context: str                 # raw concatenated context before DSPy
    dspy_context: str                # context after DSPy optimization
    hybrid_hits: List[HybridHit]
    reranked_hits: List[RerankedHit]
    optimized_hits: List[OptimizedHit]

    # Token measurements (Stage 11)
    raw_context_tokens: int
    dspy_context_tokens: int
    final_context_tokens: int
    context_tokens: int              # alias for final_context_tokens for parity with NaiveRAGResult
    token_reduction_tokens: int
    token_reduction_ratio: Optional[float]

    # LLM usage & cost (Stage 12)
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: Optional[float]
    model: str
    finish_reason: str = "unknown"

    # Latency breakdown (ms)
    latency_ms: Dict[str, float] = field(default_factory=dict)

    # Sub-stage artifacts
    hybrid_result: Optional[HybridResult] = None
    rerank_result: Optional[RerankResult] = None
    dspy_result: Optional[DSPyOptimizationResult] = None
    compression_result: Optional[CompressionResult] = None
    llm_response: Optional[LLMResponse] = None

    warnings: List[str] = field(default_factory=list)
    degraded_reasons: Dict[str, str] = field(default_factory=dict)
    config_snapshot: Dict[str, Any] = field(default_factory=dict)

    @property
    def cost_display(self) -> str:
        """Formatted cost string, guaranteed 'N/A' when pricing is unset."""
        if self.cost_usd is None:
            return "N/A"
        return f"${self.cost_usd:.6f}"

    @property
    def is_empty_context(self) -> bool:
        return not self.context.strip()

    def as_dict(self) -> Dict[str, Any]:
        """Serializable dictionary for logging, JSONL, or SQLite storage."""
        return {
            "query": self.query,
            "answer": self.answer,
            "context": self.context,
            "raw_context": self.raw_context,
            "dspy_context": self.dspy_context,
            "num_hybrid_hits": len(self.hybrid_hits),
            "num_reranked_hits": len(self.reranked_hits),
            "raw_context_tokens": self.raw_context_tokens,
            "dspy_context_tokens": self.dspy_context_tokens,
            "final_context_tokens": self.final_context_tokens,
            "context_tokens": self.context_tokens,
            "token_reduction_tokens": self.token_reduction_tokens,
            "token_reduction_ratio": self.token_reduction_ratio,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "latency_ms": self.latency_ms,
            "model": self.model,
            "cost_usd": self.cost_usd,
            "cost_display": self.cost_display,
            "finish_reason": self.finish_reason,
            "warnings": self.warnings,
            "degraded_reasons": self.degraded_reasons,
            "config": self.config_snapshot,
        }


# --------------------------------------------------------------------------- #
# Pipeline implementation
# --------------------------------------------------------------------------- #

class DCRRAGPipeline:
    """Optimized DCR Pipeline (Stage 14).

    Executes hybrid retrieval (BM25 + dense), Cross-Encoder re-ranking,
    DSPy context optimization, and query-aware dynamic compression to produce
    a focused context budget before invoking the shared LLM client.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        ingestion_pipeline: Optional[IngestionPipeline] = None,
        llm_client: Optional[LLMClient] = None,
        token_counter: Optional[TokenCounter] = None,
        hybrid_retriever: Optional[HybridRetriever] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        optimizer: Optional[DSPyContextOptimizer] = None,
        compressor: Optional[DynamicContextCompressor] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.token_counter = token_counter or TokenCounter(self.settings.llm.tokenizer_encoding)
        self.llm_client = llm_client or LLMClient(
            llm_settings=self.settings.llm,
            pricing=self.settings.pricing,
            token_counter=self.token_counter,
        )
        self.ingestion_pipeline = ingestion_pipeline or IngestionPipeline(self.settings)

        # Allow injected stage components or read from ingestion_pipeline
        self.hybrid = hybrid_retriever or self.ingestion_pipeline.hybrid
        self.reranker = reranker or self.ingestion_pipeline.reranker
        self.optimizer = optimizer or self.ingestion_pipeline.optimizer
        self.compressor = compressor or self.ingestion_pipeline.compressor

    # ------------------------------------------------------------------ #
    # Prompt assembly (guaranteed parity with Naive RAG)
    # ------------------------------------------------------------------ #

    def build_user_prompt(self, query: str, context: str) -> str:
        """Build the user message combining the optimized context and query.

        Shares the exact format with NaiveRAGPipeline so the context representation
        is the only experimental independent variable.
        """
        if not context.strip():
            return f"Context:\nNo context available.\n\nQuestion: {query}"
        return (
            f"Context information is below.\n"
            f"---------------------\n"
            f"{context.strip()}\n"
            f"---------------------\n"
            f"Given the context information and no prior knowledge, answer the question: {query}"
        )

    # ------------------------------------------------------------------ #
    # End-to-end execution
    # ------------------------------------------------------------------ #

    def run(
        self,
        query: str,
        candidate_k: Optional[int] = None,
        rerank_top_k: Optional[int] = None,
        token_budget: Optional[int] = None,
        sync_ingest: bool = True,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> DCRRAGResult:
        """Run the end-to-end Optimized DCR pipeline.

        Parameters
        ----------
        query:
            The research question or benchmark prompt.
        candidate_k:
            Hybrid retrieval pool size (defaults to HYBRID_TOP_K).
        rerank_top_k:
            Cross-encoder top-k candidate limit (defaults to RERANK_TOP_K).
        token_budget:
            Context compression token budget (defaults to CONTEXT_TOKEN_BUDGET).
        sync_ingest:
            If True, retrieves from external gateway and updates indices first.
        temperature:
            Optional override for LLM temperature.
        max_tokens:
            Optional override for LLM max_output_tokens.
        """
        warnings: List[str] = []
        degraded: Dict[str, str] = {}
        latencies: Dict[str, float] = {}

        cand_k = candidate_k if candidate_k is not None else self.settings.retrieval.hybrid_top_k
        rk_k = rerank_top_k if rerank_top_k is not None else self.settings.rerank.top_k
        budget = token_budget if token_budget is not None else self.settings.optimization.context_token_budget

        with Stopwatch() as total_sw:
            # Step 0: Ingestion (if requested)
            if sync_ingest and self.ingestion_pipeline is not None:
                with Stopwatch() as ingest_sw:
                    ingest_res = self.ingestion_pipeline.ingest(query, sync_dense=True)
                if ingest_sw.elapsed_ms is not None:
                    latencies["ingest"] = ingest_sw.elapsed_ms
                if ingest_res.is_empty:
                    warnings.append("Ingestion gateway returned no documents for query.")

            # Step 1: Hybrid Retrieval (Stage 7)
            allowed_doc_ids = None
            if self.ingestion_pipeline is not None and getattr(self.ingestion_pipeline, "last_ingested_doc_ids", None):
                allowed_doc_ids = self.ingestion_pipeline.last_ingested_doc_ids

            with Stopwatch() as hybrid_sw:
                try:
                    hybrid_res = self.hybrid.search(query, top_k=cand_k, allowed_doc_ids=allowed_doc_ids)
                except TypeError:
                    hybrid_res = self.hybrid.search(query, top_k=cand_k)
            if hybrid_sw.elapsed_ms is not None:
                latencies["hybrid_search"] = hybrid_sw.elapsed_ms
            if hybrid_res.warnings:
                warnings.extend(hybrid_res.warnings)

            # Step 2: Cross-Encoder Re-Ranking (Stage 8)
            with Stopwatch() as rerank_sw:
                rerank_res = self.reranker.rerank(query, hybrid_res.hits, top_k=rk_k)
            if rerank_sw.elapsed_ms is not None:
                latencies["reranking"] = rerank_sw.elapsed_ms
            if not rerank_res.reranking_applied:
                degraded["reranking"] = rerank_res.degraded_reason or "unknown"

            if not rerank_res.hits:
                warnings.append("Re-ranking returned 0 chunks (empty candidate pool).")

            # Step 3: DSPy Context Optimization (Stage 9)
            with Stopwatch() as dspy_sw:
                dspy_res = self.optimizer.optimize(query, rerank_res.hits)
            if dspy_sw.elapsed_ms is not None:
                latencies["dspy_optimization"] = dspy_sw.elapsed_ms
            if not dspy_res.optimization_applied:
                degraded["dspy_optimization"] = dspy_res.degraded_reason or "unknown"

            raw_ctx = dspy_res.raw_context
            dspy_ctx = dspy_res.optimized_context

            # Step 4: Dynamic Query-Aware Context Compression (Stage 10)
            with Stopwatch() as comp_sw:
                comp_res = self.compressor.compress(query, dspy_ctx, token_budget=budget)
            if comp_sw.elapsed_ms is not None:
                latencies["compression"] = comp_sw.elapsed_ms
            if not comp_res.compression_applied and comp_res.degraded_reason:
                degraded["compression"] = comp_res.degraded_reason

            final_ctx = comp_res.compressed_text

            # Stage 11: Token measurement using shared TokenCounter
            raw_tokens = self.token_counter.count(raw_ctx)
            dspy_tokens = self.token_counter.count(dspy_ctx)
            final_tokens = self.token_counter.count(final_ctx)
            reduction_tokens = max(0, raw_tokens - final_tokens)
            reduction_ratio = (reduction_tokens / float(raw_tokens)) if raw_tokens > 0 else None

            # Step 5: Prompt Construction
            system_prompt = self.settings.llm.system_prompt
            user_prompt = self.build_user_prompt(query, final_ctx)

            # Step 6: Generation via shared LLM Client (Stage 12)
            with Stopwatch() as gen_sw:
                llm_response = self.llm_client.complete(
                    system=system_prompt,
                    user=user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            if gen_sw.elapsed_ms is not None:
                latencies["generation"] = gen_sw.elapsed_ms

        if total_sw.elapsed_ms is not None:
            latencies["total"] = total_sw.elapsed_ms

        return DCRRAGResult(
            query=query,
            answer=llm_response.answer,
            context=final_ctx,
            raw_context=raw_ctx,
            dspy_context=dspy_ctx,
            hybrid_hits=hybrid_res.hits,
            reranked_hits=rerank_res.hits,
            optimized_hits=dspy_res.hits,
            raw_context_tokens=raw_tokens,
            dspy_context_tokens=dspy_tokens,
            final_context_tokens=final_tokens,
            context_tokens=final_tokens,
            token_reduction_tokens=reduction_tokens,
            token_reduction_ratio=reduction_ratio,
            prompt_tokens=llm_response.prompt_tokens,
            completion_tokens=llm_response.completion_tokens,
            total_tokens=llm_response.total_tokens,
            cost_usd=llm_response.cost_usd,
            model=llm_response.model,
            finish_reason=llm_response.finish_reason,
            latency_ms=latencies,
            hybrid_result=hybrid_res,
            rerank_result=rerank_res,
            dspy_result=dspy_res,
            compression_result=comp_res,
            llm_response=llm_response,
            warnings=warnings,
            degraded_reasons=degraded,
            config_snapshot=self.settings.snapshot(),
        )
