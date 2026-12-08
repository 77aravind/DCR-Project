"""Ties the Retrieval Gateway (Stage 2), chunker (Stage 3), ChromaDB (Stage 4),
BM25 (Stage 5), Dense (Stage 6) and Hybrid (Stage 7) together into the shared
preparation step for downstream pipelines.

This is intentionally NOT the Naive RAG / DCR pipeline (Stages 13-14). It is the
shared preparation step both of those pipelines will call before they diverge:
"get the corpus for this query into the cache and indexed", nothing about
answearing yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as _np  # noqa: F401 - eager load to prevent dspy lazy_import proxy conflict in numpy 2.x

from config.settings import Settings, get_settings
from ingestion.chunker import Chunk, TokenAwareChunker
from optimization.compressor import DynamicContextCompressor, CompressionResult
from optimization.dspy_optimizer import DSPyContextOptimizer, DSPyOptimizationResult
from reranking.reranker import CrossEncoderReranker, RerankResult
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever
from retrieval.hybrid import HybridRetriever
from retrieval_gateway.gateway import RetrievalGateway
from retrieval_gateway.models import GatewayResult
from utils.helpers import measure
from vector_store.chroma_store import ChromaKnowledgeStore, UpsertReport


@dataclass
class IngestionResult:
    query: str
    gateway_result: GatewayResult
    chunks_produced: int = 0
    upsert_report: Optional[UpsertReport] = None
    bm25_index_size: int = 0
    dense_index_size: int = 0
    latency_ms: Dict[str, float] = field(default_factory=dict)
    # doc_ids of documents fetched for THIS query (subset of full ChromaDB)
    current_query_doc_ids: List[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return self.gateway_result.is_empty


class IngestionPipeline:
    """Owns one ChromaDB store + BM25 index + Dense index + Hybrid retriever + Reranker.

    BM25 and Dense are rebuilt from the full corpus after ingestion calls,
    guaranteeing all retrievers score the exact same chunk set.
    """

    def __init__(self, settings: Optional[Settings] = None,
                 gateway: Optional[RetrievalGateway] = None,
                 store: Optional[ChromaKnowledgeStore] = None,
                 dense: Optional[DenseRetriever] = None,
                 hybrid: Optional[HybridRetriever] = None,
                 reranker: Optional[CrossEncoderReranker] = None,
                 optimizer: Optional[DSPyContextOptimizer] = None,
                 compressor: Optional[DynamicContextCompressor] = None) -> None:
        self.settings = settings or get_settings()
        self.gateway = gateway or RetrievalGateway(self.settings)
        self.chunker = TokenAwareChunker(
            chunk_size_tokens=self.settings.chunking.chunk_size_tokens,
            overlap_tokens=self.settings.chunking.chunk_overlap_tokens,
            min_chunk_chars=self.settings.chunking.min_chunk_chars,
            encoding_name=self.settings.llm.tokenizer_encoding,
        )
        self.store = store or self._build_store()
        self.bm25 = BM25Retriever()
        self.dense = dense or DenseRetriever(settings=self.settings)
        self.hybrid = hybrid or HybridRetriever(
            settings=self.settings, bm25=self.bm25, dense=self.dense
        )
        self.reranker = reranker or CrossEncoderReranker(settings=self.settings)
        self.optimizer = optimizer or DSPyContextOptimizer(settings=self.settings)
        self.compressor = compressor or DynamicContextCompressor(settings=self.settings)
        self._refresh_bm25()
        # doc_ids from the most-recently-ingested query (used to filter retrieval)
        self.last_ingested_doc_ids: List[str] = []

    def _build_store(self) -> ChromaKnowledgeStore:
        from vector_store.embedding_functions import DeterministicHashEmbedding
        # Stage 4 placeholder embedder for ChromaDB's internal collection.
        return ChromaKnowledgeStore(
            persist_dir=self.settings.paths.chroma_dir,
            collection_name=self.settings.vector_store.collection_name,
            distance_metric=self.settings.vector_store.distance_metric,
            embedding_fn=DeterministicHashEmbedding(32),
            persist=self.settings.vector_store.persist,
        )

    def _refresh_bm25(self) -> None:
        corpus = self.store.all_documents_and_ids()
        self.bm25.build_from_corpus(corpus["ids"], corpus["documents"], corpus["metadatas"])

    def refresh_dense(self) -> None:
        corpus = self.store.all_documents_and_ids()
        self.dense.rebuild(corpus)

    # ------------------------------------------------------------------ #
    def ingest(self, query: str, sync_dense: bool = False) -> IngestionResult:
        timings: Dict[str, Optional[float]] = {}

        with measure(timings, "gateway"):
            gateway_result = self.gateway.retrieve(query)

        result = IngestionResult(query=query, gateway_result=gateway_result)
        if gateway_result.is_empty:
            result.latency_ms = {k: v for k, v in timings.items() if v is not None}
            return result

        with measure(timings, "chunking"):
            chunks: List[Chunk] = self.chunker.chunk_documents(gateway_result.documents)
        result.chunks_produced = len(chunks)

        # Record the doc_ids fetched specifically for this query
        result.current_query_doc_ids = [doc.doc_id for doc in gateway_result.documents]
        self.last_ingested_doc_ids = result.current_query_doc_ids

        with measure(timings, "vector_store_upsert"):
            result.upsert_report = self.store.upsert_chunks(chunks)

        with measure(timings, "bm25_rebuild"):
            self._refresh_bm25()
        result.bm25_index_size = self.bm25.index_size

        if sync_dense:
            with measure(timings, "dense_rebuild"):
                self.refresh_dense()
            result.dense_index_size = self.dense.index_size

        result.latency_ms = {k: v for k, v in timings.items() if v is not None}
        return result

    def reranked_search(self, query: str, candidate_k: Optional[int] = None,
                        final_k: Optional[int] = None,
                        allowed_doc_ids: Optional[Any] = None) -> RerankResult:
        if allowed_doc_ids is None and self.last_ingested_doc_ids:
            allowed_doc_ids = self.last_ingested_doc_ids
        hybrid_result = self.hybrid.search(query, top_k=candidate_k, allowed_doc_ids=allowed_doc_ids)
        return self.reranker.rerank(query, hybrid_result.hits, top_k=final_k)

    def dspy_optimize(
        self,
        query: str,
        rerank_result: Optional[RerankResult] = None,
        candidate_k: Optional[int] = None,
        final_k: Optional[int] = None,
        allowed_doc_ids: Optional[Any] = None,
    ) -> DSPyOptimizationResult:
        """Run Stage 9 DSPy context optimization over re-ranked hits.

        If rerank_result is None, runs reranked_search(query) first.
        """
        if rerank_result is None:
            rerank_result = self.reranked_search(query, candidate_k=candidate_k, final_k=final_k,
                                                 allowed_doc_ids=allowed_doc_ids)
        return self.optimizer.optimize(query, rerank_result.hits)

    def compress(
        self,
        query: str,
        context: str,
        token_budget: Optional[int] = None,
    ) -> CompressionResult:
        """Run Stage 10 dynamic query-aware compression on an already-formatted context.

        Parameters
        ----------
        query:
            The user's research question passed to the query-aware scorer.
        context:
            Raw text to compress (typically ``DSPyOptimizationResult.optimized_context``).
        token_budget:
            Per-call override of the configured ``CONTEXT_TOKEN_BUDGET``.

        Returns
        -------
        CompressionResult
        """
        return self.compressor.compress(query, context, token_budget=token_budget)
