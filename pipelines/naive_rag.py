"""Stage 13 — Naive RAG baseline pipeline.

Architecture
------------
The Naive RAG baseline pipeline implements the classic RAG workflow:
    Query -> Retrieve top-k chunks -> Concatenate -> System/User prompt -> LLM -> Answer

Research integrity contract (Section 15):
----------------------------------------
1. Must use the exact same ``LLMClient`` (Stage 12), same model, decoding
   temperature, max output tokens, and system prompt as the Optimized DCR
   pipeline (Stage 14).
2. Must use the exact same ``TokenCounter`` (Stage 11) to count tokens, so that
   every comparison table metric is calculated from the same code path.
3. Does NOT apply hybrid fusion, Cross-Encoder/ColBERT re-ranking, DSPy
   optimization, or dynamic sentence-level compression. It is the unoptimized
   control condition against which DCR's efficiency is evaluated.
4. If no relevant chunks are retrieved, it honestly passes an empty context
   warning and lets the LLM answer based strictly on the absence of context
   (guided by the standard system prompt).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from config.settings import Settings, get_settings
from ingestion.pipeline import IngestionPipeline
from llm.client import LLMClient, LLMResponse
from llm.token_counter import TokenCounter
from utils.helpers import Stopwatch


# --------------------------------------------------------------------------- #
# Public result data structure
# --------------------------------------------------------------------------- #

@dataclass
class NaiveRAGHit:
    """One retrieved chunk in the naive baseline."""
    chunk_id: str
    doc_id: str
    text: str
    score: float
    rank: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_hit(cls, hit: Any, rank: int) -> "NaiveRAGHit":
        chunk_id = getattr(hit, "chunk_id", None) or getattr(hit, "id", "")
        doc_id = getattr(hit, "doc_id", "")
        meta = getattr(hit, "metadata", {}) or {}
        if not doc_id and isinstance(meta, Mapping):
            doc_id = meta.get("doc_id", "")
        if not chunk_id and isinstance(meta, Mapping):
            chunk_id = meta.get("chunk_id", "")
        text = getattr(hit, "text", "") or ""
        score = getattr(hit, "score", None)
        if score is None:
            # Fall back to similarity or 1 - distance if distance attribute exists
            dist = getattr(hit, "distance", None)
            score = (1.0 - float(dist)) if dist is not None else 0.0
        return cls(
            chunk_id=str(chunk_id),
            doc_id=str(doc_id),
            text=text,
            score=float(score),
            rank=rank,
            metadata=dict(meta) if isinstance(meta, Mapping) else {},
        )


@dataclass
class NaiveRAGResult:
    """Complete, traceable record of one Naive RAG execution."""
    query: str
    answer: str
    context: str
    hits: List[NaiveRAGHit]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    context_tokens: int
    latency_ms: Dict[str, float]
    model: str
    cost_usd: Optional[float]
    finish_reason: str = "unknown"
    llm_response: Optional[LLMResponse] = None
    warnings: List[str] = field(default_factory=list)
    config_snapshot: Dict[str, Any] = field(default_factory=dict)

    @property
    def cost_display(self) -> str:
        """Formatted cost string, guaranteed 'N/A' when pricing is unset."""
        if self.cost_usd is None:
            return "N/A"
        return f"${self.cost_usd:.6f}"

    @property
    def is_empty_context(self) -> bool:
        return len(self.hits) == 0 or not self.context.strip()

    def as_dict(self) -> Dict[str, Any]:
        """Serializable dictionary for logging, JSONL, or SQLite storage."""
        return {
            "query": self.query,
            "answer": self.answer,
            "context": self.context,
            "num_hits": len(self.hits),
            "hits": [
                {
                    "chunk_id": h.chunk_id,
                    "doc_id": h.doc_id,
                    "rank": h.rank,
                    "score": h.score,
                    "text_preview": h.text[:120] if h.text else "",
                }
                for h in self.hits
            ],
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "context_tokens": self.context_tokens,
            "latency_ms": self.latency_ms,
            "model": self.model,
            "cost_usd": self.cost_usd,
            "cost_display": self.cost_display,
            "finish_reason": self.finish_reason,
            "warnings": self.warnings,
            "config": self.config_snapshot,
        }


# --------------------------------------------------------------------------- #
# Pipeline implementation
# --------------------------------------------------------------------------- #

class NaiveRAGPipeline:
    """Naive RAG baseline pipeline (Stage 13).

    Performs dense retrieval for top-k chunks, concatenates them into a raw
    uncompressed context block, constructs the standard prompt with the shared
    system instruction, and calls the shared LLM client.
    """

    def __init__(
        self,
        settings: Optional[Settings] = None,
        llm_client: Optional[LLMClient] = None,
        ingestion_pipeline: Optional[IngestionPipeline] = None,
        retriever: Optional[Any] = None,
        token_counter: Optional[TokenCounter] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.token_counter = token_counter or TokenCounter(self.settings.llm.tokenizer_encoding)
        self.llm_client = llm_client or LLMClient(
            llm_settings=self.settings.llm,
            pricing=self.settings.pricing,
            token_counter=self.token_counter,
        )
        self.ingestion_pipeline = ingestion_pipeline
        self._retriever = retriever

    @property
    def retriever(self) -> Any:
        """Get the active retriever (injected or from the ingestion pipeline)."""
        if self._retriever is not None:
            return self._retriever
        if self.ingestion_pipeline is not None:
            return self.ingestion_pipeline.dense
        return None

    # ------------------------------------------------------------------ #
    # Context concatenation and Prompt assembly
    # ------------------------------------------------------------------ #

    def format_context(self, hits: Sequence[NaiveRAGHit]) -> str:
        """Concatenate raw chunks in rank order without compression or optimization."""
        if not hits:
            return ""
        blocks: List[str] = []
        for h in hits:
            header = f"[Chunk {h.rank} | ID: {h.chunk_id}]"
            blocks.append(f"{header}\n{h.text.strip()}")
        return "\n\n".join(blocks)

    def build_user_prompt(self, query: str, context: str) -> str:
        """Build the user message combining the concatenated context and query."""
        if not context.strip():
            return f"Context:\nNo context available.\n\nQuestion: {query}"
        return (
            f"Context information is below.\n"
            f"---------------------\n"
            f"{context.strip()}\n"
            f"---------------------\n"
            f"Given the context information and no prior knowledge, answer the question: {query}"
        )

    def retrieve(self, query: str, top_k: int) -> List[NaiveRAGHit]:
        """Perform baseline dense vector retrieval for top_k chunks.

        When the ingestion pipeline has tracked doc_ids for the most-recently-ingested
        query (``ingestion_pipeline.last_ingested_doc_ids``), retrieval is filtered to
        only return chunks that belong to those documents.  This prevents stale chunks
        from previous queries bleeding into the context for the current query.
        """
        active_retriever = self.retriever
        if active_retriever is None:
            return []

        # Determine which doc_ids are valid for this query
        allowed_doc_ids: Optional[set] = None
        if (self.ingestion_pipeline is not None
                and getattr(self.ingestion_pipeline, "last_ingested_doc_ids", None)):
            allowed_doc_ids = set(self.ingestion_pipeline.last_ingested_doc_ids)

        # Retrieve chunks (passing allowed_doc_ids directly to active_retriever if supported)
        raw_hits: Sequence[Any] = []
        if hasattr(active_retriever, "search"):
            try:
                raw_hits = active_retriever.search(query, top_k=top_k, allowed_doc_ids=allowed_doc_ids)
            except TypeError:
                fetch_k = top_k * 5 if allowed_doc_ids else top_k
                raw_hits = active_retriever.search(query, top_k=fetch_k)
        elif hasattr(active_retriever, "query"):
            fetch_k = top_k * 5 if allowed_doc_ids else top_k
            raw_hits = active_retriever.query(query, top_k=fetch_k)

        hits: List[NaiveRAGHit] = []
        for h in raw_hits:
            hit = NaiveRAGHit.from_hit(h, rank=len(hits) + 1)
            if allowed_doc_ids:
                # Filter: only keep chunks whose doc_id matches the current query's sources
                if hit.doc_id not in allowed_doc_ids:
                    # Also check metadata doc_id field as a fallback
                    meta_doc_id = hit.metadata.get("doc_id", "")
                    if meta_doc_id not in allowed_doc_ids:
                        continue
            hits.append(hit)
            if len(hits) >= top_k:
                break

        return hits

    # ------------------------------------------------------------------ #
    # End-to-end execution
    # ------------------------------------------------------------------ #

    def run(
        self,
        query: str,
        top_k: Optional[int] = None,
        sync_ingest: bool = True,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> NaiveRAGResult:
        """Run the end-to-end Naive RAG baseline pipeline.

        Parameters
        ----------
        query:
            The user question or benchmark prompt.
        top_k:
            Number of chunks to retrieve (defaults to NAIVE_TOP_K setting).
        sync_ingest:
            If True and ingestion_pipeline is configured, ingests the query
            and updates the dense index before retrieval.
        temperature:
            Optional override for LLM temperature.
        max_tokens:
            Optional override for LLM max_output_tokens.
        """
        k = top_k if top_k is not None else self.settings.retrieval.naive_top_k
        warnings: List[str] = []
        latencies: Dict[str, float] = {}

        with Stopwatch() as total_sw:
            # Optional: Ingestion step
            if sync_ingest and self.ingestion_pipeline is not None:
                with Stopwatch() as ingest_sw:
                    ingest_res = self.ingestion_pipeline.ingest(query, sync_dense=True)
                if ingest_sw.elapsed_ms is not None:
                    latencies["ingest"] = ingest_sw.elapsed_ms
                if ingest_res.is_empty:
                    warnings.append("Ingestion gateway returned no documents for query.")

            # Step 1: Retrieval
            with Stopwatch() as ret_sw:
                hits = self.retrieve(query, top_k=k)
            if ret_sw.elapsed_ms is not None:
                latencies["retrieval"] = ret_sw.elapsed_ms

            if not hits:
                warnings.append(
                    f"Retriever returned 0 chunks for query (index may be empty or unindexed)."
                )

            # Step 2: Context Concatenation
            context = self.format_context(hits)
            context_tokens = self.token_counter.count(context)

            # Step 3: Prompt Construction
            system_prompt = self.settings.llm.system_prompt
            user_prompt = self.build_user_prompt(query, context)

            # Step 4: Generation via shared LLM client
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

        return NaiveRAGResult(
            query=query,
            answer=llm_response.answer,
            context=context,
            hits=hits,
            prompt_tokens=llm_response.prompt_tokens,
            completion_tokens=llm_response.completion_tokens,
            total_tokens=llm_response.total_tokens,
            context_tokens=context_tokens,
            latency_ms=latencies,
            model=llm_response.model,
            cost_usd=llm_response.cost_usd,
            finish_reason=llm_response.finish_reason,
            llm_response=llm_response,
            warnings=warnings,
            config_snapshot={
                "pipeline": "naive_rag",
                "naive_top_k": k,
                "model": self.settings.llm.model,
                "provider": self.settings.llm.provider,
                "temperature": temperature if temperature is not None else self.settings.llm.temperature,
                "max_output_tokens": max_tokens if max_tokens is not None else self.settings.llm.max_output_tokens,
                "encoding": self.settings.llm.tokenizer_encoding,
            },
        )
