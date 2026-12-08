"""RAG pipelines module.

Stage 13: Naive RAG baseline pipeline (retrieve -> top-k -> concatenate -> LLM).
Stage 14: Optimized DCR pipeline (gateway -> cache -> hybrid -> rerank -> DSPy -> compress -> budget -> LLM).
Stage 15: Comparison engine.
"""

from pipelines.comparison import ComparisonEngine, PipelineComparison
from pipelines.dcr_rag import DCRRAGPipeline, DCRRAGResult
from pipelines.naive_rag import NaiveRAGHit, NaiveRAGPipeline, NaiveRAGResult

__all__ = [
    "NaiveRAGHit",
    "NaiveRAGPipeline",
    "NaiveRAGResult",
    "DCRRAGPipeline",
    "DCRRAGResult",
    "ComparisonEngine",
    "PipelineComparison",
]
