"""Stages 9–10 — Context Optimization (DSPy) and Dynamic Compression."""

from optimization.dspy_optimizer import (
    DSPyContextOptimizer,
    DSPyOptimizationResult,
    OptimizedHit,
    QueryContextOptimization,
    format_context_for_prompt,
)
from optimization.compressor import (
    DynamicContextCompressor,
    CompressionResult,
)

__all__ = [
    # Stage 9
    "DSPyContextOptimizer",
    "DSPyOptimizationResult",
    "OptimizedHit",
    "QueryContextOptimization",
    "format_context_for_prompt",
    # Stage 10
    "DynamicContextCompressor",
    "CompressionResult",
]
