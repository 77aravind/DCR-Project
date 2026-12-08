"""Embedding function interface for the ChromaDB knowledge cache.

Stage 4 (this stage) must be testable in isolation, before Stage 6 (dense
retrieval / Sentence Transformers) exists. So the store depends only on a small
Protocol, not on any specific embedding backend:

    embed(texts: list[str]) -> list[list[float]]

`DeterministicHashEmbedding` below satisfies that protocol for Stage 4 tests and
the CLI demo. It is NOT semantically meaningful - it does not know that "TCP" and
"congestion" are related. It exists purely so ChromaDB's insertion, deduplication
and query mechanics can be verified without downloading a real model.
Stage 6 supplies `SentenceTransformerEmbedding`, which conforms to the same
interface and is what dense/hybrid retrieval actually uses.
"""

from __future__ import annotations

import hashlib
import math
from typing import List, Protocol


class EmbeddingFunction(Protocol):
    dimensions: int

    def embed(self, texts: List[str]) -> List[List[float]]: ...


class DeterministicHashEmbedding:
    """Stage-4-only placeholder embedder: deterministic, offline, fast.

    Maps each text to a fixed-length vector via repeated hashing. Same text
    always maps to the same vector (so equality/dedup tests are meaningful);
    different text maps to an effectively different, but not semantically
    related, vector.
    """

    name = "deterministic-hash-placeholder"

    def __init__(self, dimensions: int = 32) -> None:
        self.dimensions = dimensions

    def _embed_one(self, text: str) -> List[float]:
        vector: List[float] = []
        seed = text.encode("utf-8")
        counter = 0
        while len(vector) < self.dimensions:
            digest = hashlib.sha256(seed + counter.to_bytes(4, "big")).digest()
            for i in range(0, len(digest), 4):
                if len(vector) >= self.dimensions:
                    break
                chunk = digest[i:i + 4]
                value = int.from_bytes(chunk, "big") / 2**32  # -> [0, 1)
                vector.append(value * 2 - 1)                  # -> [-1, 1)
            counter += 1
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_one(t) for t in texts]
