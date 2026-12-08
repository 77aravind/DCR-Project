"""Adapter contract for external knowledge sources.

Adding a new source (arXiv, PubMed, an internal corpus in Phase 2) means writing one
class here - the gateway, chunker, vector store and dashboard need no changes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from .models import RetrievedDocument


class KnowledgeSource(ABC):
    name: str = "unnamed"
    source_type: str = "unknown"

    @abstractmethod
    def is_enabled(self) -> bool:
        """Whether this source should be attempted for the current configuration."""

    @abstractmethod
    def fetch(self, query: str, limit: int) -> List[RetrievedDocument]:
        """Return normalised documents.

        Must raise SourceUnavailable on failure and must never return fabricated
        content. Returning an empty list is a valid, honest outcome.
        """
