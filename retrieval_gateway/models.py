"""Normalised data structures returned by the Retrieval Gateway.

Every downstream stage (chunking, ChromaDB, BM25, ColBERT, the dashboard's source
traceability panel) depends on these shapes, so they are defined once here rather
than being invented separately by each source adapter.

Traceability rule (Section 25): a document may not exist in this system without a
title, a URL, a source type and a retrieval timestamp.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stable_hash(*parts: str) -> str:
    """Deterministic ID. Stable across runs so Stage 4 can detect duplicates."""
    joined = "\x1f".join(p or "" for p in parts)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()


@dataclass
class SourceMetadata:
    """Provenance for one retrieved document."""
    title: str
    url: str
    source_type: str          # "wikipedia" | "web" | ... (machine readable)
    source_name: str          # human label, e.g. "Wikipedia (en)"
    retrieved_at: str = field(default_factory=utc_now_iso)
    language: Optional[str] = None
    section: Optional[str] = None
    page: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievedDocument:
    """A cleaned, normalised document before chunking (Stage 3)."""
    doc_id: str
    text: str
    metadata: SourceMetadata
    content_hash: str = ""
    char_count: int = 0
    word_count: int = 0

    def __post_init__(self) -> None:
        if not self.content_hash:
            self.content_hash = stable_hash(self.text)
        self.char_count = len(self.text)
        self.word_count = len(self.text.split())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "text": self.text,
            "metadata": self.metadata.to_dict(),
            "content_hash": self.content_hash,
            "char_count": self.char_count,
            "word_count": self.word_count,
        }

    def preview(self, n: int = 240) -> str:
        return self.text[:n] + ("..." if len(self.text) > n else "")


@dataclass
class SourceError:
    """A failure is data, not an exception to be swallowed.

    The dashboard shows these so a run with degraded retrieval is never mistaken
    for a run with complete retrieval.
    """
    source: str
    kind: str                 # network | timeout | http | auth | empty | parse | disabled | unexpected
    message: str
    occurred_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GatewayResult:
    """Everything one gateway call produced, including what went wrong."""
    query: str
    documents: List[RetrievedDocument] = field(default_factory=list)
    errors: List[SourceError] = field(default_factory=list)
    sources_attempted: List[str] = field(default_factory=list)
    sources_succeeded: List[str] = field(default_factory=list)
    latency_ms: Dict[str, float] = field(default_factory=dict)
    cache_hits: List[str] = field(default_factory=list)
    duplicates_dropped: int = 0

    @property
    def is_empty(self) -> bool:
        return len(self.documents) == 0

    @property
    def total_chars(self) -> int:
        return sum(d.char_count for d in self.documents)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "documents": [d.to_dict() for d in self.documents],
            "errors": [e.to_dict() for e in self.errors],
            "sources_attempted": self.sources_attempted,
            "sources_succeeded": self.sources_succeeded,
            "latency_ms": self.latency_ms,
            "cache_hits": self.cache_hits,
            "duplicates_dropped": self.duplicates_dropped,
            "document_count": len(self.documents),
            "total_chars": self.total_chars,
        }


class SourceUnavailable(Exception):
    """Raised by an adapter when it cannot serve a request.

    Carries a `kind` so the gateway can classify the failure without string matching.
    """

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
