"""Stage 3: token-based chunking with overlap.

Design rule: chunk boundaries are decided on TOKEN counts (via tokenizer_utils),
not characters, because every downstream budget (compression, context window,
cost) is a token budget. A character-based chunk_size would silently drift from
what "CHUNK_SIZE_TOKENS=256" promises.

Splitting strategy: sentence-aware, not blind sliding-window truncation. Whole
sentences are packed into a chunk until it would exceed chunk_size_tokens; the
next chunk starts overlap_tokens back into the previous sentence run. Cutting mid-
sentence has previously produced boundary chunks that neither BM25 nor dense
retrieval can score sensibly, which is why this rule is explicit here rather than
left as an implementation detail.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from retrieval_gateway.models import RetrievedDocument, stable_hash

from .tokenizer_utils import count_tokens

# Split on sentence-ending punctuation followed by whitespace, but not on common
# abbreviations (Mr. Dr. e.g. etc.) or decimal numbers, to avoid over-splitting.
_ABBREV = r"(?<!\b[A-Z][a-z]\.)(?<!\betc\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)"
_SENTENCE_SPLIT_RE = re.compile(_ABBREV + r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass
class Chunk:
    """The unit that Stage 4 embeds and Stage 5/6/7 retrieve over."""
    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    token_count: int
    char_count: int = 0
    source_title: str = ""
    source_url: str = ""
    source_type: str = ""
    source_name: str = ""
    retrieved_at: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.char_count = len(self.text)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id, "doc_id": self.doc_id,
            "chunk_index": self.chunk_index, "text": self.text,
            "token_count": self.token_count, "char_count": self.char_count,
            "source_title": self.source_title, "source_url": self.source_url,
            "source_type": self.source_type, "source_name": self.source_name,
            "retrieved_at": self.retrieved_at, "extra": self.extra,
        }

    def to_chroma_metadata(self) -> Dict[str, Any]:
        """Flat, scalar-only dict - Chroma metadata cannot store nested structures."""
        return {
            "doc_id": self.doc_id, "chunk_index": self.chunk_index,
            "source_title": self.source_title, "source_url": self.source_url,
            "source_type": self.source_type, "source_name": self.source_name,
            "retrieved_at": self.retrieved_at, "token_count": self.token_count,
            "char_count": self.char_count,
        }


def split_sentences(text: str) -> List[str]:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    sentences: List[str] = []
    for para in paragraphs:
        sentences.extend(s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip())
    return sentences


class TokenAwareChunker:
    def __init__(self, chunk_size_tokens: int, overlap_tokens: int,
                 min_chunk_chars: int, encoding_name: str) -> None:
        if overlap_tokens >= chunk_size_tokens:
            raise ValueError("overlap_tokens must be smaller than chunk_size_tokens")
        self.chunk_size_tokens = chunk_size_tokens
        self.overlap_tokens = overlap_tokens
        self.min_chunk_chars = min_chunk_chars
        self.encoding_name = encoding_name

    def _pack_sentences(self, sentences: List[str]) -> List[List[str]]:
        """Greedily pack sentences into token-budgeted groups with overlap.

        A sentence longer than chunk_size_tokens on its own becomes its own
        oversized chunk rather than being cut mid-word - an oversized chunk is
        measurable and honest; a mid-word cut corrupts the text silently.
        """
        groups: List[List[str]] = []
        current: List[str] = []
        current_tokens = 0

        for sentence in sentences:
            sentence_tokens = count_tokens(sentence, self.encoding_name)

            if current and current_tokens + sentence_tokens > self.chunk_size_tokens:
                groups.append(current)
                # Build overlap: walk back from the end of `current` until the
                # overlap token budget is spent.
                overlap: List[str] = []
                overlap_tokens = 0
                for s in reversed(current):
                    t = count_tokens(s, self.encoding_name)
                    if overlap_tokens + t > self.overlap_tokens:
                        break
                    overlap.insert(0, s)
                    overlap_tokens += t
                current = overlap
                current_tokens = overlap_tokens

            current.append(sentence)
            current_tokens += sentence_tokens

        if current:
            groups.append(current)
        return groups

    def chunk_document(self, document: RetrievedDocument) -> List[Chunk]:
        sentences = split_sentences(document.text)
        if not sentences:
            return []

        groups = self._pack_sentences(sentences)
        meta = document.metadata

        chunks: List[Chunk] = []
        for index, group in enumerate(groups):
            text = " ".join(group).strip()
            if len(text) < self.min_chunk_chars and len(groups) > 1:
                continue  # drop trailing scraps rather than pad them with filler
            chunks.append(Chunk(
                chunk_id=stable_hash(document.doc_id, str(index), text[:64]),
                doc_id=document.doc_id,
                chunk_index=index,
                text=text,
                token_count=count_tokens(text, self.encoding_name),
                source_title=meta.title,
                source_url=meta.url,
                source_type=meta.source_type,
                source_name=meta.source_name,
                retrieved_at=meta.retrieved_at,
                extra={"total_chunks_in_doc": len(groups)},
            ))
        return chunks

    def chunk_documents(self, documents: List[RetrievedDocument]) -> List[Chunk]:
        chunks: List[Chunk] = []
        for doc in documents:
            chunks.extend(self.chunk_document(doc))
        return chunks
