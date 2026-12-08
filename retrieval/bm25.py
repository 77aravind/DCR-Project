"""Stage 5: BM25 lexical retrieval.

Runs over the SAME corpus that Stage 4 cached (Section 10: "hybrid retrieval
combines lexical and semantic results" - both must score the same chunk set,
or a comparison between them is meaningless).

rank-bm25 needs raw text held in memory and does not persist an index, so this
class rebuilds its index from the ChromaDB corpus on load. That's a deliberate
simplicity choice for Phase 1: exact, no separate index files to keep in sync,
and cheap enough at prototype corpus sizes. If corpus size becomes a problem in
Phase 2, this class's public interface (`index_size`, `search`) would not need
to change even if the internal storage did.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Okapi

# Minimal, dependency-free tokenizer for BM25. Deliberately NOT the LLM tokenizer
# (ingestion/tokenizer_utils.py) - BM25 wants word-level tokens for term matching,
# not sub-word BPE tokens, which would fragment matches on common words.
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "is",
    "are", "was", "were", "be", "been", "it", "its", "this", "that", "as",
    "by", "with", "from", "into", "than", "then", "so", "but", "not",
})


def tokenize(text: str) -> List[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if t not in _STOPWORDS]


@dataclass
class BM25Hit:
    chunk_id: str
    doc_id: str
    text: str
    score: float
    rank: int
    metadata: Dict[str, Any] = field(default_factory=dict)


class BM25Retriever:
    def __init__(self) -> None:
        self._chunk_ids: List[str] = []
        self._texts: List[str] = []
        self._metadatas: List[Dict[str, Any]] = []
        self._bm25: Optional[BM25Okapi] = None

    @property
    def index_size(self) -> int:
        return len(self._chunk_ids)

    def build_from_corpus(self, chunk_ids: List[str], documents: List[str],
                          metadatas: List[Dict[str, Any]]) -> None:
        """Rebuild the lexical index from the current ChromaDB corpus.

        Chunks with no lexical content after tokenization (e.g. content that is
        entirely numbers-as-symbols or another script BM25's tokenizer can't
        split) are kept in the corpus (so IDs/positions still line up) but will
        simply never score above zero - which is the honest outcome, not an error.
        """
        self._chunk_ids = list(chunk_ids)
        self._texts = list(documents)
        self._metadatas = list(metadatas)
        if not self._texts:
            self._bm25 = None
            return
        tokenized_corpus = [tokenize(t) for t in self._texts]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query: str, top_k: int,
               allowed_doc_ids: Optional[Iterable[str]] = None) -> List[BM25Hit]:
        if self._bm25 is None or self.index_size == 0:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []  # a query with no scoreable terms honestly returns nothing

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        allowed_set = set(allowed_doc_ids) if allowed_doc_ids is not None else None

        hits: List[BM25Hit] = []
        for idx in ranked_indices:
            doc_id = self._metadatas[idx].get("doc_id", "")
            if allowed_set is not None and doc_id not in allowed_set:
                continue
            score = float(scores[idx])
            if score <= 0.0:
                continue  # a zero/negative BM25 score is not a meaningful match
            hits.append(BM25Hit(
                chunk_id=self._chunk_ids[idx], doc_id=doc_id,
                text=self._texts[idx], score=score, rank=len(hits), metadata=self._metadatas[idx],
            ))
            if len(hits) >= top_k:
                break
        return hits

