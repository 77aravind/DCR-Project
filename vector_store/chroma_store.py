"""Stage 4: persistent ChromaDB knowledge cache.

Role (Section 9): a persistent, configurable RETRIEVAL CACHE of what the
gateway has fetched so far, not a claim of global knowledge. It stores exactly
the fields Section 9 lists: doc_id, chunk_id, text, source (name/type/title/url),
retrieval timestamp, other metadata, and the embedding vector.

Duplicate handling: the chunk_id is used as the Chroma primary id, and chunk_id
is a deterministic hash of (doc_id, chunk_index, text prefix) computed in
ingestion/chunker.py. So re-ingesting the same content is naturally idempotent -
`upsert_chunks` skips re-embedding anything already present. This avoids
"unnecessary duplicate ingestion" (Section 9) without a separate dedup table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ingestion.chunker import Chunk
from utils.helpers import Stopwatch

from .embedding_functions import EmbeddingFunction


@dataclass
class QueryHit:
    """One vector-search result, kept close to Chunk's shape for downstream reuse."""
    chunk_id: str
    doc_id: str
    text: str
    distance: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def similarity(self) -> float:
        """Cosine distance -> similarity in [0, 2], monotonically decreasing in distance.
        Convenience only; retrieval code should be explicit about which one it sorts by."""
        return 1.0 - self.distance


@dataclass
class UpsertReport:
    """What actually happened on an insert, so 'avoid duplicate ingestion' is measurable."""
    requested: int = 0
    already_present: int = 0
    inserted: int = 0
    embedding_latency_ms: Optional[float] = None
    upsert_latency_ms: Optional[float] = None


class ChromaKnowledgeStore:
    def __init__(self, persist_dir: Path, collection_name: str, distance_metric: str,
                 embedding_fn: EmbeddingFunction, persist: bool = True) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.embedding_fn = embedding_fn
        self.collection_name = collection_name
        self.distance_metric = distance_metric

        if persist:
            Path(persist_dir).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=str(persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        else:
            self._client = chromadb.EphemeralClient(
                settings=ChromaSettings(anonymized_telemetry=False))

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": distance_metric},
        )

    # ------------------------------------------------------------------ #
    def count(self) -> int:
        return self._collection.count()

    def existing_ids(self, chunk_ids: Sequence[str]) -> set:
        """Which of these chunk_ids are already stored. Empty input -> empty set,
        without an unnecessary round-trip."""
        if not chunk_ids:
            return set()
        result = self._collection.get(ids=list(chunk_ids), include=[])
        return set(result.get("ids", []))

    def upsert_chunks(self, chunks: List[Chunk]) -> UpsertReport:
        """Embed and store chunks whose chunk_id is not already present.

        Embedding is skipped entirely for already-present chunks - this is the
        "avoid unnecessary duplicate ingestion" requirement made concrete: no
        wasted embedding calls, no wasted disk writes, and the report says
        exactly how many of each happened.
        """
        report = UpsertReport(requested=len(chunks))
        if not chunks:
            return report

        already = self.existing_ids([c.chunk_id for c in chunks])
        report.already_present = len(already)
        new_chunks = [c for c in chunks if c.chunk_id not in already]
        if not new_chunks:
            return report

        with Stopwatch() as embed_timer:
            embeddings = self.embedding_fn.embed([c.text for c in new_chunks])
        report.embedding_latency_ms = embed_timer.elapsed_ms

        with Stopwatch() as upsert_timer:
            self._collection.upsert(
                ids=[c.chunk_id for c in new_chunks],
                documents=[c.text for c in new_chunks],
                embeddings=embeddings,
                metadatas=[c.to_chroma_metadata() for c in new_chunks],
            )
        report.upsert_latency_ms = upsert_timer.elapsed_ms
        report.inserted = len(new_chunks)
        return report

    # ------------------------------------------------------------------ #
    def get_by_ids(self, chunk_ids: Sequence[str]) -> List[Dict[str, Any]]:
        if not chunk_ids:
            return []
        result = self._collection.get(ids=list(chunk_ids), include=["documents", "metadatas"])
        return [
            {"chunk_id": cid, "text": text, "metadata": meta}
            for cid, text, meta in zip(result["ids"], result["documents"], result["metadatas"])
        ]

    def query(self, query_text: str, top_k: int,
              where: Optional[Dict[str, Any]] = None) -> List[QueryHit]:
        """Dense vector search. `where` uses Chroma's metadata filter syntax,
        e.g. {"source_type": "wikipedia"}, and is optional."""
        if self.count() == 0:
            return []
        query_embedding = self.embedding_fn.embed([query_text])[0]
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits: List[QueryHit] = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            hits.append(QueryHit(chunk_id=cid, doc_id=meta.get("doc_id", ""),
                                 text=text, distance=dist, metadata=meta))
        return hits

    def query_by_embedding(self, embedding: List[float], top_k: int,
                           where: Optional[Dict[str, Any]] = None) -> List[QueryHit]:
        """Used by Stage 6/7 when the embedding was already computed once and
        must not be recomputed for every retrieval strategy that reuses it."""
        if self.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[embedding], n_results=min(top_k, self.count()),
            where=where, include=["documents", "metadatas", "distances"],
        )
        hits: List[QueryHit] = []
        for cid, text, meta, dist in zip(
            result.get("ids", [[]])[0], result.get("documents", [[]])[0],
            result.get("metadatas", [[]])[0], result.get("distances", [[]])[0],
        ):
            hits.append(QueryHit(chunk_id=cid, doc_id=meta.get("doc_id", ""),
                                 text=text, distance=dist, metadata=meta))
        return hits

    def all_documents_and_ids(self) -> Dict[str, List[Any]]:
        """Used by Stage 5 (BM25) which needs the full corpus, not a vector search."""
        if self.count() == 0:
            return {"ids": [], "documents": [], "metadatas": []}
        result = self._collection.get(include=["documents", "metadatas"])
        return {"ids": result["ids"], "documents": result["documents"],
                "metadatas": result["metadatas"]}

    def delete_collection(self) -> None:
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": self.distance_metric})
