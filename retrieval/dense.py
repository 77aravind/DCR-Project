"""Stage 6 - dense (semantic) retrieval with Sentence Transformers.

    Query -> embedding -> cosine similarity over cached chunk embeddings -> top-k

Design decisions and why
------------------------
1. The retriever keeps its own normalised embedding matrix instead of relying on
   ChromaDB's vector search. Stage 4 wired ChromaDB to a *placeholder*
   non-semantic embedder, and silently mixing that with a real model would make
   the Stage 7 comparison meaningless. Rebuilding here mirrors the Stage 5 BM25
   pattern (`rebuild(corpus)` from the cache), so both retrievers see exactly
   the same corpus - a precondition for a fair hybrid comparison.
2. The encoder is injected. Tests run with a deterministic fake encoder, so the
   test suite never downloads a model and stays runnable offline.
3. Embeddings are cached on disk, keyed by (model name, chunk text) hash. Adding
   one new chunk re-embeds one chunk, not the whole corpus. The key is
   content-addressed, so re-chunking or re-ingesting identical text is free.
4. Nothing is fabricated: an empty index returns an empty result list, and
   `index_size` reports the real number of embedded chunks.

First run downloads the model (all-MiniLM-L6-v2 is ~90 MB) and needs network
access; afterwards it loads from the local HuggingFace cache.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from retrieval.results import Candidate, extract_chunk_id, stable_chunk_id

LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Encoder(Protocol):
    """Minimal contract the dense retriever needs from an embedding model."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - protocol
        """Return a (len(texts), dim) float array."""

    @property
    def name(self) -> str:  # pragma: no cover - protocol
        ...


@dataclass
class DenseHit:
    """One semantically retrieved chunk. `score` is raw cosine similarity."""

    chunk_id: str
    text: str
    metadata: Mapping[str, Any]
    score: float
    rank: int

    @property
    def similarity_label(self) -> str:
        return "measured cosine similarity"


@dataclass
class DenseIndexReport:
    """What actually happened during a rebuild - all measured, none estimated."""

    chunks_indexed: int = 0
    newly_embedded: int = 0
    reused_from_cache: int = 0
    embedding_dim: Optional[int] = None
    model: str = ""
    latency_ms: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "chunks_indexed": self.chunks_indexed,
            "newly_embedded": self.newly_embedded,
            "reused_from_cache": self.reused_from_cache,
            "embedding_dim": self.embedding_dim if self.embedding_dim is not None else "N/A",
            "model": self.model,
            "latency_ms": {k: round(v, 1) for k, v in self.latency_ms.items()},
        }


class SentenceTransformerEncoder:
    """Lazy wrapper around `sentence_transformers.SentenceTransformer`.

    The model is loaded on first `encode` call, not at construction, so that
    importing this module (or opening the dashboard) never triggers a download.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = 32,
                 device: Optional[str] = None) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._device = device
        self._model: Any = None

    @property
    def name(self) -> str:
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "sentence-transformers is not installed. Stage 6 needs it: "
                "pip install 'sentence-transformers>=3.0.0'"
            ) from exc
        started = time.perf_counter()
        try:
            self._model = SentenceTransformer(self._model_name, device=self._device, local_files_only=True)
        except Exception:
            self._model = SentenceTransformer(self._model_name, device=self._device)
        LOGGER.info("loaded embedding model %s in %.1f ms", self._model_name,
                    (time.perf_counter() - started) * 1000)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        self.load()
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,  # normalised centrally in this module
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class EmbeddingCache:
    """Content-addressed embedding cache persisted as a single .npz per model."""

    def __init__(self, directory: Optional[Path], model_name: str) -> None:
        self.model_name = model_name
        self.directory = Path(directory) if directory is not None else None
        self._vectors: Dict[str, np.ndarray] = {}
        self._dirty = False
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._load()

    # -- keys ------------------------------------------------------------
    def key(self, text: str) -> str:
        digest = hashlib.sha256(f"{self.model_name}\x00{text}".encode("utf-8"))
        return digest.hexdigest()

    # -- paths -----------------------------------------------------------
    @property
    def _slug(self) -> str:
        return self.model_name.replace("/", "__").replace(":", "_")

    @property
    def _npz_path(self) -> Optional[Path]:
        return None if self.directory is None else self.directory / f"{self._slug}.npz"

    @property
    def _meta_path(self) -> Optional[Path]:
        return None if self.directory is None else self.directory / f"{self._slug}.json"

    # -- io --------------------------------------------------------------
    def _load(self) -> None:
        path = self._npz_path
        if path is None or not path.exists():
            return
        try:
            with np.load(path, allow_pickle=False) as payload:
                keys = payload["keys"]
                vectors = payload["vectors"]
            self._vectors = {str(k): np.asarray(v, dtype=np.float32)
                             for k, v in zip(keys, vectors)}
            LOGGER.info("embedding cache: loaded %d vectors for %s",
                        len(self._vectors), self.model_name)
        except Exception as exc:  # corrupt or partially written cache
            LOGGER.warning("embedding cache unreadable (%s); starting empty", exc)
            self._vectors = {}

    def flush(self) -> None:
        path = self._npz_path
        if path is None or not self._dirty or not self._vectors:
            return
        keys = list(self._vectors)
        matrix = np.vstack([self._vectors[k] for k in keys]).astype(np.float32)
        # np.savez appends ".npz" unless the name already ends with it, so the
        # temp name must end in .npz for the later rename to find the file.
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, keys=np.array(keys), vectors=matrix)
        tmp.replace(path)  # atomic: a crash mid-write cannot corrupt the cache
        meta = self._meta_path
        if meta is not None:
            meta.write_text(json.dumps(
                {"model": self.model_name, "vectors": len(keys), "dim": int(matrix.shape[1])},
                indent=2), encoding="utf-8")
        self._dirty = False

    # -- access ----------------------------------------------------------
    def get(self, text: str) -> Optional[np.ndarray]:
        return self._vectors.get(self.key(text))

    def put(self, text: str, vector: np.ndarray) -> None:
        self._vectors[self.key(text)] = np.asarray(vector, dtype=np.float32)
        self._dirty = True

    def __len__(self) -> int:
        return len(self._vectors)


def _iter_corpus(corpus: Any) -> Iterable[Tuple[str, str, Mapping[str, Any]]]:
    """Accept the several corpus shapes Stages 4-5 hand around.

    Supported:
      * ChromaDB-style dict: {"ids": [...], "documents": [...], "metadatas": [...]}
      * iterable of (chunk_id, text, metadata) tuples
      * iterable of objects with .text / .metadata (ids derived if absent)
      * iterable of dicts with "text"/"document" keys
    """
    if isinstance(corpus, Mapping):
        ids = list(corpus.get("ids") or [])
        documents = list(corpus.get("documents") or [])
        metadatas = list(corpus.get("metadatas") or [])
        for position, text in enumerate(documents):
            text = text or ""
            chunk_id = (str(ids[position]) if position < len(ids) and ids[position]
                        else stable_chunk_id(text))
            meta = metadatas[position] if position < len(metadatas) else None
            yield chunk_id, text, dict(meta) if isinstance(meta, Mapping) else {}
        return

    for item in corpus or []:
        if isinstance(item, tuple) and len(item) == 3:
            chunk_id, text, meta = item
            text = text or ""
            yield (str(chunk_id) if chunk_id else stable_chunk_id(text), text,
                   dict(meta) if isinstance(meta, Mapping) else {})
        elif isinstance(item, Mapping):
            text = item.get("text") or item.get("document") or ""
            meta = item.get("metadata") or {}
            chunk_id = item.get("chunk_id") or item.get("id") or stable_chunk_id(text)
            yield str(chunk_id), text, dict(meta) if isinstance(meta, Mapping) else {}
        else:
            text = getattr(item, "text", "") or ""
            yield extract_chunk_id(item, text), text, dict(getattr(item, "metadata", {}) or {})


class DenseRetriever:
    """Semantic retrieval over the chunks currently held in the knowledge cache."""

    def __init__(self, settings: Any = None, encoder: Optional[Encoder] = None,
                 cache_dir: Optional[Path] = None, model_name: Optional[str] = None,
                 default_top_k: Optional[int] = None) -> None:
        self.settings = settings
        self.model_name = (model_name
                           or _setting(settings, "retrieval", "embedding_model", DEFAULT_MODEL))
        self.default_top_k = int(default_top_k
                                 or _setting(settings, "retrieval", "dense_top_k", 20))
        self._encoder: Encoder = encoder or SentenceTransformerEncoder(self.model_name)
        self.cache = EmbeddingCache(cache_dir if cache_dir is not None
                                    else _embedding_cache_dir(settings),
                                    self.model_name)

        self._ids: List[str] = []
        self._texts: List[str] = []
        self._metadatas: List[Mapping[str, Any]] = []
        self._matrix: Optional[np.ndarray] = None  # (n, dim), L2-normalised rows
        self.last_report = DenseIndexReport(model=self.model_name)

    # -- properties ------------------------------------------------------
    @property
    def index_size(self) -> int:
        return 0 if self._matrix is None else int(self._matrix.shape[0])

    @property
    def embedding_dim(self) -> Optional[int]:
        return None if self._matrix is None or self._matrix.size == 0 else int(self._matrix.shape[1])

    @property
    def is_semantic(self) -> bool:
        """True - unlike the Stage 4 placeholder embedder used by ChromaDB."""
        return True

    @property
    def encoder_label(self) -> str:
        return f"{self.model_name} (Sentence Transformers)"

    # -- indexing --------------------------------------------------------
    def rebuild(self, corpus: Any) -> DenseIndexReport:
        """Embed every chunk in `corpus`, reusing cached vectors where possible."""
        started = time.perf_counter()
        ids: List[str] = []
        texts: List[str] = []
        metadatas: List[Mapping[str, Any]] = []
        for chunk_id, text, meta in _iter_corpus(corpus):
            if not text.strip():
                continue  # empty chunk: skip rather than embed whitespace
            ids.append(chunk_id)
            texts.append(text)
            metadatas.append(meta)

        report = DenseIndexReport(model=self.model_name)
        if not texts:
            self._ids, self._texts, self._metadatas, self._matrix = [], [], [], None
            report.latency_ms["total"] = (time.perf_counter() - started) * 1000
            self.last_report = report
            return report

        cached: Dict[int, np.ndarray] = {}
        missing_positions: List[int] = []
        for position, text in enumerate(texts):
            vector = self.cache.get(text)
            if vector is None:
                missing_positions.append(position)
            else:
                cached[position] = vector

        encode_ms = 0.0
        if missing_positions:
            encode_started = time.perf_counter()
            fresh = self._encoder.encode([texts[p] for p in missing_positions])
            encode_ms = (time.perf_counter() - encode_started) * 1000
            if fresh.shape[0] != len(missing_positions):
                raise RuntimeError(
                    f"encoder returned {fresh.shape[0]} vectors for "
                    f"{len(missing_positions)} texts"
                )
            for position, vector in zip(missing_positions, fresh):
                vector = np.asarray(vector, dtype=np.float32)
                cached[position] = vector
                self.cache.put(texts[position], vector)
            self.cache.flush()

        matrix = np.vstack([cached[p] for p in range(len(texts))]).astype(np.float32)
        self._matrix = _l2_normalise(matrix)
        self._ids, self._texts, self._metadatas = ids, texts, metadatas

        report.chunks_indexed = len(ids)
        report.newly_embedded = len(missing_positions)
        report.reused_from_cache = len(ids) - len(missing_positions)
        report.embedding_dim = int(matrix.shape[1])
        report.latency_ms["encode"] = encode_ms
        report.latency_ms["total"] = (time.perf_counter() - started) * 1000
        self.last_report = report
        return report

    # -- search ----------------------------------------------------------
    def search(self, query: str, top_k: Optional[int] = None,
               allowed_doc_ids: Optional[Iterable[str]] = None) -> List[DenseHit]:
        """Return the top-k chunks by cosine similarity to `query`."""
        if self._matrix is None or self._matrix.size == 0:
            return []
        if not query or not query.strip():
            return []
        # `top_k or default` would silently turn an explicit 0 into the default.
        k = self.default_top_k if top_k is None else int(top_k)
        if k <= 0:
            return []

        query_vector = self._encoder.encode([query])
        query_vector = _l2_normalise(np.asarray(query_vector, dtype=np.float32))
        if query_vector.shape[1] != self._matrix.shape[1]:
            raise RuntimeError(
                "query embedding dimension "
                f"{query_vector.shape[1]} != index dimension {self._matrix.shape[1]}. "
                "The index was built with a different model; rebuild it."
            )

        similarities = (self._matrix @ query_vector[0]).astype(float)

        allowed_set = set(allowed_doc_ids) if allowed_doc_ids is not None else None
        if allowed_set is not None:
            candidate_indices = [
                i for i, meta in enumerate(self._metadatas)
                if meta.get("doc_id", "") in allowed_set
            ]
            if not candidate_indices:
                return []
            candidate_indices_arr = np.array(candidate_indices, dtype=int)
            sub_sims = similarities[candidate_indices_arr]
            sub_k = min(k, len(candidate_indices_arr))
            top_unsorted = np.argpartition(-sub_sims, sub_k - 1)[:sub_k]
            sub_order = top_unsorted[np.argsort(-sub_sims[top_unsorted])]
            order = candidate_indices_arr[sub_order]
        else:
            k = min(k, similarities.shape[0])
            top_unsorted = np.argpartition(-similarities, k - 1)[:k]
            order = top_unsorted[np.argsort(-similarities[top_unsorted])]

        return [
            DenseHit(
                chunk_id=self._ids[int(i)],
                text=self._texts[int(i)],
                metadata=self._metadatas[int(i)],
                score=float(similarities[int(i)]),
                rank=rank,
            )
            for rank, i in enumerate(order, start=1)
        ]

    def as_candidates(self, query: str, top_k: Optional[int] = None,
                      allowed_doc_ids: Optional[Iterable[str]] = None) -> List[Candidate]:
        """Search and adapt straight into the Stage 7 fusion shape."""
        return [
            Candidate(chunk_id=h.chunk_id, text=h.text, metadata=h.metadata,
                      score=h.score, rank=h.rank, origin="dense")
            for h in self.search(query, top_k, allowed_doc_ids=allowed_doc_ids)
        ]

    def stats(self) -> Dict[str, Any]:
        return {
            "model": self.model_name,
            "index_size": self.index_size,
            "embedding_dim": self.embedding_dim if self.embedding_dim is not None else "N/A",
            "cached_vectors": len(self.cache),
            "semantic": self.is_semantic,
            "last_rebuild": self.last_report.as_dict(),
        }

    def chroma_embedding_function(self):
        """Optional: hand this to ChromaDB to replace the Stage 4 placeholder.

        Returns a callable `list[str] -> list[list[float]]`. Not wired in by
        default - swapping it changes what is already persisted in the
        collection, so it should be a deliberate, documented migration rather
        than a silent change mid-experiment.
        """
        def embed(texts: Sequence[str]) -> List[List[float]]:
            vectors = self._encoder.encode(list(texts))
            return [v.tolist() for v in np.asarray(vectors, dtype=np.float32)]
        return embed


# ---------------------------------------------------------------------------
# settings helpers (kept tolerant: Stage 1 settings may not expose every key)
# ---------------------------------------------------------------------------
def _setting(settings: Any, section: str, key: str, default: Any) -> Any:
    if settings is None:
        return default
    holder = getattr(settings, section, None)
    if holder is None:
        return default
    value = getattr(holder, key, None)
    return default if value is None else value


def _embedding_cache_dir(settings: Any) -> Optional[Path]:
    paths = getattr(settings, "paths", None)
    if paths is None:
        return None
    for attr in ("cache_dir", "data_dir", "root"):
        base = getattr(paths, attr, None)
        if base:
            base = Path(base)
            if attr == "root":
                base = base / "data" / "cache"
            elif attr == "data_dir":
                base = base / "cache"
            return base / "embeddings"
    return None


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation, so a dot product is exactly cosine similarity."""
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0  # a zero vector stays zero instead of becoming NaN
    return (matrix / norms).astype(np.float32)
