"""Centralised configuration for the DCR project.

Design rule for this file:
    Every tunable experimental parameter lives here, so that any experiment can be
    described completely by (query, settings snapshot, code version). Nothing that
    affects a measured number should be buried inside a module.

Secrets rule:
    API keys are read from the process environment (loaded from a local .env that is
    git-ignored). They are never written to defaults, never printed, never stored in
    experiment records.

Missing-value rule:
    Values that must not be guessed (notably LLM pricing) are Optional and default to
    None. Downstream code is required to report "N/A" instead of inventing a number.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# override=False so that a real shell environment variable always wins over .env
load_dotenv(PROJECT_ROOT / ".env", override=False)


# --------------------------------------------------------------------------- #
# Typed environment readers
# --------------------------------------------------------------------------- #
def _str(key: str, default: str) -> str:
    raw = os.getenv(key)
    return raw.strip() if raw and raw.strip() else default


def _int(key: str, default: int) -> int:
    try:
        return int(_str(key, str(default)))
    except ValueError:
        return default


def _float(key: str, default: float) -> float:
    try:
        return float(_str(key, str(default)))
    except ValueError:
        return default


def _bool(key: str, default: bool) -> bool:
    return _str(key, "true" if default else "false").lower() in {"1", "true", "yes", "on"}


def _opt_float(key: str) -> Optional[float]:
    """Return None when the variable is unset or unparseable.

    Used for pricing. None propagates to the dashboard as N/A rather than 0.0,
    because 0.0 would be a fabricated measurement.
    """
    raw = os.getenv(key)
    if raw is None or not raw.strip():
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _opt_str(key: str) -> Optional[str]:
    raw = os.getenv(key)
    return raw.strip() if raw and raw.strip() else None


# --------------------------------------------------------------------------- #
# Settings groups
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Paths:
    root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"
    experiments_dir: Path = PROJECT_ROOT / "data" / "experiments"
    cache_dir: Path = PROJECT_ROOT / "data" / "cache"

    def ensure(self) -> None:
        for p in (self.data_dir, self.chroma_dir, self.experiments_dir, self.cache_dir):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class GatewaySettings:
    """Stage 2. External knowledge acquisition."""
    wikipedia_enabled: bool = field(default_factory=lambda: _bool("GATEWAY_WIKIPEDIA_ENABLED", True))
    wikipedia_language: str = field(default_factory=lambda: _str("GATEWAY_WIKIPEDIA_LANGUAGE", "en"))
    wikipedia_max_pages: int = field(default_factory=lambda: _int("GATEWAY_WIKIPEDIA_MAX_PAGES", 3))

    # Web/API source. 'duckduckgo' is a zero-key public provider and is enabled by default.
    # To use Tavily or Serper set GATEWAY_WEB_PROVIDER=tavily|serper and WEB_SEARCH_API_KEY.
    web_enabled: bool = field(default_factory=lambda: _bool("GATEWAY_WEB_ENABLED", True))
    web_provider: str = field(default_factory=lambda: _str("GATEWAY_WEB_PROVIDER", "duckduckgo"))
    web_max_results: int = field(default_factory=lambda: _int("GATEWAY_WEB_MAX_RESULTS", 3))
    web_urls: List[str] = field(default_factory=lambda: [
        u.strip() for u in _str("GATEWAY_WEB_URLS", "").split(",") if u.strip()])

    request_timeout_s: float = field(default_factory=lambda: _float("GATEWAY_TIMEOUT_S", 15.0))
    user_agent: str = field(default_factory=lambda: _str(
        "GATEWAY_USER_AGENT", "DCR-Research-Prototype/0.1 (academic project; contact: set-in-env)"))

    # A document shorter than this is a stub; keeping it would add provenance noise
    # without adding answerable content.
    min_document_chars: int = field(default_factory=lambda: _int("GATEWAY_MIN_DOC_CHARS", 200))

    # Raw-response cache: keeps repeated experiment runs reproducible and polite to the API.
    cache_enabled: bool = field(default_factory=lambda: _bool("GATEWAY_CACHE_ENABLED", True))
    cache_ttl_hours: float = field(default_factory=lambda: _float("GATEWAY_CACHE_TTL_HOURS", 168.0))

    @property
    def web_api_key(self) -> Optional[str]:
        """Read lazily so the key never enters a settings snapshot."""
        return _opt_str("WEB_SEARCH_API_KEY")


@dataclass(frozen=True)
class ChunkingSettings:
    """Stage 3. Chunk size directly affects every downstream token measurement."""
    chunk_size_tokens: int = field(default_factory=lambda: _int("CHUNK_SIZE_TOKENS", 256))
    chunk_overlap_tokens: int = field(default_factory=lambda: _int("CHUNK_OVERLAP_TOKENS", 40))
    min_chunk_chars: int = field(default_factory=lambda: _int("MIN_CHUNK_CHARS", 120))


@dataclass(frozen=True)
class VectorStoreSettings:
    """Stage 4."""
    collection_name: str = field(default_factory=lambda: _str("CHROMA_COLLECTION", "dcr_knowledge_cache"))
    persist: bool = field(default_factory=lambda: _bool("CHROMA_PERSIST", True))
    distance_metric: str = field(default_factory=lambda: _str("CHROMA_DISTANCE", "cosine"))


@dataclass(frozen=True)
class RetrievalSettings:
    """Stages 5-7. The hybrid weights are NOT assumed optimal; they are a variable."""
    embedding_model: str = field(default_factory=lambda: _str(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    bm25_top_k: int = field(default_factory=lambda: _int("BM25_TOP_K", 20))
    dense_top_k: int = field(default_factory=lambda: _int("DENSE_TOP_K", 20))
    hybrid_top_k: int = field(default_factory=lambda: _int("HYBRID_TOP_K", 20))
    alpha_bm25: float = field(default_factory=lambda: _float("HYBRID_ALPHA_BM25", 0.4))
    beta_dense: float = field(default_factory=lambda: _float("HYBRID_BETA_DENSE", 0.6))
    score_normalisation: str = field(default_factory=lambda: _str("HYBRID_NORMALISATION", "min_max"))
    fusion_method: str = field(default_factory=lambda: _str("HYBRID_FUSION_METHOD", "weighted_sum"))
    naive_top_k: int = field(default_factory=lambda: _int("NAIVE_TOP_K", 5))

    @property
    def normalisation(self) -> str:
        return self.score_normalisation


@dataclass(frozen=True)
class RerankSettings:
    """Stage 8.

    Note on model substitution:
        Cross-Encoder re-ranking (cross-encoder/ms-marco-MiniLM-L-6-v2) is used as
        the default substitute for ColBERT/RAGatouille due to Windows packaging
        incompatibilities in RAGatouille's `voyager` dependency.
    """
    enabled: bool = field(default_factory=lambda: _bool("RERANK_ENABLED", True))
    model: str = field(default_factory=lambda: _str(
        "RERANK_MODEL", _str("COLBERT_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")))
    top_k: int = field(default_factory=lambda: _int("RERANK_TOP_K", 8))
    batch_size: int = field(default_factory=lambda: _int("RERANK_BATCH_SIZE", 16))


@dataclass(frozen=True)
class OptimizationSettings:
    """Stages 9-11."""
    dspy_enabled: bool = field(default_factory=lambda: _bool("DSPY_ENABLED", True))
    dspy_model: Optional[str] = field(default_factory=lambda: _opt_str("DSPY_MODEL"))
    dspy_max_tokens: int = field(default_factory=lambda: _int("DSPY_MAX_TOKENS", 800))
    dspy_temperature: float = field(default_factory=lambda: _float("DSPY_TEMPERATURE", 0.0))
    dspy_timeout_s: float = field(default_factory=lambda: _float("DSPY_TIMEOUT_S", 30.0))
    compression_enabled: bool = field(default_factory=lambda: _bool("COMPRESSION_ENABLED", True))
    compression_strategy: str = field(default_factory=lambda: _str("COMPRESSION_STRATEGY", "query_aware_sentence"))
    compression_target_ratio: float = field(default_factory=lambda: _float("COMPRESSION_TARGET_RATIO", 0.5))
    sentence_keep_threshold: float = field(default_factory=lambda: _float("SENTENCE_KEEP_THRESHOLD", 0.25))
    context_token_budget: int = field(default_factory=lambda: _int("CONTEXT_TOKEN_BUDGET", 1200))


@dataclass(frozen=True)
class LLMSettings:
    """Stage 12. Both pipelines MUST read from this single object (Section 15)."""
    provider: str = field(default_factory=lambda: _str("LLM_PROVIDER", "openai"))
    model: str = field(default_factory=lambda: _str("LLM_MODEL", "gpt-4o-mini"))
    base_url: Optional[str] = field(default_factory=lambda: _opt_str("LLM_BASE_URL"))
    temperature: float = field(default_factory=lambda: _float("LLM_TEMPERATURE", 0.0))
    max_output_tokens: int = field(default_factory=lambda: _int("LLM_MAX_OUTPUT_TOKENS", 512))
    timeout_s: float = field(default_factory=lambda: _float("LLM_TIMEOUT_S", 60.0))
    max_retries: int = field(default_factory=lambda: _int("LLM_MAX_RETRIES", 2))
    tokenizer_encoding: str = field(default_factory=lambda: _str("TOKENIZER_ENCODING", "o200k_base"))
    system_prompt: str = field(default_factory=lambda: _str(
        "LLM_SYSTEM_PROMPT",
        "You are a precise assistant. Answer using ONLY the provided context. "
        "If the context does not contain the answer, say so explicitly."))

    @property
    def api_key(self) -> Optional[str]:
        """Read lazily so the key is never captured in a settings snapshot."""
        return _opt_str("LLM_API_KEY")


@dataclass(frozen=True)
class PricingSettings:
    """Section 18. None means N/A, never 0."""
    currency: str = field(default_factory=lambda: _str("PRICING_CURRENCY", "USD"))
    input_price_per_1m: Optional[float] = field(default_factory=lambda: _opt_float("PRICE_INPUT_PER_1M"))
    output_price_per_1m: Optional[float] = field(default_factory=lambda: _opt_float("PRICE_OUTPUT_PER_1M"))

    @property
    def configured(self) -> bool:
        return self.input_price_per_1m is not None and self.output_price_per_1m is not None


@dataclass(frozen=True)
class EvaluationSettings:
    """Stage 16."""
    ragas_enabled: bool = field(default_factory=lambda: _bool("RAGAS_ENABLED", True))
    storage_backend: str = field(default_factory=lambda: _str("EXPERIMENT_STORAGE", "sqlite"))
    sqlite_filename: str = field(default_factory=lambda: _str("EXPERIMENT_DB", "experiments.sqlite3"))
    runs_per_query: int = field(default_factory=lambda: _int("RUNS_PER_QUERY", 1))
    random_seed: int = field(default_factory=lambda: _int("RANDOM_SEED", 42))


@dataclass(frozen=True)
class Settings:
    app_name: str = "DCR - Dynamic Context Compression and Re-ranking Engine"
    version: str = "0.11.0-stage11"
    paths: Paths = field(default_factory=Paths)
    gateway: GatewaySettings = field(default_factory=GatewaySettings)
    chunking: ChunkingSettings = field(default_factory=ChunkingSettings)
    vector_store: VectorStoreSettings = field(default_factory=VectorStoreSettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    rerank: RerankSettings = field(default_factory=RerankSettings)
    optimization: OptimizationSettings = field(default_factory=OptimizationSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)
    pricing: PricingSettings = field(default_factory=PricingSettings)
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)

    # ----------------------------------------------------------------- #
    def validate(self) -> List[str]:
        """Return human-readable warnings. Never raises: Stage 1 must start
        even when nothing is configured yet, so the dashboard can show status."""
        issues: List[str] = []
        if self.llm.api_key is None:
            issues.append("LLM_API_KEY is not set - LLM calls (Stage 12+) will fail.")
        if not self.pricing.configured:
            issues.append("Pricing is not configured - cost will be reported as N/A.")
        weight_sum = self.retrieval.alpha_bm25 + self.retrieval.beta_dense
        if abs(weight_sum - 1.0) > 1e-6:
            issues.append(
                f"Hybrid weights sum to {weight_sum:.3f}, not 1.0 - scores stay comparable "
                "only if you normalise deliberately.")
        if self.chunking.chunk_overlap_tokens >= self.chunking.chunk_size_tokens:
            issues.append("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS.")
        if not (0.0 < self.optimization.compression_target_ratio <= 1.0):
            issues.append("COMPRESSION_TARGET_RATIO must be in (0, 1].")
        if not (self.gateway.wikipedia_enabled or self.gateway.web_enabled):
            issues.append("No retrieval source is enabled - the gateway will return nothing.")
        if self.gateway.web_enabled and self.gateway.web_provider == "none":
            issues.append("GATEWAY_WEB_ENABLED=true but GATEWAY_WEB_PROVIDER is 'none'.")
        if (self.gateway.web_enabled and self.gateway.web_provider in {"tavily", "serper"}
                and self.gateway.web_api_key is None):
            issues.append(
                f"Web provider '{self.gateway.web_provider}' needs WEB_SEARCH_API_KEY.")
        return issues

    def snapshot(self) -> Dict[str, Any]:
        """Secret-free dict, safe to store next to every experiment record."""
        def dump(obj: Any) -> Any:
            if hasattr(obj, "__dataclass_fields__"):
                return {k: dump(getattr(obj, k)) for k in obj.__dataclass_fields__}
            if isinstance(obj, Path):
                return str(obj)
            return obj

        data = dump(self)
        data["paths"] = {k: str(v) for k, v in data["paths"].items()}
        data["llm"].pop("api_key", None)   # defensive: these are properties, not fields
        data["gateway"].pop("web_api_key", None)
        data["llm_api_key_present"] = self.llm.api_key is not None
        data["web_api_key_present"] = self.gateway.web_api_key is not None
        return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.paths.ensure()
    return settings
