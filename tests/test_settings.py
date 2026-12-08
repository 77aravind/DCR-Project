"""Stage 1 smoke tests: configuration loads, is secret-free, and validates."""

from pathlib import Path

from config.settings import Settings, get_settings


def test_settings_load():
    settings = get_settings()
    assert settings.llm.model
    assert settings.retrieval.bm25_top_k > 0
    assert settings.chunking.chunk_overlap_tokens < settings.chunking.chunk_size_tokens


def test_directories_created():
    settings = get_settings()
    assert Path(settings.paths.chroma_dir).exists()
    assert Path(settings.paths.experiments_dir).exists()


def test_snapshot_contains_no_secret(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-test-do-not-log-123456")
    settings = Settings()
    snapshot = settings.snapshot()
    assert "sk-test-do-not-log-123456" not in str(snapshot)
    assert snapshot["llm_api_key_present"] is True


def test_missing_pricing_is_none_not_zero(monkeypatch):
    monkeypatch.delenv("PRICE_INPUT_PER_1M", raising=False)
    monkeypatch.delenv("PRICE_OUTPUT_PER_1M", raising=False)
    settings = Settings()
    assert settings.pricing.input_price_per_1m is None
    assert settings.pricing.configured is False


def test_env_override(monkeypatch):
    monkeypatch.setenv("HYBRID_ALPHA_BM25", "0.7")
    monkeypatch.setenv("HYBRID_BETA_DENSE", "0.3")
    settings = Settings()
    assert settings.retrieval.alpha_bm25 == 0.7
    assert settings.retrieval.beta_dense == 0.3


def test_validate_flags_bad_weights(monkeypatch):
    monkeypatch.setenv("HYBRID_ALPHA_BM25", "0.9")
    monkeypatch.setenv("HYBRID_BETA_DENSE", "0.9")
    issues = Settings().validate()
    assert any("Hybrid weights" in issue for issue in issues)
