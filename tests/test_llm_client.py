"""Stage 12 tests — LLMClient wrapper, token usage, cost tracking, and retries."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from config.settings import LLMSettings, PricingSettings
from llm.client import LLMClient, LLMResponse
from llm.token_counter import TokenCounter


class FakeChoice:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.message = MagicMock()
        self.message.content = content
        self.finish_reason = finish_reason


class FakeUsage:
    def __init__(self, prompt_tokens: int, completion_tokens: int, total_tokens: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens


class FakeCompletion:
    def __init__(self, content: str, prompt_tokens: int = 15, completion_tokens: int = 25) -> None:
        self.choices = [FakeChoice(content)]
        self.usage = FakeUsage(prompt_tokens, completion_tokens, prompt_tokens + completion_tokens)


def test_missing_api_key_raises_informative_error(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    llm_settings = LLMSettings()
    assert llm_settings.api_key is None

    with pytest.raises(EnvironmentError, match="LLM_API_KEY is not set"):
        LLMClient(llm_settings=llm_settings)


def test_llm_client_describe_is_secret_free(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "gsk_test_secret_key_12345")
    llm_settings = LLMSettings()
    client = LLMClient(llm_settings=llm_settings)
    desc = client.describe()

    assert "gsk_test_secret_key_12345" not in str(desc)
    assert desc["model"] == llm_settings.model
    assert desc["provider"] == llm_settings.provider
    assert "pricing_configured" in desc


def test_chat_returns_structured_llm_response(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "gsk_test_mock_key")
    llm_settings = LLMSettings()
    pricing = PricingSettings(input_price_per_1m=0.50, output_price_per_1m=1.50)
    client = LLMClient(llm_settings=llm_settings, pricing=pricing)

    mock_completion = FakeCompletion("Photosynthesis produces glucose and oxygen.", prompt_tokens=20, completion_tokens=10)

    with patch.object(client._client.chat.completions, "create", return_value=mock_completion) as mock_create:
        res = client.chat([{"role": "user", "content": "What is photosynthesis?"}])

        assert isinstance(res, LLMResponse)
        assert res.answer == "Photosynthesis produces glucose and oxygen."
        assert res.prompt_tokens == 20
        assert res.completion_tokens == 10
        assert res.total_tokens == 30
        assert res.finish_reason == "stop"
        assert res.latency_ms >= 0.0

        # Cost: (20 * 0.50 + 10 * 1.50) / 1,000,000 = (10 + 15) / 1,000,000 = 0.000025
        assert res.cost_usd == pytest.approx(0.000025)
        assert res.cost_display == "$0.000025"

        mock_create.assert_called_once()


def test_unconfigured_pricing_returns_none_and_na_display(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "gsk_test_mock_key")
    llm_settings = LLMSettings()
    pricing = PricingSettings(input_price_per_1m=None, output_price_per_1m=None)
    client = LLMClient(llm_settings=llm_settings, pricing=pricing)

    mock_completion = FakeCompletion("Test response", prompt_tokens=10, completion_tokens=5)

    with patch.object(client._client.chat.completions, "create", return_value=mock_completion):
        res = client.complete(system="You are helpful.", user="Hello")

        assert res.cost_usd is None
        assert res.cost_display == "N/A"
