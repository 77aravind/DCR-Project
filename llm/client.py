"""Stage 12 — LLM client (Groq / OpenAI-compatible wrapper).

Design contract
---------------
* Both the Naive RAG pipeline (Stage 13) and the DCR pipeline (Stage 14) MUST
  import and use this single module. That is the only way to guarantee that every
  token count and latency figure in the comparison table is produced by the same
  code path (Section 15 of the project brief).

* The client wraps the ``openai`` SDK because Groq exposes an
  OpenAI-compatible REST endpoint, so the same code works unchanged for both
  providers; only the ``base_url`` and ``api_key`` differ.

* All cost calculations use ``PricingSettings``. When pricing is not configured
  the field is ``None`` and callers receive ``None`` for cost — they MUST display
  "N/A", never 0.0 (Section 18: research-integrity rule for missing measurements).

* Retries use ``tenacity`` with exponential back-off; the retry count comes from
  ``LLMSettings.max_retries``. A fresh ``openai.OpenAI`` client is created once
  and reused for the lifetime of the ``LLMClient`` instance.

Token counting
--------------
``TokenCounter`` (Stage 11) is used for both pre-call prompt counting and for
verifying / supplementing the ``usage`` object that the API returns. When the
API returns a valid ``usage`` block its numbers are preferred (they are the
ground truth for billing); the tiktoken pre-count is kept only as a cross-check
and stored in the ``LLMResponse`` for display.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import tenacity

from config.settings import LLMSettings, PricingSettings, get_settings
from llm.token_counter import TokenCounter


# --------------------------------------------------------------------------- #
# Public data types
# --------------------------------------------------------------------------- #

@dataclass
class LLMResponse:
    """Everything the caller might want from one LLM call.

    Fields deliberately mirror what the dashboard comparison table needs so that
    neither pipeline has to recompute anything downstream.
    """
    answer: str                          # stripped model output
    prompt_tokens: int                   # from API usage (preferred) or tiktoken
    completion_tokens: int               # from API usage (preferred) or tiktoken
    total_tokens: int                    # prompt + completion
    prompt_tokens_tiktoken: int          # pre-call estimate for cross-checking
    latency_ms: float                    # wall-clock time for the API round-trip
    model: str                           # echoed from settings for traceability
    cost_usd: Optional[float]            # None when pricing not configured
    finish_reason: str = "unknown"       # stop | length | content_filter | …
    raw_usage: Dict[str, Any] = field(default_factory=dict)  # verbatim API field

    @property
    def cost_display(self) -> str:
        """Human-readable cost string, guaranteed not to show 0.00 for N/A."""
        if self.cost_usd is None:
            return "N/A"
        return f"${self.cost_usd:.6f}"


# --------------------------------------------------------------------------- #
# LLM client
# --------------------------------------------------------------------------- #

class LLMClient:
    """Thin, stateless wrapper around the OpenAI-compatible chat-completions API.

    Parameters
    ----------
    llm_settings:
        Reads provider, model, base_url, temperature, max_output_tokens, etc.
    pricing:
        Used to compute ``LLMResponse.cost_usd``. Pass ``None`` to always get
        ``None`` for cost (useful in tests).
    token_counter:
        Shared ``TokenCounter`` instance (Stage 11). If omitted, one is created
        from ``llm_settings.tokenizer_encoding``.
    """

    def __init__(
        self,
        llm_settings: Optional[LLMSettings] = None,
        pricing: Optional[PricingSettings] = None,
        token_counter: Optional[TokenCounter] = None,
    ) -> None:
        settings = get_settings()
        self._cfg = llm_settings or settings.llm
        self._pricing = pricing if pricing is not None else settings.pricing
        self._tc = token_counter or TokenCounter(self._cfg.tokenizer_encoding)
        self._client = self._build_client()

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _build_client(self):
        """Instantiate the openai.OpenAI client once."""
        try:
            import openai  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "The 'openai' package is required for Stage 12. "
                "Install it with: pip install openai>=1.40.0"
            ) from exc

        api_key = self._cfg.api_key
        if not api_key:
            raise EnvironmentError(
                "LLM_API_KEY is not set. Add it to your .env file before "
                "running any pipeline that calls the LLM."
            )

        kwargs: Dict[str, Any] = {
            "api_key": api_key,
            "timeout": self._cfg.timeout_s,
            "max_retries": 0,   # we handle retries via tenacity below
        }
        if self._cfg.base_url:
            kwargs["base_url"] = self._cfg.base_url

        return openai.OpenAI(**kwargs)

    def _compute_cost(
        self, prompt_tokens: int, completion_tokens: int
    ) -> Optional[float]:
        if not self._pricing.configured:
            return None
        p = self._pricing.input_price_per_1m
        c = self._pricing.output_price_per_1m
        assert p is not None and c is not None  # mypy
        return (prompt_tokens * p + completion_tokens * c) / 1_000_000

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Send *messages* to the model and return a structured ``LLMResponse``.

        Parameters
        ----------
        messages:
            OpenAI-style list of ``{role, content}`` dicts.
        temperature:
            Override the configured temperature for this call only.
        max_tokens:
            Override the configured max_output_tokens for this call only.

        Raises
        ------
        Exception
            Re-raised after all retry attempts are exhausted.
        """
        temp = temperature if temperature is not None else self._cfg.temperature
        max_tok = max_tokens if max_tokens is not None else self._cfg.max_output_tokens

        # Pre-call token count (tiktoken estimate)
        prompt_tokens_tkt = self._tc.count_messages(messages)

        @tenacity.retry(
            stop=tenacity.stop_after_attempt(self._cfg.max_retries + 1),
            wait=tenacity.wait_exponential(multiplier=1, min=2, max=30),
            retry=tenacity.retry_if_exception_type(Exception),
            reraise=True,
        )
        def _call() -> Any:
            return self._client.chat.completions.create(
                model=self._cfg.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=temp,
                max_tokens=max_tok,
            )

        t0 = time.perf_counter()
        completion = _call()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Extract usage — prefer API numbers, fall back to tiktoken estimate
        usage = getattr(completion, "usage", None)
        raw_usage: Dict[str, Any] = {}
        if usage is not None:
            raw_usage = {
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            }

        answer_text = ""
        finish_reason = "unknown"
        if completion.choices:
            choice = completion.choices[0]
            answer_text = (choice.message.content or "").strip()
            finish_reason = getattr(choice, "finish_reason", "unknown") or "unknown"

        # Prefer API usage when available
        prompt_tokens = int(raw_usage.get("prompt_tokens") or prompt_tokens_tkt)
        completion_tokens_api = raw_usage.get("completion_tokens")
        if completion_tokens_api is not None:
            completion_tokens = int(completion_tokens_api)
        else:
            completion_tokens = self._tc.count(answer_text)

        total_tokens = prompt_tokens + completion_tokens

        return LLMResponse(
            answer=answer_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            prompt_tokens_tiktoken=prompt_tokens_tkt,
            latency_ms=latency_ms,
            model=self._cfg.model,
            cost_usd=self._compute_cost(prompt_tokens, completion_tokens),
            finish_reason=finish_reason,
            raw_usage=raw_usage,
        )

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Convenience wrapper that builds the messages list from system + user strings."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return self.chat(messages, temperature=temperature, max_tokens=max_tokens)

    # ------------------------------------------------------------------ #
    # Diagnostics
    # ------------------------------------------------------------------ #

    def describe(self) -> Dict[str, Any]:
        """Secret-free summary for experiment records and dashboard display."""
        return {
            "provider": self._cfg.provider,
            "model": self._cfg.model,
            "base_url": self._cfg.base_url,
            "temperature": self._cfg.temperature,
            "max_output_tokens": self._cfg.max_output_tokens,
            "timeout_s": self._cfg.timeout_s,
            "max_retries": self._cfg.max_retries,
            "tokenizer_encoding": self._cfg.tokenizer_encoding,
            "pricing_configured": self._pricing.configured,
        }
