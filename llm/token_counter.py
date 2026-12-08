"""Stage 11 — Token measurement.

Provides a single, shared token counter used by both pipelines to guarantee
that every token count in the comparison table is produced by the same code path.
"""

from __future__ import annotations

import tiktoken


class TokenCounter:
    """Wrap tiktoken so every module uses the same encoding."""

    def __init__(self, encoding_name: str = "o200k_base") -> None:
        try:
            self._enc = tiktoken.get_encoding(encoding_name)
        except Exception:
            self._enc = tiktoken.get_encoding("cl100k_base")
        self.encoding_name = encoding_name

    # ------------------------------------------------------------------ #
    def count(self, text: str) -> int:
        """Return the number of tokens in *text*."""
        if not text:
            return 0
        return len(self._enc.encode(text))

    def count_messages(self, messages: list[dict]) -> int:
        """Count tokens across a list of {role, content} dicts (OpenAI-style)."""
        total = 0
        for msg in messages:
            total += self.count(msg.get("content", ""))
            total += 4  # per-message overhead (role + separators)
        total += 2  # priming tokens
        return total

    def truncate(self, text: str, max_tokens: int) -> str:
        """Hard-truncate *text* to at most *max_tokens* tokens."""
        tokens = self._enc.encode(text)
        if len(tokens) <= max_tokens:
            return text
        return self._enc.decode(tokens[:max_tokens])

    def describe(self) -> dict:
        return {"encoding": self.encoding_name}
