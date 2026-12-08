"""Small shared utilities. Kept deliberately thin - no business logic here."""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from typing import Dict, Iterator, Optional


def mask_secret(value: Optional[str], keep: int = 4) -> str:
    """Render a secret for display without leaking it."""
    if not value:
        return "NOT SET"
    if len(value) <= keep:
        return "*" * len(value)
    return f"{'*' * 8}{value[-keep:]}"


def new_id(prefix: str = "exp") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Stopwatch:
    """Millisecond timer used for every latency measurement in the project.

    Uses perf_counter so results are monotonic and unaffected by clock changes.
    """

    def __init__(self) -> None:
        self._start: Optional[float] = None
        self.elapsed_ms: Optional[float] = None

    def __enter__(self) -> "Stopwatch":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        assert self._start is not None
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0
        return None


@contextmanager
def measure(store: Dict[str, Optional[float]], key: str) -> Iterator[None]:
    """Record elapsed milliseconds into `store[key]`."""
    start = time.perf_counter()
    try:
        yield
    finally:
        store[key] = (time.perf_counter() - start) * 1000.0


def na(value, fmt: str = "{:.2f}") -> str:
    """Format a value, or return 'N/A' when it is None.

    Central to the project rule that unmeasured values are never printed as 0.
    """
    if value is None:
        return "N/A"
    try:
        return fmt.format(value)
    except (ValueError, TypeError):
        return str(value)
