"""On-disk cache for raw external retrieval.

Two reasons this exists, both experimental rather than cosmetic:

1. Reproducibility - running the same query twice during an experiment should not
   silently retrieve different source text, which would confound any comparison
   between Naive RAG and DCR.
2. Politeness - repeated experiment runs must not hammer the Wikimedia API.

The cache stores RAW source payloads. It is not the ChromaDB knowledge cache
(Stage 4), which stores embedded chunks.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

from .models import stable_hash


class GatewayCache:
    def __init__(self, directory: Path, ttl_hours: float, enabled: bool = True) -> None:
        self.directory = Path(directory)
        self.ttl_seconds = max(0.0, ttl_hours * 3600.0)
        self.enabled = enabled
        if self.enabled:
            self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.directory / f"{stable_hash(key)}.json"

    def get(self, key: str) -> Optional[Any]:
        if not self.enabled:
            return None
        path = self._path(key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None  # corrupt entry: treat as a miss, never as data
        if self.ttl_seconds and (time.time() - payload.get("stored_at", 0)) > self.ttl_seconds:
            return None
        return payload.get("value")

    def set(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        try:
            self._path(key).write_text(
                json.dumps({"key": key, "stored_at": time.time(), "value": value}),
                encoding="utf-8",
            )
        except OSError:
            pass  # cache failures must never break retrieval

    def clear(self) -> int:
        if not self.directory.exists():
            return 0
        removed = 0
        for path in self.directory.glob("*.json"):
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
        return removed
