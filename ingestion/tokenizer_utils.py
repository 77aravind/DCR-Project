"""Shared token counting used by chunking (Stage 3) AND later by Stage 11.

Chunking must measure tokens the same way the LLM's usage measurement will,
otherwise "CHUNK_SIZE_TOKENS=256" and "context is 1200 tokens" would be two
different units of measurement wearing the same name.

tiktoken is used because it's fast and the encoding name is a config value
(TOKENIZER_ENCODING) rather than hardcoded, so switching LLM providers later
doesn't require touching this file.

Offline fallback: tiktoken fetches its BPE file from a remote blob store the
first time a given encoding is used, then caches it locally. On a network that
blocks that one-time download (a locked-down campus/office proxy, or this
project's own sandboxed test environment), imports would otherwise crash
chunking entirely. If the download fails, this module falls back to a
regex-based approximate counter and every caller can see that it happened via
`using_fallback(encoding_name)` - so a fallback-derived number can be reported
as "estimated (approximate, tokenizer unavailable)" rather than silently
passed off as the real tokenizer count.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import List, Tuple

# Rough approximation only used when the real tokenizer cannot load: split on
# whitespace and punctuation runs. Consistently over/under-counts relative to a
# real BPE tokenizer, which is exactly why callers must label it as an estimate.
_APPROX_TOKEN_RE = re.compile(r"\w+|[^\w\s]")

_fallback_encodings: set = set()


@lru_cache(maxsize=4)
def _load_real_encoding(encoding_name: str):
    """Returns a tiktoken encoding, or None if it could not be loaded."""
    import tiktoken
    try:
        return tiktoken.get_encoding(encoding_name)
    except (ValueError, KeyError):
        try:
            return tiktoken.get_encoding("cl100k_base")
        except Exception:
            return None
    except Exception:
        # Typically a network error on first download (e.g. requests.HTTPError
        # behind a restrictive proxy). Token counting must degrade, not crash.
        return None


def using_fallback(encoding_name: str) -> bool:
    """True if the last count/encode/decode for this name used the approximate
    fallback rather than the real tokenizer. Callers use this to label output."""
    _load_real_encoding(encoding_name)  # ensure attempted at least once
    return encoding_name in _fallback_encodings


def _approx_encode(text: str) -> List[int]:
    """Fake 'token ids' for the fallback path: one id per matched span, so
    len(_approx_encode(text)) behaves like a token count for count_tokens()."""
    return list(range(len(_APPROX_TOKEN_RE.findall(text))))


def count_tokens(text: str, encoding_name: str) -> int:
    if not text:
        return 0
    enc = _load_real_encoding(encoding_name)
    if enc is not None:
        _fallback_encodings.discard(encoding_name)
        return len(enc.encode(text))
    _fallback_encodings.add(encoding_name)
    return len(_APPROX_TOKEN_RE.findall(text))


def encode(text: str, encoding_name: str) -> List[int]:
    if not text:
        return []
    enc = _load_real_encoding(encoding_name)
    if enc is not None:
        _fallback_encodings.discard(encoding_name)
        return enc.encode(text)
    _fallback_encodings.add(encoding_name)
    return _approx_encode(text)


def decode(token_ids: List[int], encoding_name: str) -> str:
    if not token_ids:
        return ""
    enc = _load_real_encoding(encoding_name)
    if enc is not None:
        return enc.decode(token_ids)
    # Fallback ids carry no text - callers on this path should not need decode()
    # for anything but a length check.
    return ""
