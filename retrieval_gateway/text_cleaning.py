"""Normalisation shared by all source adapters.

Cleaning happens at the gateway boundary so that every downstream token count is
measured on text the LLM could actually receive - not on raw HTML or wiki markup.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

# Wikipedia trailing sections that carry no answerable content but inflate token counts.
BOILERPLATE_HEADINGS = {
    "see also", "references", "external links", "further reading", "notes",
    "bibliography", "citations", "sources", "footnotes",
}

_WS_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_HEADING_RE = re.compile(r"^\s*=+\s*(.+?)\s*=+\s*$")
_BRACKET_REF_RE = re.compile(r"\[\d{1,3}\]")
_EDIT_RE = re.compile(r"\[edit\]", flags=re.IGNORECASE)


def normalise_unicode(text: str) -> str:
    """NFKC so that typographic variants do not become distinct BM25 tokens."""
    return unicodedata.normalize("NFKC", text).replace("\u00a0", " ")


def strip_boilerplate_sections(text: str) -> str:
    """Drop wiki '== References ==' style sections and everything under them."""
    kept: list[str] = []
    skipping = False
    for line in text.splitlines():
        heading = _HEADING_RE.match(line)
        if heading:
            skipping = heading.group(1).strip().lower() in BOILERPLATE_HEADINGS
            if skipping:
                continue
        if not skipping:
            kept.append(line)
    return "\n".join(kept)


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = normalise_unicode(text)
    text = _EDIT_RE.sub(" ", text)
    text = _BRACKET_REF_RE.sub("", text)       # citation markers: [12]
    text = strip_boilerplate_sections(text)
    text = _HEADING_RE.sub(lambda m: f"\n{m.group(1)}\n", text)  # '== X ==' -> 'X'
    text = _WS_RE.sub(" ", text)
    text = _MULTI_NL_RE.sub("\n\n", text)
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(lines).strip()


def html_to_text(html: str) -> str:
    """Extract readable text from an HTML page.

    BeautifulSoup is imported lazily so that sources which never touch HTML do not
    pay the import cost.
    """
    try:
        from bs4 import BeautifulSoup
    except ImportError:  # pragma: no cover - dependency is in requirements.txt
        return clean_text(re.sub(r"<[^>]+>", " ", html))

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
        tag.decompose()
    main = soup.find("article") or soup.find("main") or soup.body or soup
    return clean_text(main.get_text(separator="\n"))


def looks_like_content(text: str, min_chars: int) -> bool:
    return bool(text) and len(text) >= min_chars


def join_paragraphs(parts: Iterable[str]) -> str:
    return "\n\n".join(p.strip() for p in parts if p and p.strip())
