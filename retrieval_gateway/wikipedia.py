"""Wikimedia / Wikipedia source adapter.

Implemented directly against the MediaWiki Action API rather than a wrapper library,
because the project needs three things a wrapper hides: an explicit User-Agent
(required by Wikimedia policy), explicit timeouts, and full-text search combined with
plain-text extracts in a controlled number of HTTP calls.

Two API calls per query:
  1. list=search          -> candidate page IDs ranked by MediaWiki's own relevance
  2. prop=extracts        -> plain-text content for those pages, batched
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import requests

from .base import KnowledgeSource
from .cache import GatewayCache
from .models import RetrievedDocument, SourceMetadata, SourceUnavailable, stable_hash
from .text_cleaning import clean_text, looks_like_content


class WikipediaSource(KnowledgeSource):
    source_type = "wikipedia"

    def __init__(
        self,
        language: str = "en",
        enabled: bool = True,
        timeout_s: float = 15.0,
        user_agent: str = "DCR-Research-Prototype/0.1",
        min_chars: int = 200,
        cache: Optional[GatewayCache] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.language = language
        self.enabled = enabled
        self.timeout_s = timeout_s
        self.min_chars = min_chars
        self.cache = cache
        self.name = f"Wikipedia ({language})"
        self.endpoint = f"https://{language}.wikipedia.org/w/api.php"
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept": "application/json"})

    # ------------------------------------------------------------------ #
    def is_enabled(self) -> bool:
        return self.enabled

    def _request(self, params: Dict[str, Any]) -> Dict[str, Any]:
        params = {**params, "format": "json", "formatversion": 2}
        try:
            response = self.session.get(self.endpoint, params=params, timeout=self.timeout_s)
        except requests.Timeout as exc:
            raise SourceUnavailable("timeout", f"Wikipedia request timed out after {self.timeout_s}s") from exc
        except requests.ConnectionError as exc:
            raise SourceUnavailable("network", "No connection to the Wikipedia API") from exc
        except requests.RequestException as exc:
            raise SourceUnavailable("unexpected", f"Wikipedia request failed: {exc}") from exc

        if response.status_code == 429:
            raise SourceUnavailable("http", "Wikipedia rate limit reached (HTTP 429)")
        if response.status_code >= 400:
            raise SourceUnavailable("http", f"Wikipedia returned HTTP {response.status_code}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise SourceUnavailable("parse", "Wikipedia returned a non-JSON response") from exc
        if "error" in payload:
            raise SourceUnavailable("http", f"Wikipedia API error: {payload['error'].get('info', 'unknown')}")
        return payload

    # ------------------------------------------------------------------ #
    def _rank_search_hits(self, query: str, hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Intelligently score candidate hits to prioritize exact technical acronyms
        and whole-word matches over accidental substring matches (e.g. 'RAG' vs 'Durag')."""
        q_lower = query.lower()
        q_words = [w for w in re.findall(r"\b\w+\b", q_lower)
                   if w not in {"what", "is", "are", "the", "a", "an", "how", "why", "to", "in", "of", "and"}]

        def score_hit(hit: Dict[str, Any]) -> float:
            title = hit.get("title", "")
            title_lower = title.lower()
            snippet = hit.get("snippet", "")
            score = 0.0

            if title_lower == q_lower:
                score += 10.0
            if any(w in title_lower for w in q_words):
                score += 4.0

            for w in q_words:
                # Standalone word in title (e.g. 'Rag' vs 'Durag')
                if re.search(r"\b" + re.escape(w) + r"\b", title_lower):
                    score += 5.0
                # Acronym match in snippet or title, e.g. (RAG) or RAG in all-caps
                if len(w) <= 5 and (re.search(r"\b" + re.escape(w.upper()) + r"\b", snippet) or
                                   re.search(r"\b" + re.escape(w.upper()) + r"\b", title)):
                    score += 15.0
                elif re.search(r"\b" + re.escape(w) + r"\b", snippet.lower()):
                    score += 2.0

            wc = hit.get("wordcount", 0)
            score += min(wc / 1000.0, 3.0)
            return score

        return sorted(hits, key=score_hit, reverse=True)

    def search(self, query: str, limit: int) -> List[Dict[str, Any]]:
        cache_key = f"wiki:search_v2:{self.language}:{limit}:{query}"
        if self.cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

        search_limit = max(limit, 5)
        payload = self._request({
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": search_limit,
            "srnamespace": 0,          # articles only, no Talk/Help pages
            "srprop": "snippet|wordcount",
        })
        results = payload.get("query", {}).get("search", [])

        if len(results) > limit:
            results = self._rank_search_hits(query, results)[:limit]

        if self.cache:
            self.cache.set(cache_key, results)
        return results

    def extracts(self, page_ids: List[int]) -> Dict[int, Dict[str, Any]]:
        """Fetch plain-text extracts for the requested page IDs.

        Note: The MediaWiki TextExtracts extension ('prop=extracts' with 'explaintext=1')
        has a hard upstream limitation where it only populates extract text for the
        FIRST page when multiple page IDs are requested in a single batch, leaving
        subsequent pages with empty strings. We query page IDs individually (or check
        individual page caches) to guarantee full text for every article.
        """
        if not page_ids:
            return {}

        pages: Dict[int, Dict[str, Any]] = {}
        missing_ids: List[int] = []

        for pid in page_ids:
            page_cache_key = f"wiki:extract_v2:{self.language}:{pid}"
            if self.cache:
                cached = self.cache.get(page_cache_key)
                if cached is not None and cached.get("extract"):
                    pages[int(pid)] = cached
                    continue
            missing_ids.append(pid)

        for pid in missing_ids:
            payload = self._request({
                "action": "query",
                "pageids": str(pid),
                "prop": "extracts|info",
                "explaintext": 1,          # plain text, not HTML
                "exsectionformat": "wiki", # '== Heading ==' markers, stripped during cleaning
                "inprop": "url",
            })
            for p in payload.get("query", {}).get("pages", []):
                if "pageid" in p:
                    page_id_val = int(p["pageid"])
                    pages[page_id_val] = p
                    if self.cache and p.get("extract"):
                        self.cache.set(f"wiki:extract_v2:{self.language}:{page_id_val}", p)

        return pages

    # ------------------------------------------------------------------ #
    def fetch(self, query: str, limit: int) -> List[RetrievedDocument]:
        if not self.is_enabled():
            raise SourceUnavailable("disabled", "Wikipedia source is disabled in configuration")

        hits = self.search(query, limit)
        if not hits:
            return []  # honest empty result, not an error

        page_ids = [h["pageid"] for h in hits if "pageid" in h]
        pages = self.extracts(page_ids)

        documents: List[RetrievedDocument] = []
        for rank, hit in enumerate(hits):
            page = pages.get(hit.get("pageid"))
            if not page:
                continue
            text = clean_text(page.get("extract", ""))
            if not looks_like_content(text, self.min_chars):
                continue  # stub article: skip rather than pad it
            url = page.get("fullurl") or (
                f"https://{self.language}.wikipedia.org/?curid={hit['pageid']}")
            title = page.get("title", hit.get("title", "Untitled"))
            documents.append(RetrievedDocument(
                doc_id=stable_hash(self.source_type, self.language, str(hit["pageid"])),
                text=text,
                metadata=SourceMetadata(
                    title=title,
                    url=url,
                    source_type=self.source_type,
                    source_name=self.name,
                    language=self.language,
                    extra={
                        "page_id": hit["pageid"],
                        "search_rank": rank,          # MediaWiki relevance order, kept for analysis
                        "api_wordcount": hit.get("wordcount"),
                    },
                ),
            ))
        return documents
