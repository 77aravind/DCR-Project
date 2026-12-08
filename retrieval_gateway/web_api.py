"""Configurable Web/API source adapter.

Design note: there is no free, reliable, terms-of-service-clean web search endpoint
that works without a key, so this adapter is DISABLED by default and supports two
key-based providers plus a fixed-URL mode:

    GATEWAY_WEB_PROVIDER=tavily   -> Tavily search API (returns page text directly)
    GATEWAY_WEB_PROVIDER=serper   -> Serper.dev Google results (page text is fetched)
    GATEWAY_WEB_PROVIDER=urls     -> no search; fetch a fixed list of URLs from
                                     GATEWAY_WEB_URLS (useful for a controlled,
                                     reproducible corpus in experiments)

Scraping search engines directly is deliberately not implemented: it is unreliable,
usually against terms of service, and would make experimental results irreproducible.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import requests

from .base import KnowledgeSource
from .cache import GatewayCache
from .models import RetrievedDocument, SourceMetadata, SourceUnavailable, stable_hash
from .text_cleaning import clean_text, html_to_text, looks_like_content


class WebAPISource(KnowledgeSource):
    source_type = "web"
    name = "Web/API"

    def __init__(
        self,
        enabled: bool = False,
        provider: str = "none",
        api_key: Optional[str] = None,
        fixed_urls: Optional[List[str]] = None,
        timeout_s: float = 15.0,
        user_agent: str = "DCR-Research-Prototype/0.1",
        min_chars: int = 200,
        cache: Optional[GatewayCache] = None,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.enabled = enabled
        self.provider = (provider or "none").lower()
        self.api_key = api_key
        self.fixed_urls = fixed_urls or []
        self.timeout_s = timeout_s
        self.min_chars = min_chars
        self.cache = cache
        self.name = f"Web/API ({self.provider})"
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": user_agent})

    # ------------------------------------------------------------------ #
    def is_enabled(self) -> bool:
        return self.enabled and self.provider != "none"

    def _check_ready(self) -> None:
        if not self.enabled:
            raise SourceUnavailable("disabled", "Web source is disabled (GATEWAY_WEB_ENABLED=false)")
        if self.provider == "none":
            raise SourceUnavailable("disabled", "No web provider configured (GATEWAY_WEB_PROVIDER)")
        if self.provider in {"tavily", "serper"} and not self.api_key:
            raise SourceUnavailable("auth", f"WEB_SEARCH_API_KEY is required for provider '{self.provider}'")
        if self.provider == "urls" and not self.fixed_urls:
            raise SourceUnavailable("disabled", "GATEWAY_WEB_URLS is empty for provider 'urls'")
        # duckduckgo: public Instant-Answer API, no key required – always ready if enabled

    # ------------------------------------------------------------------ #
    def _post_json(self, url: str, payload: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
        try:
            response = self.session.post(url, json=payload, headers=headers, timeout=self.timeout_s)
        except requests.Timeout as exc:
            raise SourceUnavailable("timeout", f"Web search timed out after {self.timeout_s}s") from exc
        except requests.ConnectionError as exc:
            raise SourceUnavailable("network", "No connection to the web search provider") from exc
        except requests.RequestException as exc:
            raise SourceUnavailable("unexpected", f"Web search failed: {exc}") from exc

        if response.status_code in (401, 403):
            raise SourceUnavailable("auth", "Web search provider rejected the API key")
        if response.status_code == 429:
            raise SourceUnavailable("http", "Web search provider rate limit reached (HTTP 429)")
        if response.status_code >= 400:
            raise SourceUnavailable("http", f"Web search returned HTTP {response.status_code}")
        try:
            return response.json()
        except ValueError as exc:
            raise SourceUnavailable("parse", "Web search returned a non-JSON response") from exc

    def fetch_page_text(self, url: str) -> str:
        """Download one page and extract readable text. Returns '' on failure."""
        cache_key = f"web:page:{url}"
        if self.cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached
        try:
            response = self.session.get(url, timeout=self.timeout_s)
            if response.status_code >= 400:
                return ""
            content_type = response.headers.get("Content-Type", "")
            if "html" not in content_type and "text" not in content_type:
                return ""  # PDFs and binaries are Phase 2 scope
            text = html_to_text(response.text)
        except requests.RequestException:
            return ""  # one bad page must not fail the whole query
        if self.cache:
            self.cache.set(cache_key, text)
        return text

    # ------------------------------------------------------------------ #
    def _search_tavily(self, query: str, limit: int) -> List[Dict[str, Any]]:
        data = self._post_json(
            "https://api.tavily.com/search",
            {"api_key": self.api_key, "query": query, "max_results": limit,
             "include_raw_content": True, "search_depth": "basic"},
            {"Content-Type": "application/json"},
        )
        return [
            {"title": r.get("title", "Untitled"),
             "url": r.get("url", ""),
             "text": r.get("raw_content") or r.get("content") or ""}
            for r in data.get("results", [])
        ]

    def _search_serper(self, query: str, limit: int) -> List[Dict[str, Any]]:
        data = self._post_json(
            "https://google.serper.dev/search",
            {"q": query, "num": limit},
            {"X-API-KEY": self.api_key or "", "Content-Type": "application/json"},
        )
        return [
            {"title": r.get("title", "Untitled"), "url": r.get("link", ""), "text": ""}
            for r in data.get("organic", [])[:limit]
        ]

    def _search_fixed_urls(self, limit: int) -> List[Dict[str, Any]]:
        return [{"title": url, "url": url, "text": ""} for url in self.fixed_urls[:limit]]

    def _search_duckduckgo(self, query: str, limit: int) -> List[Dict[str, Any]]:
        """Query DuckDuckGo Instant Answer API (public, zero-key, terms-of-service compliant).

        When DuckDuckGo's AbstractURL points at a Wikipedia article we fetch the full
        plain-text extract directly from the MediaWiki API, because the Instant Answer
        abstract is only 1-2 sentences — not enough for a RAG answer.  This gives us
        rich article text that is then chunked and cached in ChromaDB exactly like any
        other Wikipedia document.
        """
        cache_key = f"web:duckduckgo_v2:{query}"
        if self.cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached[:limit]

        try:
            resp = self.session.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": "1", "skip_disambig": "0"},
                timeout=self.timeout_s,
            )
            if resp.status_code not in (200, 202):
                return []
            data = resp.json()
        except Exception:
            return []

        results: List[Dict[str, Any]] = []
        abstract = data.get("AbstractText") or data.get("Abstract") or ""
        heading = data.get("Heading") or query
        ddg_url = data.get("AbstractURL") or ""

        # If DuckDuckGo points to a Wikipedia article, fetch the full article text.
        if "wikipedia.org/wiki/" in ddg_url:
            wiki_title = ddg_url.split("/wiki/")[-1]
            try:
                wiki_resp = self.session.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "titles": wiki_title,
                        "prop": "extracts|info",
                        "explaintext": 1,
                        "exsectionformat": "wiki",
                        "inprop": "url",
                        "format": "json",
                        "formatversion": 2,
                    },
                    timeout=self.timeout_s,
                )
                pages = wiki_resp.json().get("query", {}).get("pages", [])
                if pages and pages[0].get("extract"):
                    full_text = pages[0]["extract"]
                    results.append({"title": heading, "url": ddg_url, "text": full_text})
            except Exception:
                pass  # fall back to abstract below

        # Use the short abstract as a supplementary result (or as the only result if wiki fetch failed)
        if abstract and len(results) == 0:
            results.append({"title": heading, "url": ddg_url or f"https://duckduckgo.com/?q={query}", "text": abstract})

        # Add related topics
        for topic in data.get("RelatedTopics", []):
            if len(results) >= limit:
                break
            if isinstance(topic, dict) and topic.get("Text"):
                topic_url = topic.get("FirstURL") or ddg_url
                results.append({"title": heading, "url": topic_url, "text": topic["Text"]})

        if self.cache:
            self.cache.set(cache_key, results)
        return results[:limit]

    # ------------------------------------------------------------------ #
    def fetch(self, query: str, limit: int) -> List[RetrievedDocument]:
        self._check_ready()

        cache_key = f"web:search:{self.provider}:{limit}:{query}"
        results: Optional[List[Dict[str, Any]]] = self.cache.get(cache_key) if self.cache else None
        if results is None:
            if self.provider == "tavily":
                results = self._search_tavily(query, limit)
            elif self.provider == "serper":
                results = self._search_serper(query, limit)
            elif self.provider == "duckduckgo":
                results = self._search_duckduckgo(query, limit)
            elif self.provider == "urls":
                results = self._search_fixed_urls(limit)
            else:
                raise SourceUnavailable("disabled", f"Unknown web provider '{self.provider}'")
            if self.cache:
                self.cache.set(cache_key, results)

        documents: List[RetrievedDocument] = []
        for rank, result in enumerate(results):
            url = result.get("url", "")
            if not url:
                continue
            text = clean_text(result.get("text", "")) or self.fetch_page_text(url)
            if not looks_like_content(text, self.min_chars):
                continue
            documents.append(RetrievedDocument(
                doc_id=stable_hash(self.source_type, url),
                text=text,
                metadata=SourceMetadata(
                    title=result.get("title") or url,
                    url=url,
                    source_type=self.source_type,
                    source_name=self.name,
                    extra={"provider": self.provider, "search_rank": rank},
                ),
            ))
        return documents
