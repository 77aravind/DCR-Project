"""Retrieval Gateway - the single entry point for external knowledge acquisition.

Responsibilities (Section 8): accept a query, attempt each configured source,
normalise and deduplicate the results, attach provenance, measure per-source latency,
and record failures explicitly.

What it deliberately does NOT do:
  - claim coverage of all world knowledge; it reports exactly which sources answered
  - substitute generated text when retrieval fails; an empty result stays empty
  - chunk or embed; that is Stage 3 and Stage 4

Run it standalone:
    python -m retrieval_gateway.gateway "Explain how TCP congestion control works"
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List, Optional

from config.settings import Settings, get_settings
from utils.helpers import measure

from .base import KnowledgeSource
from .cache import GatewayCache
from .models import GatewayResult, RetrievedDocument, SourceError, SourceUnavailable
from .web_api import WebAPISource
from .wikipedia import WikipediaSource


class RetrievalGateway:
    def __init__(self, settings: Optional[Settings] = None,
                 sources: Optional[List[KnowledgeSource]] = None) -> None:
        self.settings = settings or get_settings()
        gateway_cfg = self.settings.gateway
        self.cache = GatewayCache(
            directory=self.settings.paths.cache_dir / "gateway",
            ttl_hours=gateway_cfg.cache_ttl_hours,
            enabled=gateway_cfg.cache_enabled,
        )
        self.sources: List[KnowledgeSource] = sources if sources is not None else self._build_sources()

    def _build_sources(self) -> List[KnowledgeSource]:
        cfg = self.settings.gateway
        return [
            WikipediaSource(
                language=cfg.wikipedia_language,
                enabled=cfg.wikipedia_enabled,
                timeout_s=cfg.request_timeout_s,
                user_agent=cfg.user_agent,
                min_chars=cfg.min_document_chars,
                cache=self.cache,
            ),
            WebAPISource(
                enabled=cfg.web_enabled,
                provider=cfg.web_provider,
                api_key=cfg.web_api_key,
                fixed_urls=cfg.web_urls,
                timeout_s=cfg.request_timeout_s,
                user_agent=cfg.user_agent,
                min_chars=cfg.min_document_chars,
                cache=self.cache,
            ),
        ]

    # ------------------------------------------------------------------ #
    def _disambiguate_query(self, query: str) -> str:
        """Resolve nicknames, acronyms, and colloquial entities to their canonical names.

        Uses the DuckDuckGo Instant Answer API (zero-key) to check if DDG resolves the
        query to a known named entity (e.g. 'cr7' → 'Cristiano Ronaldo', 'who is messi'
        → 'Lionel Messi'). If a canonical entity heading is found, it is appended to the
        original query so that Wikipedia search finds the right article.

        The original query is preserved alongside the resolved entity so that both
        lexical and semantic intent are covered.
        """
        try:
            resp = self.sources[0].session.get(  # reuse the Wikipedia source's session
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"},
                timeout=5.0,
            )
            if resp.status_code != 200:
                return query
            data = resp.json()
            heading = (data.get("Heading") or "").strip()
            abstract_url = data.get("AbstractURL") or ""
            # Only trust the heading if DDG links to a real article (not empty/disambiguation)
            if heading and heading.lower() not in query.lower() and (
                data.get("AbstractText") or "wikipedia.org" in abstract_url
            ):
                return f"{query} {heading}"
        except Exception:
            pass
        return query

    def retrieve(self, query: str, per_source_limit: Optional[int] = None) -> GatewayResult:
        query = (query or "").strip()
        result = GatewayResult(query=query)
        if not query:
            result.errors.append(SourceError("gateway", "empty", "Query is empty"))
            return result

        # Try to resolve nicknames / abbreviated names (e.g. 'cr7' → 'Cristiano Ronaldo')
        # using the DuckDuckGo Instant Answer API before passing to Wikipedia search.
        if any(s for s in self.sources if hasattr(s, "session")):
            enriched_query = self._disambiguate_query(query)
        else:
            enriched_query = query

        seen_hashes: Dict[str, str] = {}
        timings: Dict[str, Optional[float]] = {}

        for source in self.sources:
            label = source.name
            result.sources_attempted.append(label)

            if not source.is_enabled():
                result.errors.append(SourceError(label, "disabled", f"{label} is disabled in configuration"))
                continue

            limit = per_source_limit or self._limit_for(source)
            # Wikipedia benefits from entity-enriched query; web/DDG uses original to avoid drift
            fetch_query = enriched_query if source.source_type == "wikipedia" else query
            try:
                with measure(timings, label):
                    documents = source.fetch(fetch_query, limit)
            except SourceUnavailable as exc:
                result.errors.append(SourceError(label, exc.kind, exc.message))
                continue
            except Exception as exc:  # adapter bug must not kill the run
                result.errors.append(SourceError(label, "unexpected", f"{type(exc).__name__}: {exc}"))
                continue

            if not documents:
                result.errors.append(SourceError(label, "empty", f"{label} returned no usable documents"))
                continue

            kept = self._deduplicate(documents, seen_hashes, result)
            if kept:
                result.documents.extend(kept)
                result.sources_succeeded.append(label)

        result.latency_ms = {k: v for k, v in timings.items() if v is not None}
        if result.is_empty and not result.errors:
            result.errors.append(SourceError("gateway", "empty", "No source returned content for this query"))
        return result

    # ------------------------------------------------------------------ #
    def _limit_for(self, source: KnowledgeSource) -> int:
        cfg = self.settings.gateway
        if source.source_type == "wikipedia":
            return cfg.wikipedia_max_pages
        return cfg.web_max_results

    @staticmethod
    def _deduplicate(documents: List[RetrievedDocument], seen: Dict[str, str],
                     result: GatewayResult) -> List[RetrievedDocument]:
        """Drop documents whose exact text was already retrieved (e.g. a mirror of a
        Wikipedia article found by web search). Duplicates would otherwise inflate the
        context and distort token measurements."""
        kept: List[RetrievedDocument] = []
        for doc in documents:
            if doc.content_hash in seen:
                result.duplicates_dropped += 1
                continue
            seen[doc.content_hash] = doc.doc_id
            kept.append(doc)
        return kept


# ---------------------------------------------------------------------- #
# Standalone CLI so Stage 2 can be tested before the dashboard exists
# ---------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the DCR Retrieval Gateway on one query.")
    parser.add_argument("query", nargs="+", help="the research query")
    parser.add_argument("--limit", type=int, default=None, help="documents per source")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument("--no-cache", action="store_true", help="bypass the on-disk cache")
    args = parser.parse_args(argv)

    gateway = RetrievalGateway()
    if args.no_cache:
        gateway.cache.enabled = False

    result = gateway.retrieve(" ".join(args.query), per_source_limit=args.limit)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return 0 if not result.is_empty else 1

    print(f"\nQuery: {result.query}")
    print(f"Sources attempted : {', '.join(result.sources_attempted) or 'none'}")
    print(f"Sources succeeded : {', '.join(result.sources_succeeded) or 'none'}")
    print(f"Documents         : {len(result.documents)}")
    print(f"Total characters  : {result.total_chars}")
    print(f"Duplicates dropped: {result.duplicates_dropped}")
    for label, ms in result.latency_ms.items():
        print(f"Latency [{label}] : {ms:.1f} ms  (measured)")

    for i, doc in enumerate(result.documents, start=1):
        meta = doc.metadata
        print(f"\n--- [{i}] {meta.title}")
        print(f"    url        : {meta.url}")
        print(f"    source     : {meta.source_name} ({meta.source_type})")
        print(f"    retrieved  : {meta.retrieved_at}")
        print(f"    doc_id     : {doc.doc_id}")
        print(f"    chars/words: {doc.char_count} / {doc.word_count}")
        print(f"    preview    : {doc.preview(200)!r}")

    if result.errors:
        print("\nErrors / degraded sources:")
        for err in result.errors:
            print(f"  [{err.kind}] {err.source}: {err.message}")

    if result.is_empty:
        print("\nNo content retrieved. Nothing is fabricated to fill the gap.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
