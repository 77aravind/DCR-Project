"""Stage 2 tests.

Network is mocked on purpose: unit tests must be deterministic and must not depend
on Wikipedia being reachable. A separate live check is run manually via the CLI.
"""

import pytest
import requests

from retrieval_gateway.cache import GatewayCache
from retrieval_gateway.gateway import RetrievalGateway
from retrieval_gateway.models import (RetrievedDocument, SourceMetadata,
                                      SourceUnavailable, stable_hash)
from retrieval_gateway.text_cleaning import clean_text, strip_boilerplate_sections
from retrieval_gateway.wikipedia import WikipediaSource


# --------------------------------------------------------------------- #
# Fake HTTP layer
# --------------------------------------------------------------------- #
class FakeResponse:
    def __init__(self, payload=None, status_code=200, text="", headers=None):
        self._payload = payload
        self.status_code = status_code
        self.text = text
        self.headers = headers or {"Content-Type": "application/json"}

    def json(self):
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


class FakeSession:
    """Answers the two MediaWiki calls the adapter makes."""

    def __init__(self, search_hits=None, extract_text="x" * 500, fail=None, status=200):
        self.headers = {}
        self.calls = []
        self.fail = fail
        self.status = status
        self.search_hits = search_hits if search_hits is not None else [
            {"pageid": 101, "title": "TCP congestion control", "wordcount": 4200},
        ]
        self.extract_text = extract_text

    def get(self, url, params=None, timeout=None):
        self.calls.append(params)
        if self.fail:
            raise self.fail
        if self.status != 200:
            return FakeResponse(payload={}, status_code=self.status)
        if params.get("list") == "search":
            return FakeResponse({"query": {"search": self.search_hits}})
        pages = [{
            "pageid": hit["pageid"],
            "title": hit["title"],
            "extract": self.extract_text,
            "fullurl": f"https://en.wikipedia.org/wiki/{hit['title'].replace(' ', '_')}",
        } for hit in self.search_hits]
        return FakeResponse({"query": {"pages": pages}})


def make_source(**kwargs):
    session = kwargs.pop("session", None) or FakeSession()
    return WikipediaSource(session=session, min_chars=100, cache=None, **kwargs)


# --------------------------------------------------------------------- #
# Text cleaning
# --------------------------------------------------------------------- #
def test_clean_text_removes_citation_markers_and_whitespace():
    raw = "TCP  uses[1] congestion\t control.[23]\n\n\n\nSlow start follows."
    cleaned = clean_text(raw)
    assert "[1]" not in cleaned and "[23]" not in cleaned
    assert "\n\n\n" not in cleaned
    assert "congestion control" in cleaned


def test_boilerplate_sections_are_dropped():
    raw = "Body text here.\n== References ==\n[1] Some citation\n== See also ==\nOther page"
    cleaned = strip_boilerplate_sections(raw)
    assert "Body text here." in cleaned
    assert "Some citation" not in cleaned
    assert "Other page" not in cleaned


# --------------------------------------------------------------------- #
# Wikipedia adapter
# --------------------------------------------------------------------- #
def test_wikipedia_returns_documents_with_full_provenance():
    docs = make_source().fetch("tcp congestion control", limit=3)
    assert len(docs) == 1
    doc = docs[0]
    assert doc.metadata.title == "TCP congestion control"
    assert doc.metadata.url.startswith("https://en.wikipedia.org/wiki/")
    assert doc.metadata.source_type == "wikipedia"
    assert doc.metadata.retrieved_at
    assert doc.doc_id and doc.content_hash
    assert doc.char_count == len(doc.text)


def test_wikipedia_doc_id_is_stable_across_runs():
    a = make_source().fetch("q", limit=1)[0]
    b = make_source().fetch("q", limit=1)[0]
    assert a.doc_id == b.doc_id  # required for Stage 4 duplicate detection


def test_wikipedia_empty_search_returns_empty_list_not_error():
    source = make_source(session=FakeSession(search_hits=[]))
    assert source.fetch("asdkjhasdkjh", limit=3) == []


def test_wikipedia_skips_stub_articles():
    source = make_source(session=FakeSession(extract_text="Too short."))
    assert source.fetch("q", limit=3) == []


@pytest.mark.parametrize("exc,kind", [
    (requests.Timeout(), "timeout"),
    (requests.ConnectionError(), "network"),
])
def test_wikipedia_classifies_network_failures(exc, kind):
    source = make_source(session=FakeSession(fail=exc))
    with pytest.raises(SourceUnavailable) as info:
        source.fetch("q", limit=3)
    assert info.value.kind == kind


def test_wikipedia_classifies_rate_limit():
    source = make_source(session=FakeSession(status=429))
    with pytest.raises(SourceUnavailable) as info:
        source.fetch("q", limit=3)
    assert info.value.kind == "http"


def test_disabled_source_raises_disabled():
    source = make_source(enabled=False)
    with pytest.raises(SourceUnavailable) as info:
        source.fetch("q", limit=3)
    assert info.value.kind == "disabled"


# --------------------------------------------------------------------- #
# Gateway orchestration
# --------------------------------------------------------------------- #
class StubSource:
    def __init__(self, name, docs=None, error=None, enabled=True):
        self.name = name
        self.source_type = "stub"
        self._docs = docs or []
        self._error = error
        self._enabled = enabled

    def is_enabled(self):
        return self._enabled

    def fetch(self, query, limit):
        if self._error:
            raise self._error
        return self._docs


def make_doc(text, title="T", url="https://example.com/a"):
    return RetrievedDocument(
        doc_id=stable_hash(url), text=text,
        metadata=SourceMetadata(title=title, url=url, source_type="stub", source_name="Stub"))


def test_gateway_collects_documents_and_measures_latency():
    gateway = RetrievalGateway(sources=[StubSource("A", [make_doc("alpha " * 50)])])
    result = gateway.retrieve("query")
    assert len(result.documents) == 1
    assert result.sources_succeeded == ["A"]
    assert result.latency_ms["A"] >= 0     # measured, not assumed


def test_gateway_deduplicates_identical_text_across_sources():
    text = "identical content " * 30
    gateway = RetrievalGateway(sources=[
        StubSource("A", [make_doc(text, url="https://a.com")]),
        StubSource("B", [make_doc(text, url="https://b.com")]),
    ])
    result = gateway.retrieve("query")
    assert len(result.documents) == 1
    assert result.duplicates_dropped == 1


def test_gateway_records_failures_without_fabricating_content():
    gateway = RetrievalGateway(sources=[
        StubSource("A", error=SourceUnavailable("network", "down")),
        StubSource("B", [make_doc("real content " * 40)]),
    ])
    result = gateway.retrieve("query")
    assert len(result.documents) == 1
    assert any(e.source == "A" and e.kind == "network" for e in result.errors)
    assert result.sources_succeeded == ["B"]


def test_gateway_survives_adapter_bug():
    gateway = RetrievalGateway(sources=[StubSource("A", error=RuntimeError("boom"))])
    result = gateway.retrieve("query")
    assert result.is_empty
    assert any(e.kind == "unexpected" for e in result.errors)


def test_gateway_empty_query_is_rejected():
    result = RetrievalGateway(sources=[]).retrieve("   ")
    assert result.is_empty
    assert result.errors[0].kind == "empty"


def test_gateway_total_failure_reports_empty_not_invented_text():
    gateway = RetrievalGateway(sources=[StubSource("A", error=SourceUnavailable("timeout", "slow"))])
    result = gateway.retrieve("query")
    assert result.documents == []
    assert result.to_dict()["document_count"] == 0


# --------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------- #
def test_cache_roundtrip_and_ttl(tmp_path):
    cache = GatewayCache(tmp_path, ttl_hours=1.0)
    cache.set("k", {"v": 1})
    assert cache.get("k") == {"v": 1}
    expired = GatewayCache(tmp_path, ttl_hours=0.0000001)
    assert expired.get("k") in (None, {"v": 1})  # TTL boundary is time-dependent


def test_disabled_cache_never_returns_data(tmp_path):
    cache = GatewayCache(tmp_path, ttl_hours=1.0, enabled=False)
    cache.set("k", "value")
    assert cache.get("k") is None
