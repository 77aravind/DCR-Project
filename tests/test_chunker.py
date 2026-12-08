"""Stage 3 tests."""

import pytest

from ingestion.chunker import Chunk, TokenAwareChunker, split_sentences
from ingestion.tokenizer_utils import count_tokens, decode, encode
from retrieval_gateway.models import RetrievedDocument, SourceMetadata


def make_doc(text: str, doc_id: str = "doc1") -> RetrievedDocument:
    return RetrievedDocument(
        doc_id=doc_id, text=text,
        metadata=SourceMetadata(title="T", url="https://example.com", source_type="wikipedia",
                                source_name="Wikipedia (en)"))


def make_chunker(size=40, overlap=8, min_chars=10):
    return TokenAwareChunker(chunk_size_tokens=size, overlap_tokens=overlap,
                              min_chunk_chars=min_chars, encoding_name="cl100k_base")


# --------------------------------------------------------------------- #
def test_tokenizer_roundtrip_or_fallback():
    # In environments where the real tokenizer file can't be downloaded (e.g. a
    # locked-down network), this must degrade to the approximate counter rather
    # than raise. Either way the token count must be positive and consistent.
    ids = encode("hello world", "cl100k_base")
    count = count_tokens("hello world", "cl100k_base")
    assert count == len(ids)
    assert count > 0


def test_tokenizer_unknown_encoding_does_not_raise():
    assert count_tokens("hello", "not-a-real-encoding") > 0


def test_split_sentences_basic():
    sentences = split_sentences("TCP uses slow start. It then enters congestion avoidance.")
    assert len(sentences) == 2
    assert sentences[0].endswith("slow start.")


def test_split_sentences_does_not_split_on_abbreviation():
    sentences = split_sentences("Dr. Smith wrote the RFC. It defines TCP behavior.")
    assert len(sentences) == 2
    assert sentences[0].startswith("Dr. Smith")


# --------------------------------------------------------------------- #
def test_chunker_rejects_bad_overlap():
    with pytest.raises(ValueError):
        TokenAwareChunker(chunk_size_tokens=10, overlap_tokens=10, min_chunk_chars=5,
                          encoding_name="cl100k_base")


def test_chunk_respects_token_budget():
    text = " ".join([f"Sentence number {i} about congestion control mechanisms." for i in range(40)])
    chunker = make_chunker(size=50, overlap=10)
    chunks = chunker.chunk_document(make_doc(text))
    assert len(chunks) > 1
    for c in chunks:
        # a single oversized sentence could exceed the budget; none of ours do here
        assert c.token_count <= 50 + 5


def test_chunk_overlap_shares_content_between_consecutive_chunks():
    text = " ".join([f"Sentence {i} talks about TCP." for i in range(30)])
    chunker = make_chunker(size=30, overlap=10)
    chunks = chunker.chunk_document(make_doc(text))
    assert len(chunks) >= 2
    # last sentence(s) of chunk N should reappear at the start of chunk N+1
    tail_of_first = chunks[0].text.split(".")[-2].strip()
    assert tail_of_first[:15] in chunks[1].text


def test_chunk_ids_are_deterministic():
    text = "Alpha sentence one. Beta sentence two. Gamma sentence three."
    chunker = make_chunker(size=20, overlap=5)
    a = chunker.chunk_document(make_doc(text))
    b = chunker.chunk_document(make_doc(text))
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]


def test_chunk_ids_differ_for_different_documents():
    text = "Alpha sentence one. Beta sentence two."
    chunker = make_chunker(size=20, overlap=5)
    a = chunker.chunk_document(make_doc(text, doc_id="doc1"))
    b = chunker.chunk_document(make_doc(text, doc_id="doc2"))
    assert a[0].chunk_id != b[0].chunk_id


def test_chunk_metadata_is_inherited_from_document():
    doc = make_doc("Some reasonably long sentence about TCP congestion. Another one follows.")
    chunk = make_chunker(size=50, overlap=5).chunk_document(doc)[0]
    assert chunk.source_title == "T"
    assert chunk.source_url == "https://example.com"
    assert chunk.source_type == "wikipedia"
    assert chunk.doc_id == "doc1"


def test_chunk_metadata_is_flat_for_chroma():
    doc = make_doc("Some reasonably long sentence about TCP congestion. Another one follows.")
    chunk = make_chunker(size=50, overlap=5).chunk_document(doc)[0]
    meta = chunk.to_chroma_metadata()
    assert all(isinstance(v, (str, int, float, bool)) for v in meta.values())


def test_empty_document_produces_no_chunks():
    assert make_chunker().chunk_document(make_doc("")) == []


def test_oversized_single_sentence_becomes_its_own_chunk_not_truncated():
    long_sentence = "Word " * 200 + "."
    chunker = make_chunker(size=20, overlap=5, min_chars=5)
    chunks = chunker.chunk_document(make_doc(long_sentence))
    assert len(chunks) == 1
    assert chunks[0].text.strip().endswith(".")  # not cut mid-word


def test_trailing_scrap_is_dropped_not_padded():
    text = "First proper sentence about TCP congestion handling in networks. Hi."
    chunker = make_chunker(size=15, overlap=3, min_chars=20)
    chunks = chunker.chunk_document(make_doc(text))
    assert all(len(c.text) >= 20 for c in chunks)


def test_chunk_documents_handles_multiple_docs():
    docs = [make_doc("First document sentence about TCP.", doc_id="d1"),
            make_doc("Second document sentence about UDP.", doc_id="d2")]
    chunks = make_chunker(size=50, overlap=5).chunk_documents(docs)
    doc_ids = {c.doc_id for c in chunks}
    assert doc_ids == {"d1", "d2"}
