"""DCR dashboard entry point.

Stage 1 scope: prove the environment is correctly installed and show the active
configuration. NO retrieval, NO LLM calls, NO metrics are produced here yet -
displaying placeholder numbers would violate the project's no-fabrication rule.

app.py stays thin by design: it wires together modules, it does not implement them.
"""

from __future__ import annotations

import importlib.util
import platform
import sys
from typing import List, Tuple

import numpy as _np  # noqa: F401 - eager load to prevent dspy lazy_import proxy conflict in numpy 2.x
import chromadb as _chromadb  # noqa: F401
import streamlit as st

from config.settings import get_settings
from utils.helpers import mask_secret

STAGES: List[Tuple[int, str, str]] = [
    (1, "Environment and project structure", "done"),
    (2, "Retrieval Gateway (Wikimedia / Web API)", "done"),
    (3, "Content processing, chunking, metadata", "done"),
    (4, "ChromaDB knowledge cache", "done"),
    (5, "BM25 lexical retrieval", "done"),
    (6, "Dense retrieval (Sentence Transformers)", "done"),
    (7, "Hybrid retrieval", "done"),
    (8, "Cross-Encoder re-ranking (ColBERT substitute)", "done"),
    (9, "DSPy context optimisation", "done"),
    (10, "Dynamic query-aware compression", "done"),
    (11, "Token measurement", "done"),
    (12, "LLM client", "done"),
    (13, "Naive RAG baseline pipeline", "done"),
    (14, "Optimized DCR pipeline", "done"),
    (15, "Comparison engine", "done"),
    (16, "RAGAS evaluation metrics", "done"),
    (17, "Experiment storage (SQLite)", "done"),
    (18, "Streamlit comparison dashboard", "done"),
    (19, "Scientific comparison dashboard", "done"),
    (20, "Testing and robustness", "done"),
    (21, "Final experiment preparation & benchmarks", "done"),
    (22, "Documentation & paper fact sheet", "done"),
]

# (import name, human label, required from stage N)
CORE_PACKAGES = [
    ("streamlit", "Streamlit", 1),
    ("dotenv", "python-dotenv", 1),
    ("requests", "requests", 2),
    ("bs4", "beautifulsoup4", 2),
    ("chromadb", "ChromaDB", 4),
    ("rank_bm25", "rank-bm25", 5),
    ("sentence_transformers", "Sentence Transformers", 6),
    ("tiktoken", "tiktoken", 11),
    ("openai", "openai SDK", 12),
    ("pandas", "pandas", 18),
]

RESEARCH_PACKAGES = [
    # RAGatouille/ColBERT omitted: its `voyager` dependency ships no Windows wheel.
    # Cross-Encoder re-ranking (sentence-transformers, already in CORE_PACKAGES)
    # fills the identical architectural slot — see reranking/reranker.py.
    ("dspy", "DSPy", 9),
    ("ragas", "RAGAS", 16),
]


def probe(module_name: str) -> Tuple[bool, str]:
    """Check availability without importing heavy side effects where avoidable."""
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ValueError):
        return False, "not installed"
    if spec is None:
        return False, "not installed"
    version = ""
    try:
        from importlib.metadata import version as pkg_version, PackageNotFoundError
        try:
            version = pkg_version(module_name.replace("_", "-"))
        except PackageNotFoundError:
            version = ""
    except Exception:
        version = ""
    return True, version or "installed"


def render_sidebar(settings) -> None:
    st.sidebar.title("DCR")
    st.sidebar.caption(settings.version)
    st.sidebar.markdown("**Development stage**")
    for number, name, status in STAGES:
        icon = {"done": "[x]", "in progress": "[~]", "pending": "[ ]"}[status]
        st.sidebar.write(f"{icon} Stage {number}: {name}")


def render_overview(settings) -> None:
    from ingestion.pipeline import IngestionPipeline
    from llm.token_counter import TokenCounter

    st.subheader("Project status — Stages 1–11 active")
    st.write(
        "The retrieval, chunking, re-ranking, DSPy context optimisation, and dynamic "
        "query-aware compression components (Stages 1–11) are fully implemented. "
        "Live metrics below are read from the actual running system — no fabrication."
    )

    # bootstrap pipeline (no network calls)
    if "pipeline" not in st.session_state:
        with st.spinner("Initialising pipeline…"):
            st.session_state.pipeline = IngestionPipeline(settings)
            if st.session_state.pipeline.dense.index_size == 0 and st.session_state.pipeline.store.count() > 0:
                st.session_state.pipeline.refresh_dense()
    pipeline = st.session_state.pipeline

    chunk_count = pipeline.store.count()
    bm25_size   = pipeline.bm25.index_size
    dense_size  = pipeline.dense.index_size
    last_reduction = st.session_state.get("ov_last_reduction", None)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Chunks in ChromaDB cache", chunk_count if chunk_count else "0 (empty)")
    col2.metric("BM25 index size", bm25_size)
    col3.metric("Dense index size", dense_size)
    col4.metric(
        "Last token reduction",
        f"{last_reduction:.1f}%" if last_reduction is not None else "— run a query below",
    )

    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.info(f"🤖 **LLM:** {settings.llm.provider} / {settings.llm.model}")
    c2.info(f"🔀 **Fusion:** {settings.retrieval.fusion_method}  α={settings.retrieval.alpha_bm25}  β={settings.retrieval.beta_dense}")
    c3.info(f"⚙ **DSPy optimiser:** {'enabled' if settings.optimization.dspy_enabled else 'disabled'}")

    st.divider()
    st.subheader("Quick-query demo  (Stages 2 → 9)")
    st.caption(
        "Runs the full implemented pipeline: Gateway retrieval → chunking → ChromaDB → "
        "BM25 + Dense → Hybrid fusion → Cross-Encoder re-ranking → DSPy context optimisation."
    )

    col_q, col_sync = st.columns([3, 1])
    with col_q:
        query = st.text_input("Research query", key="ov_query",
                              placeholder="Explain how TCP congestion control works.")
    with col_sync:
        sync_ingest = st.checkbox("Fetch from gateway", value=True,
                                  key="ov_sync_ingest",
                                  help="Retrieve fresh documents for this query from Wikipedia/Web and cache in ChromaDB before running.")

    run_ov = st.button("▶  Run pipeline", type="primary", key="ov_run")

    if run_ov:
        if not query.strip():
            st.warning("Enter a query first.")
        else:
            try:
                if sync_ingest or pipeline.bm25.index_size == 0:
                    with st.spinner("Ingesting documents from gateway…"):
                        ingest_res = pipeline.ingest(query, sync_dense=True)
                    if ingest_res.is_empty:
                        st.error("Gateway returned no results. Try a different query.")
                        for err in ingest_res.gateway_result.errors:
                            st.warning(f"[{err.kind}] {err.source}: {err.message}")
                        return
                    else:
                        st.success(f"Ingested {ingest_res.chunks_produced} chunk(s). Running optimisation…")

                with st.spinner("Re-ranking and optimising context…"):
                    rerank_res = pipeline.reranked_search(query)
                    opt_res    = pipeline.dspy_optimize(query, rerank_result=rerank_res)

                if opt_res.token_reduction_ratio is not None:
                    st.session_state["ov_last_reduction"] = opt_res.token_reduction_ratio * 100
                _show_overview_result(opt_res)
            except Exception as exc:
                st.error(f"Pipeline execution error: {type(exc).__name__}: {exc}")


def _show_overview_result(result) -> None:
    """Render quick-query result cards in the Overview tab."""
    if result.is_empty:
        st.warning(
            "No context returned. Ensure the index has content for this query, "
            "or enable 'Fetch from gateway' to retrieve documents for it."
        )
        if result.degraded_reason:
            st.info(f"Reason: {result.degraded_reason}")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Input chunks",  result.input_chunks)
    m2.metric("Input tokens",  result.input_tokens)
    m3.metric("Output tokens", result.output_tokens)
    reduction_pct = (
        f"{result.token_reduction_ratio * 100:.1f}%"
        if result.token_reduction_ratio is not None else "N/A"
    )
    m4.metric("Token reduction", f"{result.token_reduction_tokens} tokens  ({reduction_pct})")

    if not result.optimization_applied:
        st.warning(
            f"DSPy optimisation degraded to passthrough — "
            f"{result.degraded_reason or 'unknown reason'}"
        )
    else:
        st.success("✅ DSPy context optimisation applied successfully.")

    ov_hash = abs(hash(result.raw_context[:50] + result.optimized_context[:50]))
    col_before, col_after = st.columns(2)
    with col_before:
        st.markdown(f"**Raw context — {result.input_tokens} tokens**")
        st.text_area("raw", value=result.raw_context, height=320,
                     key=f"ov_raw_{ov_hash}", disabled=True, label_visibility="collapsed")
    with col_after:
        st.markdown(f"**Optimised context — {result.output_tokens} tokens**")
        st.text_area("opt", value=result.optimized_context, height=320,
                     key=f"ov_opt_{ov_hash}", disabled=True, label_visibility="collapsed")

    with st.expander("Chunk provenance"):
        st.dataframe([h.as_dict() for h in result.hits], use_container_width=True)


def render_configuration(settings) -> None:
    st.subheader("Active configuration")
    st.caption("Loaded from environment variables and .env; edit .env to change these.")

    left, right = st.columns(2)
    with left:
        st.markdown("**LLM (shared by both pipelines)**")
        st.write({
            "provider": settings.llm.provider,
            "model": settings.llm.model,
            "base_url": settings.llm.base_url or "provider default",
            "temperature": settings.llm.temperature,
            "max_output_tokens": settings.llm.max_output_tokens,
            "tokenizer_encoding": settings.llm.tokenizer_encoding,
            "api_key": mask_secret(settings.llm.api_key),
        })
        st.markdown("**Retrieval (Stages 5-7)**")
        st.write({
            "embedding_model": settings.retrieval.embedding_model,
            "bm25_top_k": settings.retrieval.bm25_top_k,
            "dense_top_k": settings.retrieval.dense_top_k,
            "hybrid_top_k": settings.retrieval.hybrid_top_k,
            "alpha_bm25": settings.retrieval.alpha_bm25,
            "beta_dense": settings.retrieval.beta_dense,
            "fusion_method": settings.retrieval.fusion_method,
            "score_normalisation": settings.retrieval.score_normalisation,
            "naive_top_k": settings.retrieval.naive_top_k,
        })
    with right:
        st.markdown("**Optimization**")
        st.write({
            "dspy_enabled": settings.optimization.dspy_enabled,
            "compression_enabled": settings.optimization.compression_enabled,
            "compression_strategy": settings.optimization.compression_strategy,
            "compression_target_ratio": settings.optimization.compression_target_ratio,
            "context_token_budget": settings.optimization.context_token_budget,
        })
        st.markdown("**Pricing**")
        if settings.pricing.configured:
            st.write({
                "currency": settings.pricing.currency,
                "input_per_1M": settings.pricing.input_price_per_1m,
                "output_per_1M": settings.pricing.output_price_per_1m,
            })
            st.caption("Cost will be labelled: estimated cost based on configured pricing.")
        else:
            st.warning("Pricing not configured. Cost will be reported as N/A.")

    with st.expander("Full settings snapshot (secret-free, stored with each experiment)"):
        st.json(settings.snapshot())


def render_environment(settings) -> None:
    st.subheader("Environment check")
    st.write({
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.release()}",
        "project_root": str(settings.paths.root),
        "chroma_dir": str(settings.paths.chroma_dir),
    })
    if sys.version_info >= (3, 13) or sys.version_info < (3, 10):
        st.warning(
            "Python 3.11 is recommended. RAGatouille/ColBERT and DSPy have the fewest "
            "wheel problems on 3.10-3.11, especially on Windows."
        )

    st.markdown("**Core dependencies**")
    for module, label, stage in CORE_PACKAGES:
        ok, info = probe(module)
        line = f"{label} - {info} (needed from Stage {stage})"
        st.success(line) if ok else st.error(line)

    st.markdown("**Research dependencies** (installed later, see requirements-research.txt)")
    for module, label, stage in RESEARCH_PACKAGES:
        ok, info = probe(module)
        line = f"{label} - {info} (needed from Stage {stage})"
        st.success(line) if ok else st.info(line)

    issues = settings.validate()
    st.markdown("**Configuration warnings**")
    if issues:
        for issue in issues:
            st.warning(issue)
    else:
        st.success("No configuration warnings.")

    st.markdown("**Dense Embedding Model (Stage 6)**")
    st.caption("Sentence Transformers model for dense semantic retrieval.")
    emb_col1, emb_col2 = st.columns([2, 1])
    emb_col1.write({
        "model_name": settings.retrieval.embedding_model,
        "device": "CPU / auto",
        "cache_dir": str(settings.paths.cache_dir / "embeddings"),
    })
    if emb_col2.button("Preload / Warm Model"):
        with st.spinner(f"Loading {settings.retrieval.embedding_model}..."):
            from retrieval.dense import SentenceTransformerEncoder
            encoder = SentenceTransformerEncoder(settings.retrieval.embedding_model)
            encoder.load()
            st.success("Embedding model loaded and ready in memory!")


def render_gateway(settings) -> None:
    """Stage 2 panel: run the Retrieval Gateway live and inspect what came back.

    This is a raw-retrieval inspector, not a pipeline. Nothing here is chunked,
    embedded, re-ranked or sent to an LLM yet.
    """
    from retrieval_gateway import RetrievalGateway

    st.subheader("Retrieval Gateway (Stage 2)")
    st.caption(
        "Fetches from the configured external sources only. Coverage is limited to "
        "what these sources return for this query - this is not global knowledge."
    )

    active = []
    if settings.gateway.wikipedia_enabled:
        active.append(f"Wikipedia ({settings.gateway.wikipedia_language})")
    if settings.gateway.web_enabled and settings.gateway.web_provider != "none":
        active.append(f"Web/API ({settings.gateway.web_provider})")
    st.write("Enabled sources: " + (", ".join(active) if active else "none"))

    query = st.text_input("Query", value="", placeholder="Explain how TCP congestion control works.")
    col_a, col_b = st.columns([1, 3])
    run = col_a.button("Retrieve", type="primary", disabled=not active)
    use_cache = col_b.checkbox("Use on-disk cache", value=settings.gateway.cache_enabled)

    if not run:
        return
    if not query.strip():
        st.warning("Enter a query first.")
        return

    gateway = RetrievalGateway(settings)
    gateway.cache.enabled = use_cache
    with st.spinner("Retrieving..."):
        result = gateway.retrieve(query)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", len(result.documents))
    c2.metric("Total characters", f"{result.total_chars:,}")
    c3.metric("Duplicates dropped", result.duplicates_dropped)
    total_latency = sum(result.latency_ms.values()) if result.latency_ms else None
    c4.metric("Gateway latency", f"{total_latency:.0f} ms" if total_latency is not None else "N/A")
    st.caption("Latency is measured with a monotonic clock; cached responses are much faster.")

    if result.errors:
        st.markdown("**Degraded or failed sources**")
        for err in result.errors:
            st.warning(f"[{err.kind}] {err.source}: {err.message}")

    if result.is_empty:
        st.error("No content retrieved. Nothing is generated to fill the gap.")
        return

    st.markdown("**Retrieved documents (source traceability)**")
    for i, doc in enumerate(result.documents, start=1):
        meta = doc.metadata
        with st.expander(f"[{i}] {meta.title} - {doc.word_count:,} words"):
            st.write({
                "url": meta.url,
                "source_type": meta.source_type,
                "source_name": meta.source_name,
                "retrieved_at": meta.retrieved_at,
                "doc_id": doc.doc_id,
                "content_hash": doc.content_hash[:16] + "...",
                "chars": doc.char_count,
                **meta.extra,
            })
            st.text_area("Cleaned text", doc.text, height=260, key=f"doc_text_{i}")


def render_ingestion(settings) -> None:
    """Stages 3-7 panel: run gateway -> chunk -> ChromaDB -> BM25 -> Dense -> Hybrid
    on a live query and inspect every intermediate artefact.
    """
    from ingestion.pipeline import IngestionPipeline

    st.subheader("Ingestion & Retrieval Pipeline (Stages 3-7)")
    st.caption(
        "Gateway retrieval -> token-based chunking -> ChromaDB cache -> BM25 (lexical) + "
        "Dense (semantic) -> Hybrid fusion (weighted sum / RRF). "
        "Both component scores and provenance are strictly preserved."
    )

    if "pipeline" not in st.session_state:
        st.session_state.pipeline = IngestionPipeline(settings)
    pipeline = st.session_state.pipeline

    query = st.text_input("Query", key="ingest_query",
                          placeholder="Explain how TCP congestion control works.")
    run = st.button("Run ingestion & retrieval", type="primary")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cached chunks (ChromaDB)", pipeline.store.count())
    c2.metric("BM25 index size", pipeline.bm25.index_size)
    c3.metric("Dense index size", pipeline.dense.index_size)
    c4.metric("Cached embeddings", len(pipeline.dense.cache))

    if not run:
        return
    if not query.strip():
        st.warning("Enter a query first.")
        return

    if not getattr(pipeline.dense._encoder, "is_loaded", True):
        st.info("ℹ️ Loading embedding model (`sentence-transformers/all-MiniLM-L6-v2`). "
                "First-time run downloads ~90 MB to Hugging Face cache; subsequent runs are instant.")

    with st.spinner("Running ingestion and indexing (BM25 + Dense embeddings)..."):
        result = pipeline.ingest(query, sync_dense=True)

    if result.is_empty:
        st.error("Gateway retrieved nothing for this query - nothing to chunk or index.")
        for err in result.gateway_result.errors:
            st.warning(f"[{err.kind}] {err.source}: {err.message}")
        return

    st.success(f"Ingested {result.chunks_produced} chunk(s) from "
               f"{len(result.gateway_result.documents)} document(s).")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Chunks produced", result.chunks_produced)
    m2.metric("Newly inserted", result.upsert_report.inserted)
    m3.metric("BM25 index size", result.bm25_index_size)
    m4.metric("Dense index size", result.dense_index_size)

    st.markdown("**Measured latency (ms)**")
    st.write({k: round(v, 1) for k, v in result.latency_ms.items()})

    tab_chunks, tab_bm25, tab_dense, tab_hybrid, tab_vector_store = st.tabs(
        ["Chunks", "BM25 (Stage 5)", "Dense (Stage 6)", "Hybrid Fusion (Stage 7)", "Chroma Store (Stage 4)"]
    )

    curr_doc_ids = set(result.current_query_doc_ids) if getattr(result, "current_query_doc_ids", None) else None

    with tab_chunks:
        corpus = pipeline.store.all_documents_and_ids()
        current_chunks = []
        older_chunks = []
        for cid, doc, meta in zip(corpus["ids"], corpus["documents"], corpus["metadatas"]):
            if curr_doc_ids and meta.get("doc_id") in curr_doc_ids:
                current_chunks.append((cid, doc, meta))
            else:
                older_chunks.append((cid, doc, meta))

        st.markdown(f"**Chunks for Current Query: *{query}* ({len(current_chunks)} fresh chunks)**")
        for cid, doc, meta in current_chunks:
            with st.expander(f"[{meta.get('chunk_index')}] {meta.get('source_title')} "
                             f"- {meta.get('token_count')} tokens"):
                st.write({"chunk_id": cid, **meta})
                st.text(doc)

        if older_chunks:
            with st.expander(f"Prior Cached Chunks in ChromaDB ({len(older_chunks)} older chunks from past queries)"):
                for cid, doc, meta in older_chunks[:50]:
                    st.caption(f"[{meta.get('chunk_index')}] {meta.get('source_title')} (chunk_id: {cid[:12]}...)")
                if len(older_chunks) > 50:
                    st.caption(f"... and {len(older_chunks) - 50} more older chunks in ChromaDB.")

    with tab_bm25:
        st.markdown(f"**BM25 Lexical Retrieval (Filtered to current query: *{query}*)**")
        bm25_hits = pipeline.bm25.search(query, top_k=settings.retrieval.bm25_top_k, allowed_doc_ids=curr_doc_ids)
        if not bm25_hits:
            st.info("No BM25 match above zero score for this query's terms in newly fetched documents.")
        for h in bm25_hits:
            st.write(f"Rank {h.rank} | BM25 Score: **{h.score:.4f}** | {h.metadata.get('source_title')}")
            st.caption(h.text[:300])

    with tab_dense:
        st.markdown(f"**Dense Semantic Retrieval ({pipeline.dense.encoder_label} - current query: *{query}*)**")
        dense_hits = pipeline.dense.search(query, top_k=settings.retrieval.dense_top_k, allowed_doc_ids=curr_doc_ids)
        if not dense_hits:
            st.info("No dense results returned for newly fetched documents.")
        for h in dense_hits:
            st.write(f"Rank {h.rank} | Cosine Similarity: **{h.score:.4f}** | {h.metadata.get('source_title')}")
            st.caption(h.text[:300])

    with tab_hybrid:
        st.markdown(f"**Hybrid Fusion ({settings.retrieval.fusion_method}, "
                    f"α={settings.retrieval.alpha_bm25}, β={settings.retrieval.beta_dense} - current query: *{query}*)**")
        hybrid_res = pipeline.hybrid.search(
            query,
            top_k=settings.retrieval.hybrid_top_k,
            bm25_top_k=settings.retrieval.bm25_top_k,
            dense_top_k=settings.retrieval.dense_top_k,
            allowed_doc_ids=curr_doc_ids,
        )
        if hybrid_res.warnings:
            for w in hybrid_res.warnings:
                st.warning(w)

        h_c1, h_c2, h_c3, h_c4 = st.columns(4)
        h_c1.metric("BM25 candidates", hybrid_res.bm25_candidates)
        h_c2.metric("Dense candidates", hybrid_res.dense_candidates)
        h_c3.metric("Overlap (both)", hybrid_res.overlap)
        h_c4.metric("Fused union", hybrid_res.union_size)

        if hybrid_res.hits:
            rows = [h.as_row() for h in hybrid_res.hits]
            st.dataframe(rows, use_container_width=True)
            for h in hybrid_res.hits:
                with st.expander(f"Rank {h.rank}: Fused score {h.fused_score:.4f} "
                                 f"[{'+'.join(h.sources)}] - {h.metadata.get('source_title')}"):
                    st.write({
                        "chunk_id": h.chunk_id,
                        "fused_score": h.fused_score,
                        "bm25_score": h.bm25_score,
                        "bm25_norm": h.bm25_norm,
                        "dense_score": h.dense_score,
                        "dense_norm": h.dense_norm,
                        "fusion_note": h.fusion_note,
                    })
                    st.text(h.text)
        else:
            st.info("No hybrid results produced.")

    with tab_vector_store:
        st.caption("ChromaDB vector store query using collection embedding.")
        chroma_hits = pipeline.store.query(query, top_k=5)
        for h in chroma_hits:
            st.write(f"Distance: {h.distance:.4f} | {h.metadata.get('source_title')}")
            st.caption(h.text[:300])


def render_reranking(settings) -> None:
    """Stage 8 panel: run hybrid retrieval then cross-encoder re-ranking on a live query."""
    from ingestion.pipeline import IngestionPipeline

    st.subheader("Re-ranking (Stage 8)")

    st.info(
        "**Model substitution note** — Section 11 of the spec names RAGatouille + ColBERT. "
        "RAGatouille cannot be installed on native Windows: every release depends on "
        "`voyager` (Spotify\'s ANN library), which ships no Windows wheel. "
        "Cross-Encoder re-ranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`, part of "
        "`sentence-transformers` which is already installed) fills the same architectural "
        "slot — it receives Stage 7\'s hybrid candidates, scores query-chunk relevance, "
        "and returns a new ranking with the original rank/score preserved alongside the "
        "new score. For the write-up: *\"ColBERT/RAGatouille was substituted with a "
        "Cross-Encoder re-ranker due to a Windows packaging incompatibility; both fill the "
        "re-ranking role in the architecture.\"*"
    )

    if "pipeline" not in st.session_state:
        st.session_state.pipeline = IngestionPipeline(settings)
    pipeline = st.session_state.pipeline

    st.caption("Run the ingestion pipeline first (Ingestion & Retrieval tab) to populate the index.")

    col_q, col_ck, col_fk = st.columns([3, 1, 1])
    with col_q:
        query = st.text_input("Query", key="rerank_query",
                              placeholder="Explain how TCP congestion control works.")
    with col_ck:
        candidate_k = st.number_input("Candidates (hybrid top-k)", min_value=1, max_value=50,
                                      value=settings.retrieval.hybrid_top_k, step=1,
                                      key="rerank_candidate_k")
    with col_fk:
        final_k = st.number_input("Final results (re-ranked top-k)", min_value=1, max_value=50,
                                  value=settings.rerank.top_k, step=1,
                                  key="rerank_final_k")

    run = st.button("Run re-ranking", type="primary", key="rerank_run")

    st.markdown("**Re-ranker configuration**")
    st.write(pipeline.reranker.describe())

    if not run:
        return
    if not query.strip():
        st.warning("Enter a query first.")
        return

    if pipeline.bm25.index_size == 0:
        st.warning(
            "Index is empty. Run ingestion first (Ingestion & Retrieval tab) so "
            "there are chunks to re-rank."
        )
        return

    with st.spinner("Scoring query-chunk pairs with cross-encoder..."):
        result = pipeline.reranked_search(query,
                                          candidate_k=int(candidate_k),
                                          final_k=int(final_k))

    # ---- metrics row ----
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Candidates in", result.candidates_in)
    m2.metric("Results out", len(result.hits))
    moved_up   = sum(1 for h in result.hits if h.rank_delta is not None and h.rank_delta > 0)
    moved_down = sum(1 for h in result.hits if h.rank_delta is not None and h.rank_delta < 0)
    unchanged  = sum(1 for h in result.hits if h.rank_delta == 0)
    m3.metric("Moved up ↑", moved_up)
    m4.metric("Moved down ↓", moved_down)
    m5.metric("Unchanged →", unchanged)

    total_ms = result.latency_ms.get("total")
    st.caption(f"Latency: {total_ms:.1f} ms" if total_ms is not None else "")

    # ---- degradation banner ----
    if not result.reranking_applied:
        st.warning(
            f"Re-ranking was not applied — degraded to input order. "
            f"Reason: {result.degraded_reason or 'unknown'}"
        )
    else:
        st.success("Re-ranking applied successfully.")

    if result.is_empty:
        st.info("No results returned. Ensure the index has chunks for this query.")
        return

    # ---- before/after table ----
    st.markdown("**Before → After rank comparison**")
    rows = [h.as_row() for h in result.hits]
    st.dataframe(rows, use_container_width=True)

    # ---- per-hit expanders ----
    st.markdown("**Result details**")
    for h in result.hits:
        delta_str = (
            f"↑{h.rank_delta}" if (h.rank_delta is not None and h.rank_delta > 0)
            else (f"↓{abs(h.rank_delta)}" if (h.rank_delta is not None and h.rank_delta < 0)
                  else "→")
        )
        ce_str = f"{h.cross_encoder_score:.4f}" if h.cross_encoder_score is not None else "N/A"
        label = (f"Rank {h.new_rank} {delta_str} | CE score: {ce_str} "
                 f"| {(h.metadata or {}).get('source_title', 'N/A')}")
        with st.expander(label):
            st.write({
                "chunk_id": h.chunk_id,
                "new_rank": h.new_rank,
                "cross_encoder_score": ce_str,
                "original_rank": h.original_rank if h.original_rank is not None else "N/A",
                "original_score (hybrid fused)": (
                    round(h.original_score, 4) if h.original_score is not None else "N/A"),
                "rank_delta": h.rank_delta if h.rank_delta is not None else "N/A",
            })
            st.text(h.text)


def render_compression(settings) -> None:
    """Stage 10 panel: DSPy opt -> dynamic query-aware compression -> token stats.
    Stage 11 token measurement is surfaced here via the shared TokenCounter.
    """
    from ingestion.pipeline import IngestionPipeline
    from llm.token_counter import TokenCounter

    st.subheader("Stage 10 — Dynamic Query-Aware Compression  +  Stage 11 — Token Measurement")
    st.write(
        "Compresses the DSPy-optimised context to fit a configurable token budget. "
        "Three strategies are available for scientific comparison. "
        "All token counts are produced by the shared **tiktoken** counter (Stage 11) "
        "so every number in this panel uses exactly the same code path."
    )

    if "pipeline" not in st.session_state:
        st.session_state.pipeline = IngestionPipeline(settings)
    pipeline = st.session_state.pipeline

    st.caption("Run the Ingestion & Retrieval tab first to populate the index.")

    col_q, col_strat, col_budget = st.columns([3, 2, 1])
    with col_q:
        query = st.text_input("Query", key="comp_query",
                              placeholder="Explain how TCP congestion control works.")
    with col_strat:
        strategy = st.selectbox(
            "Compression strategy",
            ["query_aware_sentence", "top_k_sentences", "truncate"],
            index=["query_aware_sentence", "top_k_sentences", "truncate"].index(
                settings.optimization.compression_strategy
            ),
            key="comp_strategy",
        )
    with col_budget:
        budget = st.number_input(
            "Token budget",
            min_value=50, max_value=4000,
            value=settings.optimization.context_token_budget,
            step=50, key="comp_budget",
        )

    c1, c2 = st.columns(2)
    with c1:
        candidate_k = st.number_input("Hybrid top-k", min_value=1, max_value=50,
                                      value=settings.retrieval.hybrid_top_k, step=1,
                                      key="comp_ck")
    with c2:
        final_k = st.number_input("Re-ranked top-k", min_value=1, max_value=50,
                                  value=settings.rerank.top_k, step=1, key="comp_fk")

    run = st.button("Run compression pipeline", type="primary", key="comp_run")

    st.markdown("**Compressor configuration**")
    st.write(pipeline.compressor.describe())

    # ── Stage 11: shared token counter introspection ──────────────────────
    st.markdown("**Stage 11 — Token Counter (tiktoken)**")
    tc = TokenCounter(encoding_name=settings.llm.tokenizer_encoding)
    st.write(tc.describe())

    if not run:
        return
    if not query.strip():
        st.warning("Enter a query first.")
        return
    if pipeline.bm25.index_size == 0:
        st.warning("Index is empty. Run ingestion first so there are chunks to compress.")
        return

    # ── run stages 8 → 9 → 10 ─────────────────────────────────────────────
    with st.spinner("Re-ranking and optimising context (Stages 8-9)..."):
        rerank_res = pipeline.reranked_search(
            query, candidate_k=int(candidate_k), final_k=int(final_k)
        )
        opt_res = pipeline.dspy_optimize(query, rerank_result=rerank_res)

    with st.spinner("Compressing context (Stage 10)..."):
        # create a compressor with the dashboard-selected strategy + budget
        from optimization.compressor import DynamicContextCompressor
        compressor = DynamicContextCompressor(
            settings=settings,
            strategy=strategy,
            token_budget=int(budget),
        )
        comp_res = compressor.compress(query, opt_res.optimized_context)

    # ── Stage 11: measure all three context versions with TokenCounter ────
    pre_dspy_tokens  = tc.count(opt_res.raw_context)
    post_dspy_tokens = tc.count(opt_res.optimized_context)
    post_comp_tokens = tc.count(comp_res.compressed_text)

    # ── metrics row ───────────────────────────────────────────────────────
    st.markdown("### Token reduction waterfall (measured by tiktoken)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Raw chunks (Stage 8)",   pre_dspy_tokens,  help="Before DSPy optimisation")
    m2.metric("DSPy output (Stage 9)",  post_dspy_tokens,
              delta=post_dspy_tokens - pre_dspy_tokens,
              delta_color="inverse",    help="DSPy reduction")
    m3.metric("After compression (Stage 10)", post_comp_tokens,
              delta=post_comp_tokens - post_dspy_tokens,
              delta_color="inverse",   help="Compression reduction")
    total_reduction = pre_dspy_tokens - post_comp_tokens
    pct = f"{total_reduction / pre_dspy_tokens * 100:.1f}%" if pre_dspy_tokens else "N/A"
    m4.metric("Total reduction", f"{total_reduction} tokens  ({pct})")

    # ── degradation banners ───────────────────────────────────────────────
    if not opt_res.optimization_applied:
        st.warning(
            f"DSPy optimization degraded to passthrough — {opt_res.degraded_reason or 'unknown'}"
        )
    else:
        st.success("✅ DSPy context optimisation (Stage 9) applied.")

    if comp_res.compression_applied:
        st.success(
            f"✅ Compression (Stage 10, strategy=**{comp_res.strategy}**) applied. "
            f"{comp_res.sentences_kept}/{comp_res.sentences_considered} sentences kept."
        )
    else:
        st.info(
            f"Compression not applied — {comp_res.degraded_reason or 'unknown reason'}"
        )

    # ── side-by-side comparison ───────────────────────────────────────────
    st.markdown("### Context at each stage")
    col1, col2, col3 = st.columns(3)
    with col1:
        q_comp_hash = abs(hash(query))
        st.markdown(f"**Raw chunks — {pre_dspy_tokens} tokens**")
        st.text_area("raw", value=opt_res.raw_context, height=300,
                     key=f"comp_raw_{q_comp_hash}", disabled=True, label_visibility="collapsed")
    with col2:
        st.markdown(f"**DSPy optimised — {post_dspy_tokens} tokens**")
        st.text_area("dspy", value=opt_res.optimized_context, height=300,
                     key=f"comp_dspy_{q_comp_hash}", disabled=True, label_visibility="collapsed")
    with col3:
        st.markdown(f"**Compressed — {post_comp_tokens} tokens**")
        st.text_area("comp", value=comp_res.compressed_text, height=300,
                     key=f"comp_out_{q_comp_hash}", disabled=True, label_visibility="collapsed")

    # ── detailed stats ────────────────────────────────────────────────────
    with st.expander("Compression stats (Stage 10)"):
        st.json(comp_res.stats())
    with st.expander("DSPy optimisation stats (Stage 9)"):
        st.json(opt_res.stats())


def render_dspy_optimization(settings) -> None:
    st.subheader("Stage 9 — DSPy Context Optimization")
    st.write(
        "Programmatic context restructuring and query-focused filtering. "
        "Transforms Stage 8's re-ranked candidate chunks into a structured, "
        "query-targeted context strictly grounded in the retrieved text."
    )

    if "pipeline" not in st.session_state:
        st.session_state.pipeline = IngestionPipeline(settings)
    pipeline = st.session_state.pipeline

    st.caption("Run the ingestion pipeline first (Ingestion & Retrieval tab) to populate the index.")

    col_q, col_ck, col_fk = st.columns([3, 1, 1])
    with col_q:
        query = st.text_input("Query", key="dspy_query",
                              placeholder="Explain how TCP congestion control works.")
    with col_ck:
        candidate_k = st.number_input("Candidates (hybrid top-k)", min_value=1, max_value=50,
                                      value=settings.retrieval.hybrid_top_k, step=1,
                                      key="dspy_candidate_k")
    with col_fk:
        final_k = st.number_input("Re-ranked top-k", min_value=1, max_value=50,
                                  value=settings.rerank.top_k, step=1,
                                  key="dspy_final_k")

    run = st.button("Run DSPy optimization", type="primary", key="dspy_run")

    st.markdown("**Optimizer configuration**")
    st.write(pipeline.optimizer.describe())

    if not run:
        return
    if not query.strip():
        st.warning("Enter a query first.")
        return

    if pipeline.bm25.index_size == 0:
        st.warning(
            "Index is empty. Run ingestion first (Ingestion & Retrieval tab) so "
            "there are chunks to optimize."
        )
        return

    with st.spinner("Re-ranking and optimizing context with DSPy..."):
        rerank_res = pipeline.reranked_search(query, candidate_k=int(candidate_k), final_k=int(final_k))
        result = pipeline.dspy_optimize(query, rerank_result=rerank_res)

    # ---- metrics row ----
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Input chunks", result.input_chunks)
    m2.metric("Input tokens", result.input_tokens)
    m3.metric("Output tokens", result.output_tokens)
    reduction_pct = (f"{result.token_reduction_ratio * 100:.1f}%"
                     if result.token_reduction_ratio is not None else "N/A")
    m4.metric("Token reduction", f"{result.token_reduction_tokens} ({reduction_pct})")
    total_ms = result.latency_ms.get("total")
    m5.metric("Latency", f"{total_ms:.1f} ms" if total_ms is not None else "N/A")

    # ---- degradation banner ----
    if not result.optimization_applied:
        st.warning(
            f"DSPy optimization was not applied — degraded to passthrough. "
            f"Reason: {result.degraded_reason or 'unknown'}"
        )
    else:
        st.success("DSPy context optimization applied successfully.")

    if result.is_empty:
        st.info("No context returned. Ensure the index has chunks for this query.")
        return

    # ---- side-by-side comparison ----
    st.markdown("**Context Before vs After Optimization**")
    col_before, col_after = st.columns(2)
    q_dspy_hash = abs(hash(query))
    with col_before:
        st.markdown(f"**Before Optimization (Raw Chunks — {result.input_tokens} tokens)**")
        st.text_area("Raw re-ranked context", value=result.raw_context, height=350, key=f"raw_ctx_area_{q_dspy_hash}", disabled=True)
    with col_after:
        st.markdown(f"**After DSPy Optimization (Query-Focused — {result.output_tokens} tokens)**")
        st.text_area("DSPy optimized context", value=result.optimized_context, height=350, key=f"opt_ctx_area_{q_dspy_hash}", disabled=True)

    # ---- chunk citation and status table ----
    st.markdown("**Chunk Provenance & Retention**")
    rows = [h.as_dict() for h in result.hits]
    st.dataframe(rows, use_container_width=True)


def render_naive_rag(settings) -> None:
    from pipelines.naive_rag import NaiveRAGPipeline
    from ingestion.pipeline import IngestionPipeline

    st.subheader("Naive RAG Baseline Pipeline (Stage 13)")
    st.caption(
        "Standard unoptimized RAG pipeline: Dense retrieval → top-k chunks → raw concatenation → "
        "shared LLM client → response. Serves as the experimental control baseline."
    )

    if "pipeline" not in st.session_state:
        with st.spinner("Initialising pipeline..."):
            st.session_state.pipeline = IngestionPipeline(settings)
    pipeline = st.session_state.pipeline

    if "naive_pipeline" not in st.session_state:
        st.session_state.naive_pipeline = NaiveRAGPipeline(
            settings=settings,
            ingestion_pipeline=pipeline,
        )
    naive_pipeline = st.session_state.naive_pipeline

    col_q, col_k = st.columns([4, 1])
    with col_q:
        query = st.text_input("Research query", key="naive_query", placeholder="Explain how TCP congestion control works.")
    with col_k:
        top_k = st.number_input("Top-k chunks", min_value=1, max_value=20, value=settings.retrieval.naive_top_k, step=1, key="naive_top_k")

    col_btn, col_sync = st.columns([1, 3])
    with col_btn:
        run = st.button("Run Naive RAG", type="primary", key="naive_run")
    with col_sync:
        sync_ingest = st.checkbox("Fetch from gateway if missing", value=True, key="naive_sync")

    st.markdown("**LLM Client Configuration (Stage 12)**")
    st.write(naive_pipeline.llm_client.describe())

    if not run:
        return
    if not query.strip():
        st.warning("Enter a query first.")
        return

    with st.spinner("Executing Naive RAG (Retrieve -> Concatenate -> LLM)..."):
        try:
            res = naive_pipeline.run(query, top_k=int(top_k), sync_ingest=sync_ingest)
        except Exception as exc:
            st.error(f"Execution failed: {exc}")
            return

    if res.warnings:
        for w in res.warnings:
            st.warning(w)

    # Metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Retrieved chunks", len(res.hits))
    m2.metric("Prompt tokens", res.prompt_tokens)
    m3.metric("Completion tokens", res.completion_tokens)
    m4.metric("Total tokens", res.total_tokens)
    m5.metric("Cost", res.cost_display)

    st.markdown("### Generated Answer")
    st.info(res.answer)

    # Latencies
    st.markdown("**Latency Breakdown**")
    l_cols = st.columns(len(res.latency_ms))
    for col, (k_lat, v_lat) in zip(l_cols, res.latency_ms.items()):
        col.metric(f"{k_lat.capitalize()} latency", f"{v_lat:.1f} ms")

    # Raw Concatenated Context
    st.markdown(f"**Raw Concatenated Context ({res.context_tokens} tokens)**")
    st.text_area("Concatenated Context", value=res.context, height=250, key=f"naive_ctx_area_{abs(hash(res.query))}", disabled=True)

    # Chunk table
    if res.hits:
        st.markdown("**Retrieved Chunks**")
        rows = [
            {
                "rank": h.rank,
                "chunk_id": h.chunk_id,
                "score": f"{h.score:.4f}",
                "doc_id": h.doc_id,
                "preview": h.text[:100] + "..." if len(h.text) > 100 else h.text,
            }
            for h in res.hits
        ]
        st.dataframe(rows, use_container_width=True)


def render_dcr_rag(settings) -> None:
    from pipelines.dcr_rag import DCRRAGPipeline
    from ingestion.pipeline import IngestionPipeline

    st.subheader("Optimized DCR Pipeline (Stage 14)")
    st.caption(
        "Complete multi-stage architecture: Gateway -> ChromaDB cache -> Hybrid retrieval (BM25 + Dense) -> "
        "Cross-Encoder re-ranking -> DSPy context optimization -> Dynamic query-aware compression -> Shared LLM."
    )

    if "pipeline" not in st.session_state:
        with st.spinner("Initialising pipeline..."):
            st.session_state.pipeline = IngestionPipeline(settings)
            if st.session_state.pipeline.dense.index_size == 0 and st.session_state.pipeline.store.count() > 0:
                st.session_state.pipeline.refresh_dense()
    pipeline = st.session_state.pipeline

    if "dcr_pipeline" not in st.session_state:
        st.session_state.dcr_pipeline = DCRRAGPipeline(
            settings=settings,
            ingestion_pipeline=pipeline,
        )
    dcr_pipeline = st.session_state.dcr_pipeline

    col_q, col_sync = st.columns([4, 1])
    with col_q:
        query = st.text_input("Research query", key="dcr_query", placeholder="Explain how TCP congestion control works.")
    with col_sync:
        sync_ingest = st.checkbox("Fetch from gateway & cache in ChromaDB", value=True, key="dcr_sync")

    with st.expander("Pipeline Tuning Controls", expanded=False):
        c_k1, c_k2, c_b = st.columns(3)
        with c_k1:
            candidate_k = st.number_input("Hybrid Candidates (Stage 7)", min_value=1, max_value=50,
                                          value=settings.retrieval.hybrid_top_k, step=1, key="dcr_cand_k")
        with c_k2:
            rerank_k = st.number_input("Re-ranked Chunks (Stage 8)", min_value=1, max_value=50,
                                       value=settings.rerank.top_k, step=1, key="dcr_rerank_k")
        with c_b:
            budget = st.number_input("Token Budget (Stage 10)", min_value=50, max_value=4000,
                                     value=settings.optimization.context_token_budget, step=50, key="dcr_budget")

    run = st.button("Run Optimized DCR", type="primary", key="dcr_run")

    if not run:
        return
    if not query.strip():
        st.warning("Enter a query first.")
        return

    with st.spinner("Executing DCR (Hybrid -> Re-rank -> DSPy -> Compress -> LLM)..."):
        try:
            res = dcr_pipeline.run(
                query,
                candidate_k=int(candidate_k),
                rerank_top_k=int(rerank_k),
                token_budget=int(budget),
                sync_ingest=sync_ingest,
            )
        except Exception as exc:
            st.error(f"Execution failed: {exc}")
            return

    if res.warnings:
        for w in res.warnings:
            st.warning(w)

    if res.degraded_reasons:
        for stage_name, reason in res.degraded_reasons.items():
            st.info(f"[{stage_name.capitalize()}] Degraded: {reason}")

    # Metrics
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Final context tokens", res.final_context_tokens)
    red_str = f"{res.token_reduction_ratio * 100:.1f}%" if res.token_reduction_ratio is not None else "N/A"
    m2.metric("Token reduction", f"{res.token_reduction_tokens} ({red_str})")
    m3.metric("Prompt tokens", res.prompt_tokens)
    m4.metric("Completion tokens", res.completion_tokens)
    m5.metric("Total tokens", res.total_tokens)
    m6.metric("Cost", res.cost_display)

    st.markdown("### Generated Answer")
    st.info(res.answer)

    # Latencies
    st.markdown("**Latency Breakdown (ms)**")
    l_cols = st.columns(len(res.latency_ms))
    for col, (k_lat, v_lat) in zip(l_cols, res.latency_ms.items()):
        col.metric(f"{k_lat.replace('_', ' ').capitalize()}", f"{v_lat:.1f} ms")

    # Context progression tabs
    st.markdown("### Context Progression Across Stages")
    c_tab1, c_tab2, c_tab3 = st.tabs(["Raw Candidates (Stage 8)", "DSPy Structured (Stage 9)", "Final Compressed (Stage 10)"])
    q_hash = abs(hash(res.query))
    with c_tab1:
        st.caption(f"Raw retrieved text — {res.raw_context_tokens} tokens")
        st.text_area("Raw", value=res.raw_context, height=260, key=f"dcr_raw_ctx_{q_hash}", disabled=True)
    with c_tab2:
        st.caption(f"DSPy query-focused context — {res.dspy_context_tokens} tokens")
        st.text_area("DSPy", value=res.dspy_context, height=260, key=f"dcr_dspy_ctx_{q_hash}", disabled=True)
    with c_tab3:
        st.caption(f"Budget-enforced compressed context — {res.final_context_tokens} tokens")
        st.text_area("Compressed", value=res.context, height=260, key=f"dcr_final_ctx_{q_hash}", disabled=True)

    # Chunk provenance
    with st.expander("Re-ranked Chunks Provenance"):
        st.dataframe([h.as_row() for h in res.reranked_hits], use_container_width=True)


def render_comparison(settings) -> None:
    from pipelines.comparison import ComparisonEngine
    from ingestion.pipeline import IngestionPipeline

    st.subheader("Side-by-Side Comparison Engine (Stage 15)")
    st.caption(
        "Controlled experimental evaluation: Naive RAG vs Optimized DCR on the exact same research query, "
        "sharing the identical LLM provider, decoding parameters, and system prompt."
    )

    if "pipeline" not in st.session_state:
        with st.spinner("Initialising pipeline..."):
            st.session_state.pipeline = IngestionPipeline(settings)
            if st.session_state.pipeline.dense.index_size == 0 and st.session_state.pipeline.store.count() > 0:
                st.session_state.pipeline.refresh_dense()
    pipeline = st.session_state.pipeline

    if "comparison_engine" not in st.session_state:
        st.session_state.comparison_engine = ComparisonEngine(
            settings=settings,
            ingestion_pipeline=pipeline,
        )
    engine = st.session_state.comparison_engine

    col_q, col_sync = st.columns([4, 1])
    with col_q:
        query = st.text_input("Research query", key="cmp_query", placeholder="Explain how TCP congestion control works.")
    with col_sync:
        sync_ingest = st.checkbox("Fetch from gateway & cache in ChromaDB", value=True, key="cmp_sync")

    with st.expander("Tuning Parameters", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        naive_k = c1.number_input("Naive top-k", min_value=1, max_value=20, value=settings.retrieval.naive_top_k, step=1, key="cmp_naive_k")
        cand_k = c2.number_input("DCR Candidate top-k", min_value=1, max_value=50, value=settings.retrieval.hybrid_top_k, step=1, key="cmp_cand_k")
        rerank_k = c3.number_input("DCR Re-ranked top-k", min_value=1, max_value=50, value=settings.rerank.top_k, step=1, key="cmp_rerank_k")
        budget = c4.number_input("DCR Token Budget", min_value=50, max_value=4000, value=settings.optimization.context_token_budget, step=50, key="cmp_budget")

    # ── Clear stale results whenever the query text changes ──────────────
    if st.session_state.get("cmp_last_query") != query:
        st.session_state.pop("cmp_result", None)
        st.session_state["cmp_last_query"] = query

    run = st.button("Run Side-by-Side Comparison", type="primary", key="cmp_run")

    if run:
        if not query.strip():
            st.warning("Enter a query first.")
            return
        with st.spinner("Running Naive RAG baseline and Optimized DCR pipeline side-by-side..."):
            try:
                comp = engine.compare(
                    query=query,
                    naive_top_k=int(naive_k),
                    dcr_candidate_k=int(cand_k),
                    dcr_rerank_top_k=int(rerank_k),
                    dcr_token_budget=int(budget),
                    sync_ingest=sync_ingest,
                )
                # Store keyed by this exact query so results never bleed between queries
                st.session_state["cmp_result"] = comp
                st.session_state["cmp_last_query"] = query
                try:
                    from storage.experiment_store import ExperimentStore
                    store = ExperimentStore(settings=settings)
                    exp_id = store.save_comparison(comp)
                    st.session_state["cmp_exp_id"] = exp_id
                except Exception:
                    st.session_state["cmp_exp_id"] = None
                st.session_state.pop("cmp_ragas_result", None)
            except Exception as exc:
                st.error(f"Comparison failed: {exc}")
                return

    # ── Guard: only render results if they belong to the current query ───
    comp = st.session_state.get("cmp_result")
    if comp is None or comp.query != query:
        if query.strip():
            st.info("Press **Run Side-by-Side Comparison** to generate results for this query.")
        return

    # ── High-level Delta KPI Cards ───────────────────────────────────────
    st.markdown(f"### Measured Experimental Deltas  ·  *{comp.query}*")
    m1, m2, m3, m4, m5 = st.columns(5)
    ctx_pct = f"{comp.context_token_reduction_pct:.1f}%" if comp.context_token_reduction_pct is not None else "N/A"
    m1.metric("Context Tokens Saved", f"{comp.context_token_delta:,}", delta=f"↑ {ctx_pct} reduction", delta_color="normal")

    prompt_pct = f"{comp.prompt_token_reduction_pct:.1f}%" if comp.prompt_token_reduction_pct is not None else "N/A"
    m2.metric("Prompt Tokens Saved", f"{comp.prompt_token_delta:,}", delta=f"↑ {prompt_pct} reduction", delta_color="normal")

    tot_pct = f"{comp.total_token_reduction_pct:.1f}%" if comp.total_token_reduction_pct is not None else "N/A"
    m3.metric("Total Tokens Saved", f"{comp.total_token_delta:,}", delta=f"↑ {tot_pct} reduction", delta_color="normal")

    gen_lat_delta = comp.naive_generation_latency_ms - comp.dcr_generation_latency_ms
    lat_label = f"{abs(gen_lat_delta):.0f} ms faster" if gen_lat_delta > 0 else (f"{abs(gen_lat_delta):.0f} ms slower" if gen_lat_delta < 0 else "0 ms")
    m4.metric("Generation Speedup", f"{gen_lat_delta:+.0f} ms", delta=lat_label, delta_color="normal")

    cost_pct = f"{comp.cost_savings_pct:.1f}%" if comp.cost_savings_pct is not None else "N/A"
    m5.metric("Cost Savings", comp.cost_delta_display, delta=f"{cost_pct} savings" if comp.cost_savings_pct is not None else None, delta_color="normal")

    # ── Side-by-side answers ─────────────────────────────────────────────
    st.markdown("### Generated Answers (Identical LLM & System Prompt)")
    col_ans1, col_ans2 = st.columns(2)
    with col_ans1:
        st.markdown("**Naive RAG Answer (Baseline)**")
        st.info(comp.naive_result.answer)
    with col_ans2:
        st.markdown("**Optimized DCR Answer**")
        st.success(comp.dcr_result.answer)

    # ── Metrics Comparison Table ─────────────────────────────────────────
    st.markdown("### Metrics Comparison Table")
    st.caption(f"All numbers measured for query: *{comp.query}*")
    st.dataframe(comp.summary_table(), use_container_width=True)

    # ── Side-by-side Contexts ────────────────────────────────────────────
    st.markdown("### Retrieved vs Optimized Context")
    st.caption(
        f"Naive RAG: top-{len(comp.naive_result.hits)} chunks from dense retrieval  ·  "
        f"DCR: top-{len(comp.dcr_result.reranked_hits)} chunks after hybrid + rerank + DSPy + compression"
    )
    col_ctx1, col_ctx2 = st.columns(2)
    with col_ctx1:
        st.markdown(f"**Naive RAG Context ({comp.naive_context_tokens} tokens)**")
        # Show chunk provenance inline so the user can verify source titles
        naive_titles = sorted(set(
            h.metadata.get('source_title', 'Unknown') for h in comp.naive_result.hits
        ))
        st.caption("Sources: " + ", ".join(naive_titles) if naive_titles else "")
        st.text_area("Naive Context", value=comp.naive_result.context, height=320,
                     key=f"cmp_naive_ctx_{abs(hash(comp.query))}", disabled=True)
    with col_ctx2:
        st.markdown(f"**DCR Optimized & Compressed Context ({comp.dcr_context_tokens} tokens)**")
        dcr_titles = sorted(set(
            h.metadata.get('source_title', 'Unknown') for h in comp.dcr_result.reranked_hits
        ))
        st.caption("Sources: " + ", ".join(dcr_titles) if dcr_titles else "")
        st.text_area("DCR Context", value=comp.dcr_result.context, height=320,
                     key=f"cmp_dcr_ctx_{abs(hash(comp.query))}", disabled=True)

    with st.expander("Retrieved Chunks Provenance (Side-by-Side)"):
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.markdown(f"**Naive RAG Hits ({len(comp.naive_result.hits)} chunks)**")
            if comp.naive_result.hits:
                st.dataframe([
                    {
                        "rank": h.rank,
                        "chunk_id": h.chunk_id[:12],
                        "source": h.metadata.get("source_title", "Unknown"),
                        "score": f"{h.score:.4f}",
                        "preview": h.text[:120] + "..." if len(h.text) > 120 else h.text,
                    }
                    for h in comp.naive_result.hits
                ], use_container_width=True)
            else:
                st.info("No chunks retrieved.")
        with col_p2:
            st.markdown(f"**DCR Reranked Hits ({len(comp.dcr_result.reranked_hits)} chunks)**")
            if comp.dcr_result.reranked_hits:
                st.dataframe([
                    {
                        "rank": h.new_rank,
                        "chunk_id": h.chunk_id[:12],
                        "source": (h.metadata or {}).get("source_title", "Unknown"),
                        "score": f"{h.cross_encoder_score:.4f}" if h.cross_encoder_score is not None else "N/A",
                        "preview": h.text[:120] + "..." if len(h.text) > 120 else h.text,
                    }
                    for h in comp.dcr_result.reranked_hits
                ], use_container_width=True)
            else:
                st.info("No chunks retrieved.")

    # ── Neutral Trade-off Analysis ───────────────────────────────────────
    st.markdown("### Objective Trade-Off Analysis")
    st.caption("Reporting measured trade-offs without winner declarations (Research Rule 4).")
    to = comp.trade_offs()
    t1, t2, t3 = st.columns(3)
    t1.metric("Token Efficiency Gain", f"{to['context_token_reduction_pct']}%", delta="Context reduction", delta_color="normal")
    t2.metric("Processing Latency Overhead", f"{to['latency_overhead_ms']:+.0f} ms", delta="Pipeline pre-processing", delta_color="off")
    t3.metric("LLM Decoding Acceleration", f"{to['generation_latency_delta_ms']:+.0f} ms", delta="Faster LLM completion", delta_color="normal")

    # ── Stage 16: RAGAS Quality Evaluation ──────────────────────────────
    st.markdown("### RAGAS Quality Evaluation (Stage 16)")
    st.caption("Standardized RAG quality assessment measuring Faithfulness (grounding) and Answer Relevancy.")

    col_ragas_btn, col_ragas_msg = st.columns([1, 3])
    with col_ragas_btn:
        run_ragas = st.button("🔬 Run RAGAS Evaluation", key=f"run_ragas_{abs(hash(comp.query))}")

    if run_ragas:
        from evaluation.ragas_evaluator import RagasEvaluator
        with st.spinner("Computing RAGAS faithfulness & answer relevancy metrics..."):
            evaluator = RagasEvaluator(settings=settings)
            ragas_res = evaluator.evaluate_comparison(comp)
            st.session_state["cmp_ragas_result"] = ragas_res
            if st.session_state.get("cmp_exp_id"):
                try:
                    from storage.experiment_store import ExperimentStore
                    ExperimentStore(settings=settings).update_ragas_scores(
                        st.session_state["cmp_exp_id"], ragas_res.as_dict()
                    )
                except Exception:
                    pass

    ragas_res = st.session_state.get("cmp_ragas_result")
    if ragas_res is not None and ragas_res.query == comp.query:
        if ragas_res.evaluation_applied:
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Naive Faithfulness", f"{ragas_res.naive_faithfulness:.3f}" if ragas_res.naive_faithfulness is not None else "N/A")
            r2.metric("DCR Faithfulness", f"{ragas_res.dcr_faithfulness:.3f}" if ragas_res.dcr_faithfulness is not None else "N/A",
                      delta=f"{ragas_res.faithfulness_delta:+.3f}" if ragas_res.faithfulness_delta is not None else None)
            r3.metric("Naive Answer Relevancy", f"{ragas_res.naive_answer_relevance:.3f}" if ragas_res.naive_answer_relevance is not None else "N/A")
            r4.metric("DCR Answer Relevancy", f"{ragas_res.dcr_answer_relevance:.3f}" if ragas_res.dcr_answer_relevance is not None else "N/A",
                      delta=f"{ragas_res.answer_relevance_delta:+.3f}" if ragas_res.answer_relevance_delta is not None else None)
            st.dataframe(ragas_res.summary_table(), use_container_width=True)
        else:
            st.warning(f"RAGAS evaluation bypassed: {ragas_res.degraded_reason}")
    else:
        st.info("Click **Run RAGAS Evaluation** to evaluate grounding (faithfulness) and answer relevance.")

    with st.expander("Full Comparative JSON Snapshot"):
        st.json(comp.as_dict())


def render_scientific_dashboard(settings) -> None:
    from storage.experiment_store import ExperimentStore
    import pandas as pd

    st.subheader("Scientific Comparison Dashboard & Benchmark Analytics (Stages 18–19)")
    st.write(
        "Aggregate analytics, empirical distributions, and persistent historical runs from the SQLite experiment store. "
        "Strict adherence to Research Integrity: neutral reporting, real measured numbers, and reproducible configs."
    )

    store = ExperimentStore(settings=settings)
    stats = store.aggregate_statistics()
    experiments = store.list_experiments(limit=500)

    # ── Top-level Aggregate KPI Cards ───────────────────────────────────
    st.markdown("### Empirical Benchmark Aggregates")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Experiments Stored", stats["count"])
    k2.metric("Avg Context Reduction", f"{stats['avg_context_reduction_pct']:.1f}%")
    k3.metric("Avg Tokens Saved", f"{stats['avg_total_tokens_saved']:.0f}")
    k4.metric("Avg Latency Overhead", f"{stats['avg_latency_overhead_ms']:+.0f} ms")
    k5.metric("Avg LLM Speedup", f"{stats['avg_generation_speedup_ms']:+.0f} ms")

    if stats.get("avg_ragas_dcr_faithfulness") is not None or stats.get("avg_ragas_dcr_relevancy") is not None:
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Avg Baseline Faithfulness", f"{stats.get('avg_ragas_naive_faithfulness') or 'N/A'}")
        q2.metric("Avg DCR Faithfulness", f"{stats.get('avg_ragas_dcr_faithfulness') or 'N/A'}")
        q3.metric("Avg Baseline Relevancy", f"{stats.get('avg_ragas_naive_relevancy') or 'N/A'}")
        q4.metric("Avg DCR Relevancy", f"{stats.get('avg_ragas_dcr_relevancy') or 'N/A'}")

    if not experiments:
        st.info("No experiments recorded yet in SQLite. Run comparisons in the **Comparison Engine (Stage 15)** tab or execute `python scripts/run_benchmarks.py` to populate data.")
        return

    # Convert to DataFrame for visualization
    df = pd.DataFrame(experiments)

    st.divider()
    st.markdown("### Empirical Distributions & Visual Analytics")
    c_chart1, c_chart2 = st.columns(2)

    with c_chart1:
        st.markdown("**Context Tokens: Naive RAG vs Optimized DCR**")
        chart_data = df[["query", "naive_context_tokens", "dcr_context_tokens"]].copy()
        chart_data["query_short"] = chart_data["query"].apply(lambda q: q[:25] + "..." if len(q) > 25 else q)
        chart_data = chart_data.set_index("query_short")[["naive_context_tokens", "dcr_context_tokens"]]
        chart_data.columns = ["Naive Context Tokens", "DCR Context Tokens"]
        st.bar_chart(chart_data)

    with c_chart2:
        st.markdown("**Context Token Reduction (%) by Query**")
        red_data = df[["query", "context_token_reduction_pct"]].copy()
        red_data["query_short"] = red_data["query"].apply(lambda q: q[:25] + "..." if len(q) > 25 else q)
        red_data = red_data.set_index("query_short")["context_token_reduction_pct"]
        st.line_chart(red_data)

    # ── Historical Runs Table & Inspector ────────────────────────────────
    st.divider()
    st.markdown("### Historical Runs Log")
    col_filter, col_exp_csv, col_exp_json = st.columns([2, 1, 1])
    with col_filter:
        search_filter = st.text_input("Filter by query keywords", placeholder="Filter queries...", key="dash_filter")
    with col_exp_csv:
        csv_data = store.export_csv()
        st.download_button(
            "📥 Export to CSV",
            data=csv_data,
            file_name="dcr_experiments.csv",
            mime="text/csv",
            key="dash_exp_csv",
            use_container_width=True,
        )
    with col_exp_json:
        jsonl_data = store.export_jsonl()
        st.download_button(
            "📥 Export to JSONL",
            data=jsonl_data,
            file_name="dcr_experiments.jsonl",
            mime="application/x-ndjson",
            key="dash_exp_jsonl",
            use_container_width=True,
        )

    filtered_df = df
    if search_filter.strip():
        filtered_df = df[df["query"].str.contains(search_filter, case=False, na=False)]

    display_cols = [
        "id", "timestamp", "query",
        "naive_context_tokens", "dcr_context_tokens", "context_token_reduction_pct",
        "total_token_delta", "latency_overhead_ms",
        "ragas_naive_faithfulness", "ragas_dcr_faithfulness",
        "ragas_naive_relevancy", "ragas_dcr_relevancy",
    ]
    st.dataframe(filtered_df[[c for c in display_cols if c in filtered_df.columns]], use_container_width=True)

    # ── Single Experiment Deep Dive ─────────────────────────────────────
    st.markdown("### Experiment Inspector")
    exp_ids = filtered_df["id"].tolist() if not filtered_df.empty else []
    if exp_ids:
        selected_id = st.selectbox("Select Experiment ID to Inspect", exp_ids, key="dash_select_id")
        selected_exp = store.get_experiment(int(selected_id))
        if selected_exp:
            st.markdown(f"**Query:** {selected_exp['query']}  ·  **Timestamp:** {selected_exp['timestamp']}")
            col_a1, col_a2 = st.columns(2)
            with col_a1:
                st.markdown("**Naive RAG Answer**")
                st.info(selected_exp["naive_answer"])
            with col_a2:
                st.markdown("**Optimized DCR Answer**")
                st.success(selected_exp["dcr_answer"])

            with st.expander("Inspected Experiment Contexts (Side-by-Side)"):
                cx1, cx2 = st.columns(2)
                with cx1:
                    st.text_area("Naive Context", value=selected_exp["naive_context"] or "", height=200, key=f"insp_n_{selected_id}", disabled=True)
                with cx2:
                    st.text_area("DCR Context", value=selected_exp["dcr_context"] or "", height=200, key=f"insp_d_{selected_id}", disabled=True)

    # ── Store Management ────────────────────────────────────────────────
    with st.expander("Database Maintenance"):
        confirm_clear = st.checkbox("Confirm clearing all experiment records", key="dash_confirm_clear")
        if st.button("🗑️ Clear All Experiments", type="secondary", disabled=not confirm_clear, key="dash_clear_btn"):
            deleted = store.clear_all()
            st.success(f"Cleared {deleted} experiment(s) from SQLite database.")
            st.rerun()


def main() -> None:
    settings = get_settings()
    st.set_page_config(page_title="DCR Engine", page_icon="⚙", layout="wide")
    st.title(settings.app_name)
    st.caption(
        "Phase 1 research prototype - Naive RAG baseline vs Optimized DCR pipeline, "
        "same LLM, measured comparison."
    )
    render_sidebar(settings)

    tab_overview, tab_gateway, tab_ingest, tab_rerank, tab_dspy, tab_compress, tab_naive, tab_dcr, tab_comparison, tab_dashboard, tab_config, tab_env = st.tabs(
        ["Overview", "Retrieval Gateway", "Ingestion Pipeline",
         "Re-ranking (Stage 8)", "Context Optimization (Stage 9)",
         "Compression & Tokens (Stages 10-11)", "Naive RAG (Stage 13)",
         "Optimized DCR (Stage 14)", "Comparison Engine (Stage 15)",
         "Scientific Dashboard (Stages 18-19)",
         "Configuration", "Environment"])
    with tab_overview:
        render_overview(settings)
    with tab_gateway:
        render_gateway(settings)
    with tab_ingest:
        render_ingestion(settings)
    with tab_rerank:
        render_reranking(settings)
    with tab_dspy:
        render_dspy_optimization(settings)
    with tab_compress:
        render_compression(settings)
    with tab_naive:
        render_naive_rag(settings)
    with tab_dcr:
        render_dcr_rag(settings)
    with tab_comparison:
        render_comparison(settings)
    with tab_dashboard:
        render_scientific_dashboard(settings)
    with tab_config:
        render_configuration(settings)
    with tab_env:
        render_environment(settings)


if __name__ == "__main__":
    main()


