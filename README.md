# DCR — Dynamic Context Compression and Re-ranking Engine for Efficient RAG

Phase 1 research prototype (final-year B.Tech CSE project).

DCR compares two RAG pipelines that share the **same LLM, same decoding settings and
same system prompt**, so that the only experimental variable is how retrieved context
is processed:

- **Naive RAG (baseline)** — retrieve → top-k → concatenate → LLM → answer
- **Optimized DCR** — retrieval gateway → ChromaDB cache → hybrid retrieval (BM25 + dense)
  → ColBERT re-ranking → DSPy context structuring → query-aware compression →
  token budgeting → LLM → answer

## Research integrity rules

This repository enforces the following rules in code, not just in documentation:

1. No number is displayed unless it was produced by an actual execution.
2. Unmeasured or unconfigured values are reported as **N/A**, never as `0`.
3. Every reported value is labelled as *measured*, *estimated*, *configured* or *N/A*.
4. The dashboard reports trade-offs; it never declares a winner.
5. The knowledge cache is a cache of retrieved documents, not a claim of universal knowledge.

## Status

Stage 1 of 22 complete: environment, project structure, centralised configuration,
dashboard skeleton. Retrieval, re-ranking, compression, LLM calls and evaluation are
not implemented yet.

## Setup (Windows, VS Code)

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

PowerShell uses `.\.venv\Scripts\Activate.ps1` instead of `.venv\Scripts\activate`.

Do **not** install `requirements-research.txt` yet — those packages (RAGatouille,
DSPy, RAGAS) are introduced at Stages 8, 9 and 16 respectively.

Run the tests:

```bat
python -m pytest -q
```

## Layout

```
config/             centralised settings, read from environment / .env
retrieval_gateway/  external knowledge acquisition (Wikimedia, web/API)   [Stage 2]
ingestion/          cleaning, chunking, metadata                          [Stage 3]
vector_store/       persistent ChromaDB knowledge cache                   [Stage 4]
retrieval/          BM25, dense, hybrid retrieval                         [Stages 5-7]
reranking/          RAGatouille + ColBERT                                 [Stage 8]
optimization/       DSPy, dynamic compression, token budget               [Stages 9-11]
llm/                shared LLM client, prompts, usage extraction          [Stage 12]
pipelines/          naive_rag, dcr_rag, comparison                        [Stages 13-15]
evaluation/         RAGAS evaluator, metrics, dataset                     [Stage 16]
storage/            experiment store (SQLite/JSONL)                       [Stage 17]
tests/              unit and integration tests
utils/              shared helpers (timing, masking, formatting)
data/               local artefacts (git-ignored): chroma, experiments, cache
```

## Configuration

All experimental parameters live in `config/settings.py` and are overridable through
`.env`. A secret-free `settings.snapshot()` is stored alongside every experiment so runs
are reproducible. API keys are read from the environment only and are never written to
logs, snapshots or experiment records.

## Limitations (Phase 1)

- Knowledge coverage is limited to what the retrieval gateway fetched for a given query.
- Results are from a single machine, single model configuration; they are not claims
  about RAG systems in general.
- Cost figures are estimates derived from configured pricing and measured token usage.
