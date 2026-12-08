"""Stage 17 — Experiment Storage (SQLite + JSONL).

Stores measured experimental runs, side-by-side pipeline comparisons,
token measurements, latencies, and RAGAS evaluation scores in an ACID SQLite database.

Research Rules Enforced:
1. Every delta and metric stored is an arithmetic subtraction of measured numbers; never fabricated.
2. Secret-free configuration snapshots are stored with each experiment for exact reproducibility.
3. Strict traceability: query, answers, raw contexts, and token measurements are fully recorded.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config.settings import Settings, get_settings
from pipelines.comparison import PipelineComparison


class ExperimentStore:
    """ACID SQLite store for recording and querying DCR vs Naive RAG experiments."""

    def __init__(self, db_path: Optional[Path] = None, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        if db_path is not None:
            self.db_path = Path(db_path)
        else:
            filename = self.settings.evaluation.sqlite_filename
            self.db_path = self.settings.paths.data_dir / filename

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _connection(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Create tables and indexes if they do not exist."""
        with self._connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    query TEXT NOT NULL,
                    
                    -- Context tokens (tiktoken)
                    naive_context_tokens INTEGER NOT NULL,
                    dcr_context_tokens INTEGER NOT NULL,
                    context_token_delta INTEGER NOT NULL,
                    context_token_reduction_pct REAL,

                    -- Prompt & Total tokens
                    naive_prompt_tokens INTEGER NOT NULL,
                    dcr_prompt_tokens INTEGER NOT NULL,
                    prompt_token_delta INTEGER NOT NULL,
                    prompt_token_reduction_pct REAL,
                    naive_total_tokens INTEGER NOT NULL,
                    dcr_total_tokens INTEGER NOT NULL,
                    total_token_delta INTEGER NOT NULL,
                    total_token_reduction_pct REAL,

                    -- Latencies (ms)
                    naive_latency_ms REAL NOT NULL,
                    dcr_latency_ms REAL NOT NULL,
                    latency_overhead_ms REAL NOT NULL,
                    naive_generation_latency_ms REAL NOT NULL,
                    dcr_generation_latency_ms REAL NOT NULL,

                    -- Text & Chunks
                    naive_answer TEXT NOT NULL,
                    dcr_answer TEXT NOT NULL,
                    naive_context TEXT,
                    dcr_context TEXT,
                    naive_chunks_count INTEGER NOT NULL,
                    dcr_chunks_count INTEGER NOT NULL,

                    -- Cost ($)
                    naive_cost_usd REAL,
                    dcr_cost_usd REAL,
                    cost_delta_usd REAL,

                    -- RAGAS Quality Metrics (Stage 16, nullable)
                    ragas_naive_faithfulness REAL,
                    ragas_dcr_faithfulness REAL,
                    ragas_naive_relevancy REAL,
                    ragas_dcr_relevancy REAL,

                    -- Reproducibility
                    config_json TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_experiments_query ON experiments(query)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_experiments_timestamp ON experiments(timestamp)")
            conn.commit()

    def save_comparison(
        self,
        comparison: PipelineComparison,
        ragas_scores: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Persist a side-by-side PipelineComparison record into SQLite."""
        now_iso = datetime.now(timezone.utc).isoformat()
        config_snapshot = self.settings.snapshot()
        config_json = json.dumps(config_snapshot, default=str)

        r_scores = ragas_scores or {}

        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO experiments (
                    timestamp, query,
                    naive_context_tokens, dcr_context_tokens, context_token_delta, context_token_reduction_pct,
                    naive_prompt_tokens, dcr_prompt_tokens, prompt_token_delta, prompt_token_reduction_pct,
                    naive_total_tokens, dcr_total_tokens, total_token_delta, total_token_reduction_pct,
                    naive_latency_ms, dcr_latency_ms, latency_overhead_ms,
                    naive_generation_latency_ms, dcr_generation_latency_ms,
                    naive_answer, dcr_answer, naive_context, dcr_context,
                    naive_chunks_count, dcr_chunks_count,
                    naive_cost_usd, dcr_cost_usd, cost_delta_usd,
                    ragas_naive_faithfulness, ragas_dcr_faithfulness,
                    ragas_naive_relevancy, ragas_dcr_relevancy,
                    config_json
                ) VALUES (
                    ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?,
                    ?, ?, ?, ?,
                    ?, ?,
                    ?, ?, ?,
                    ?, ?,
                    ?, ?,
                    ?
                )
                """,
                (
                    now_iso,
                    comparison.query,
                    comparison.naive_context_tokens,
                    comparison.dcr_context_tokens,
                    comparison.context_token_delta,
                    comparison.context_token_reduction_pct,
                    comparison.naive_prompt_tokens,
                    comparison.dcr_prompt_tokens,
                    comparison.prompt_token_delta,
                    comparison.prompt_token_reduction_pct,
                    comparison.naive_total_tokens,
                    comparison.dcr_total_tokens,
                    comparison.total_token_delta,
                    comparison.total_token_reduction_pct,
                    comparison.naive_latency_ms,
                    comparison.dcr_latency_ms,
                    comparison.latency_overhead_ms,
                    comparison.naive_generation_latency_ms,
                    comparison.dcr_generation_latency_ms,
                    comparison.naive_result.answer,
                    comparison.dcr_result.answer,
                    comparison.naive_result.context,
                    comparison.dcr_result.context,
                    comparison.naive_chunks_retrieved,
                    comparison.dcr_chunks_retrieved,
                    comparison.naive_cost_usd,
                    comparison.dcr_cost_usd,
                    comparison.cost_delta_usd,
                    r_scores.get("naive_faithfulness"),
                    r_scores.get("dcr_faithfulness"),
                    r_scores.get("naive_answer_relevance"),
                    r_scores.get("dcr_answer_relevance"),
                    config_json,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def list_experiments(self, limit: int = 100) -> List[Dict[str, Any]]:
        """List past experiments ordered newest first."""
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM experiments ORDER BY id DESC LIMIT ?",
                (limit,),
            )
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def get_experiment(self, exp_id: int) -> Optional[Dict[str, Any]]:
        """Fetch full details of a specific experiment."""
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def delete_experiment(self, exp_id: int) -> bool:
        """Delete an experiment by id."""
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM experiments WHERE id = ?", (exp_id,))
            conn.commit()
            return cursor.rowcount > 0

    def count(self) -> int:
        """Total number of stored experiments."""
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM experiments")
            return int(cursor.fetchone()[0])

    def aggregate_statistics(self) -> Dict[str, Any]:
        """Compute aggregate metrics across all stored experiments (Rule 4: neutral reporting)."""
        count = self.count()
        if count == 0:
            return {
                "count": 0,
                "avg_context_reduction_pct": 0.0,
                "avg_total_tokens_saved": 0.0,
                "avg_latency_overhead_ms": 0.0,
                "avg_generation_speedup_ms": 0.0,
            }

        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT 
                    COUNT(*),
                    AVG(context_token_reduction_pct),
                    AVG(total_token_delta),
                    AVG(latency_overhead_ms),
                    AVG(naive_generation_latency_ms - dcr_generation_latency_ms),
                    AVG(ragas_naive_faithfulness),
                    AVG(ragas_dcr_faithfulness),
                    AVG(ragas_naive_relevancy),
                    AVG(ragas_dcr_relevancy)
                FROM experiments
            """)
            row = cursor.fetchone()
            return {
                "count": row[0],
                "avg_context_reduction_pct": round(row[1] or 0.0, 2),
                "avg_total_tokens_saved": round(row[2] or 0.0, 1),
                "avg_latency_overhead_ms": round(row[3] or 0.0, 1),
                "avg_generation_speedup_ms": round(row[4] or 0.0, 1),
                "avg_ragas_naive_faithfulness": round(row[5], 3) if row[5] is not None else None,
                "avg_ragas_dcr_faithfulness": round(row[6], 3) if row[6] is not None else None,
                "avg_ragas_naive_relevancy": round(row[7], 3) if row[7] is not None else None,
                "avg_ragas_dcr_relevancy": round(row[8], 3) if row[8] is not None else None,
            }

    def update_ragas_scores(self, exp_id: int, scores: Dict[str, Any]) -> bool:
        """Update RAGAS scores for an existing experiment."""
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE experiments SET
                    ragas_naive_faithfulness = ?,
                    ragas_dcr_faithfulness = ?,
                    ragas_naive_relevancy = ?,
                    ragas_dcr_relevancy = ?
                WHERE id = ?
                """,
                (
                    scores.get("naive_faithfulness"),
                    scores.get("dcr_faithfulness"),
                    scores.get("naive_answer_relevance"),
                    scores.get("dcr_answer_relevance"),
                    exp_id,
                ),
            )
            conn.commit()
            return cursor.rowcount > 0

    def clear_all(self) -> int:
        """Clear all stored experiments."""
        with self._connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM experiments")
            conn.commit()
            return cursor.rowcount

    def export_jsonl(self) -> str:
        """Export all experiments as a JSONL string."""
        experiments = self.list_experiments(limit=10000)
        return "\n".join(json.dumps(exp, default=str) for exp in experiments)

    def export_csv(self) -> str:
        """Export experiments summary table as CSV string."""
        import csv
        import io

        experiments = self.list_experiments(limit=10000)
        if not experiments:
            return ""
        output = io.StringIO()
        fieldnames = [
            "id", "timestamp", "query",
            "naive_context_tokens", "dcr_context_tokens", "context_token_delta", "context_token_reduction_pct",
            "naive_prompt_tokens", "dcr_prompt_tokens", "prompt_token_delta", "prompt_token_reduction_pct",
            "naive_total_tokens", "dcr_total_tokens", "total_token_delta", "total_token_reduction_pct",
            "naive_latency_ms", "dcr_latency_ms", "latency_overhead_ms",
            "naive_generation_latency_ms", "dcr_generation_latency_ms",
            "naive_chunks_count", "dcr_chunks_count",
            "ragas_naive_faithfulness", "ragas_dcr_faithfulness",
            "ragas_naive_relevancy", "ragas_dcr_relevancy"
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        for exp in experiments:
            writer.writerow(exp)
        return output.getvalue()

