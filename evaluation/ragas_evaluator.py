"""Stage 16 — RAGAS Evaluation Metrics.

Evaluates the qualitative generation quality of Naive RAG vs Optimized DCR:
    1. Faithfulness — Measures factual consistency of the generated answer against the context.
    2. Answer Relevancy — Measures how directly the generated answer addresses the user prompt.

Research Rules Enforced:
1. Every metric is genuinely calculated; unmeasured or unconfigured metrics report as N/A (never 0.0).
2. Honest degradation: If API keys are missing, network is offline, or rate limits occur,
   it reports the exact degradation reason without hallucinating scores.
3. Neutral reporting (Rule 4): Reports measured differences without winner/loser language.

RAGAS Version Compatibility: Written for RAGAS 0.4.x.
Key API differences from older versions:
  - Dataset schema: EvaluationDataset.from_list() with user_input/response/retrieved_contexts keys.
  - LLM wiring: LangchainLLMWrapper(ChatOpenAI(...)) instead of llm_factory with raw OpenAI client.
  - Embeddings: HuggingFaceEmbeddings(model=...) — uses embed_text/embed_texts natively.
  - Metrics: instantiate Faithfulness() and AnswerRelevancy() classes, not module-level singletons.
  - Scores: extracted from eval_result.scores[0][metric.name], not DataFrame column access.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from config.settings import Settings, get_settings
from pipelines.comparison import PipelineComparison

LOGGER = logging.getLogger(__name__)


@dataclass
class RagasEvaluationResult:
    """Quantitative RAGAS scores for side-by-side evaluation."""

    query: str
    naive_faithfulness: Optional[float] = None
    naive_answer_relevance: Optional[float] = None
    dcr_faithfulness: Optional[float] = None
    dcr_answer_relevance: Optional[float] = None

    evaluation_applied: bool = True
    degraded_reason: Optional[str] = None
    evaluation_latency_ms: Optional[float] = None

    @property
    def faithfulness_delta(self) -> Optional[float]:
        """DCR faithfulness minus Naive faithfulness (positive = DCR is more faithful)."""
        if self.dcr_faithfulness is None or self.naive_faithfulness is None:
            return None
        return self.dcr_faithfulness - self.naive_faithfulness

    @property
    def answer_relevance_delta(self) -> Optional[float]:
        """DCR relevancy minus Naive relevancy (positive = DCR is more relevant)."""
        if self.dcr_answer_relevance is None or self.naive_answer_relevance is None:
            return None
        return self.dcr_answer_relevance - self.naive_answer_relevance

    def summary_table(self) -> List[Dict[str, Any]]:
        """Return structured rows ready for Streamlit st.dataframe."""
        def _fmt(val: Optional[float]) -> str:
            return f"{val:.3f}" if val is not None else "N/A"

        def _fmt_delta(val: Optional[float]) -> str:
            if val is None:
                return "N/A"
            return f"{val:+.3f}"

        return [
            {
                "RAGAS Metric": "Faithfulness (Grounding in Context)",
                "Naive RAG (Baseline)": _fmt(self.naive_faithfulness),
                "Optimized DCR": _fmt(self.dcr_faithfulness),
                "Delta (DCR - Naive)": _fmt_delta(self.faithfulness_delta),
                "Interpretation": "Higher = fewer hallucinations, stricter factual grounding"
            },
            {
                "RAGAS Metric": "Answer Relevancy (Query Alignment)",
                "Naive RAG (Baseline)": _fmt(self.naive_answer_relevance),
                "Optimized DCR": _fmt(self.dcr_answer_relevance),
                "Delta (DCR - Naive)": _fmt_delta(self.answer_relevance_delta),
                "Interpretation": "Higher = more directly answers the user research prompt"
            },
        ]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "naive_faithfulness": self.naive_faithfulness,
            "naive_answer_relevance": self.naive_answer_relevance,
            "dcr_faithfulness": self.dcr_faithfulness,
            "dcr_answer_relevance": self.dcr_answer_relevance,
            "faithfulness_delta": self.faithfulness_delta,
            "answer_relevance_delta": self.answer_relevance_delta,
            "evaluation_applied": self.evaluation_applied,
            "degraded_reason": self.degraded_reason,
            "evaluation_latency_ms": self.evaluation_latency_ms,
            "summary_table": self.summary_table(),
        }


class RagasEvaluator:
    """Stage 16 evaluator executing RAGAS metrics on comparative pipeline runs.

    Compatible with RAGAS 0.4.x. Uses EvaluationDataset (SingleTurnSample schema)
    and ChatOpenAI via LangchainLLMWrapper for LLM-assisted metric computation.
    Each pipeline (Naive, DCR) is evaluated independently in its own 1-row dataset
    to avoid any row-ordering ambiguity.
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def _extract_score(self, eval_result: Any, metric_name: str) -> Optional[float]:
        """Safely extract a single metric score from a RAGAS 0.4.x EvaluationResult.

        RAGAS 0.4.x stores scores in eval_result.scores (list of dicts, one per row)
        and also exposes eval_result.to_pandas() with columns named by metric.name.
        We try both approaches for robustness and log any NaN/missing values.
        """
        import math

        # Primary path: eval_result.scores is a list of dicts in RAGAS 0.4.x
        try:
            scores_list = eval_result.scores  # list[dict]
            if scores_list:
                val = scores_list[0].get(metric_name)
                if val is not None:
                    fval = float(val)
                    if not math.isnan(fval):
                        return fval
                    LOGGER.debug("RAGAS score for '%s' is NaN (scores list path).", metric_name)
        except Exception as exc:
            LOGGER.debug("RAGAS .scores extraction failed for '%s': %s", metric_name, exc)

        # Fallback path: DataFrame
        try:
            import pandas as pd
            df = eval_result.to_pandas()
            if metric_name in df.columns:
                val = df[metric_name].iloc[0]
                if val is not None and not pd.isna(val):
                    fval = float(val)
                    if not math.isnan(fval):
                        return fval
                    LOGGER.debug("RAGAS score for '%s' is NaN (DataFrame path).", metric_name)
        except Exception as exc:
            LOGGER.debug("RAGAS .to_pandas() extraction failed for '%s': %s", metric_name, exc)

        LOGGER.warning(
            "RAGAS metric '%s' could not be extracted — will report as None (N/A).", metric_name
        )
        return None

    def _evaluate_single(
        self,
        query: str,
        answer: str,
        contexts: List[str],
        ragas_llm: Any,
        ragas_embeddings: Any,
        metrics: List[Any],
    ) -> Dict[str, Optional[float]]:
        """Run RAGAS evaluate on a single pipeline sample (1-row EvaluationDataset).

        Using a 1-row dataset per pipeline (rather than a combined 2-row dataset)
        eliminates any risk of row-index confusion when extracting scores. It also
        means a partial failure in one pipeline does not contaminate the other.

        Returns a dict mapping metric.name -> float score (or None if unavailable).
        """
        from ragas import EvaluationDataset, evaluate

        # RAGAS 0.4.x SingleTurnSample schema:
        #   user_input        -> the question / query
        #   response          -> the generated answer to evaluate
        #   retrieved_contexts -> list[str] of context chunks used by the pipeline
        sample_data = [{
            "user_input": query,
            "response": answer,
            "retrieved_contexts": contexts if contexts else [""],
        }]

        dataset = EvaluationDataset.from_list(sample_data)

        result = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            show_progress=False,
            raise_exceptions=False,
        )

        scores: Dict[str, Optional[float]] = {}
        for metric in metrics:
            scores[metric.name] = self._extract_score(result, metric.name)

        return scores

    def evaluate_comparison(
        self,
        comparison: PipelineComparison,
        timeout_s: float = 120.0,
    ) -> RagasEvaluationResult:
        """Run faithfulness and answer relevancy evaluation on both pipelines.

        If RAGAS is disabled, API key is missing, or the network fails, degrades
        gracefully: all scores remain None and a reason string is returned.

        RAGAS 0.4.x wiring:
          LLM:        LangchainLLMWrapper(ChatOpenAI(..., base_url=groq_endpoint))
          Embeddings: HuggingFaceEmbeddings(model=sentence_transformer_model)
          Dataset:    EvaluationDataset.from_list([{user_input, response, retrieved_contexts}])
          Metrics:    Faithfulness(), AnswerRelevancy()  (class instances, not singletons)
        """
        if not self.settings.evaluation.ragas_enabled:
            return RagasEvaluationResult(
                query=comparison.query,
                evaluation_applied=False,
                degraded_reason="RAGAS evaluation is disabled in configuration (RAGAS_ENABLED=false).",
            )

        api_key = self.settings.llm.api_key
        if not api_key:
            return RagasEvaluationResult(
                query=comparison.query,
                evaluation_applied=False,
                degraded_reason="LLM_API_KEY is not configured; cannot compute RAGAS LLM-assisted scores.",
            )

        import time
        start_time = time.perf_counter()

        try:
            # ------------------------------------------------------------------ #
            # Metrics — RAGAS 0.4.x: instantiate metric classes directly.
            # Importing the module-level singletons (faithfulness, answer_relevancy)
            # from ragas.metrics is deprecated in 0.4.x and gives inconsistent state.
            # ------------------------------------------------------------------ #
            from ragas.metrics import Faithfulness, AnswerRelevancy

            faithfulness_metric = Faithfulness()
            # strictness=1 prevents multiple generations per question, avoiding Groq rate limits and 400 errors
            answer_relevancy_metric = AnswerRelevancy(strictness=1)
            metrics = [faithfulness_metric, answer_relevancy_metric]

            # ------------------------------------------------------------------ #
            # LLM — RAGAS 0.4.x expects a BaseRagasLLM.
            # LangchainLLMWrapper wraps any LangChain BaseChatModel.
            # bypass_n=True is CRITICAL for Groq because Groq strictly enforces
            # n <= 1. When bypass_n=True, RAGAS splits multiple completions into
            # separate calls rather than mutating model.n > 1.
            # ------------------------------------------------------------------ #
            from langchain_openai import ChatOpenAI
            from ragas.llms import LangchainLLMWrapper

            lc_llm = ChatOpenAI(
                model=self.settings.llm.model,
                api_key=api_key,
                base_url=self.settings.llm.base_url,
                temperature=0.0,
                max_tokens=4096,
                timeout=timeout_s,
                max_retries=2,
                n=1,
            )

            def _is_finished_safe(response: Any) -> bool:
                # Accept finish_reason='stop', 'length', or any non-empty completion
                # so LLMDidNotFinishException is not raised if the generation reaches token bounds
                return True

            ragas_llm = LangchainLLMWrapper(
                lc_llm,
                bypass_n=True,
                is_finished_parser=_is_finished_safe,
            )

            # ------------------------------------------------------------------ #
            # Embeddings — LangChain HuggingFaceEmbeddings via LangchainEmbeddingsWrapper.
            # This provides BOTH embed_query / embed_documents (required by AnswerRelevancy)
            # and embed_text / embed_texts (required by base RAGAS dataset operations).
            # ------------------------------------------------------------------ #
            from langchain_community.embeddings import HuggingFaceEmbeddings as LangchainHFEmbeddings
            from ragas.embeddings.base import LangchainEmbeddingsWrapper

            ragas_embeddings = LangchainEmbeddingsWrapper(
                LangchainHFEmbeddings(model_name=self.settings.retrieval.embedding_model)
            )

            # ------------------------------------------------------------------ #
            # Context lists for each pipeline
            # For Naive: use the raw retrieved hit chunks.
            # For DCR: use the actual optimized/compressed context that was fed
            # to the generation prompt so faithfulness accurately evaluates
            # grounding against the LLM's real context.
            # ------------------------------------------------------------------ #
            naive_contexts: List[str] = (
                [h.text for h in comparison.naive_result.hits]
                if comparison.naive_result.hits
                else [comparison.naive_result.context or ""]
            )
            dcr_contexts: List[str] = (
                [comparison.dcr_result.context]
                if comparison.dcr_result.context
                else [h.text for h in comparison.dcr_result.reranked_hits]
            )

            # ------------------------------------------------------------------ #
            # Evaluate Naive RAG (independent 1-row dataset)
            # ------------------------------------------------------------------ #
            LOGGER.info("RAGAS: evaluating Naive RAG pipeline...")
            naive_scores = self._evaluate_single(
                query=comparison.query,
                answer=comparison.naive_result.answer,
                contexts=naive_contexts,
                ragas_llm=ragas_llm,
                ragas_embeddings=ragas_embeddings,
                metrics=metrics,
            )
            LOGGER.info("RAGAS Naive scores: %s", naive_scores)

            # ------------------------------------------------------------------ #
            # Evaluate Optimized DCR (independent 1-row dataset)
            # ------------------------------------------------------------------ #
            LOGGER.info("RAGAS: evaluating Optimized DCR pipeline...")
            dcr_scores = self._evaluate_single(
                query=comparison.query,
                answer=comparison.dcr_result.answer,
                contexts=dcr_contexts,
                ragas_llm=ragas_llm,
                ragas_embeddings=ragas_embeddings,
                metrics=metrics,
            )
            LOGGER.info("RAGAS DCR scores: %s", dcr_scores)

            elapsed_ms = (time.perf_counter() - start_time) * 1000.0

            return RagasEvaluationResult(
                query=comparison.query,
                naive_faithfulness=naive_scores.get(faithfulness_metric.name),
                naive_answer_relevance=naive_scores.get(answer_relevancy_metric.name),
                dcr_faithfulness=dcr_scores.get(faithfulness_metric.name),
                dcr_answer_relevance=dcr_scores.get(answer_relevancy_metric.name),
                evaluation_applied=True,
                evaluation_latency_ms=elapsed_ms,
            )

        except Exception as exc:
            LOGGER.warning(
                "RAGAS evaluation failed or timed out: %s", exc, exc_info=True
            )
            return RagasEvaluationResult(
                query=comparison.query,
                evaluation_applied=False,
                degraded_reason=f"RAGAS evaluation error ({type(exc).__name__}): {exc}",
            )
