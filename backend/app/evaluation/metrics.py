"""RAGAS 0.4.4 metric factories for local and LLM-based evaluation."""

import os
from typing import Any

from dotenv import load_dotenv
from groq import Groq
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerCorrectness,
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    ExactMatch,
    Faithfulness,
    NoiseSensitivity,
    NonLLMStringSimilarity,
    RougeScore,
    SemanticSimilarity,
)

from backend.app.core.config import settings
from backend.app.evaluation.embeddings import get_evaluation_embeddings
from backend.app.services.llm_service import ENV_FILE


def create_ragas_evaluator_llm() -> Any:
    """Create the Groq-backed RAGAS evaluator.

    Construction is blocked unless RAGAS LLM metrics are explicitly enabled.
    No API request is made by constructing the client or metric objects.
    """

    if not settings.ragas_llm_metrics_enabled:
        raise RuntimeError(
            "RAGAS LLM metrics are disabled. Set "
            "RAGAS_LLM_METRICS_ENABLED=true to enable them."
        )

    load_dotenv(dotenv_path=ENV_FILE, override=False)
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is required for LLM-based RAGAS evaluation."
        )

    client = Groq(api_key=api_key)

    return llm_factory(
        model=settings.ragas_evaluator_model,
        provider=settings.ragas_evaluator_provider,
        client=client,
    )


def build_non_llm_metrics(
    embeddings: Any | None = None,
) -> dict[str, Any]:
    """Build local metrics without evaluator LLM requests.

    SemanticSimilarity uses the local Hugging Face embedding model.
    """

    active_embeddings = (
        embeddings
        if embeddings is not None
        else get_evaluation_embeddings()
    )

    return {
        "exact_match": ExactMatch(),
        "rouge_l": RougeScore(rouge_type="rougeL"),
        "string_similarity": NonLLMStringSimilarity(),
        "semantic_similarity": SemanticSimilarity(
            embeddings=active_embeddings,
        ),
    }


def build_llm_metrics(
    *,
    llm: Any | None = None,
    embeddings: Any | None = None,
) -> dict[str, Any]:
    """Build metrics that require an LLM evaluator.

    The setting is checked even when an LLM is injected, preventing
    accidental use of live evaluation metrics while disabled.
    """

    if not settings.ragas_llm_metrics_enabled:
        raise RuntimeError(
            "RAGAS LLM metrics are disabled. Set "
            "RAGAS_LLM_METRICS_ENABLED=true to enable them."
        )

    active_llm = (
        llm if llm is not None else create_ragas_evaluator_llm()
    )

    active_embeddings = (
        embeddings
        if embeddings is not None
        else get_evaluation_embeddings()
    )

    return {
        "faithfulness": Faithfulness(llm=active_llm),
        "answer_relevancy": AnswerRelevancy(
            llm=active_llm,
            embeddings=active_embeddings,
        ),
        "context_precision": ContextPrecisionWithReference(
            llm=active_llm,
        ),
        "context_recall": ContextRecall(llm=active_llm),
        "answer_correctness": AnswerCorrectness(
            llm=active_llm,
            embeddings=active_embeddings,
        ),
        "noise_sensitivity": NoiseSensitivity(llm=active_llm),
    }


def build_metric_suite(
    *,
    include_llm: bool = False,
    llm: Any | None = None,
    embeddings: Any | None = None,
) -> dict[str, Any]:
    """Build the requested evaluation metric suite."""

    metrics = build_non_llm_metrics(embeddings=embeddings)

    if include_llm:
        metrics.update(
            build_llm_metrics(
                llm=llm,
                embeddings=embeddings,
            )
        )

    return metrics


def serialize_metric_result(result: Any) -> dict[str, Any]:
    """Convert a RAGAS MetricResult into report-friendly values."""

    if not hasattr(result, "value"):
        raise TypeError("Expected a RAGAS MetricResult with a value.")

    return {
        "score": result.value,
        "reason": getattr(result, "reason", None),
    }
