"""Run RAGAS metrics against generated enterprise RAG answers."""

from typing import Any

from backend.app.core.config import settings
from backend.app.evaluation.metrics import (
    build_metric_suite,
    serialize_metric_result,
)


# Each metric receives only the arguments required by its RAGAS API.
METRIC_INPUT_FIELDS = {
    "exact_match": ("reference", "response"),
    "rouge_l": ("reference", "response"),
    "string_similarity": ("reference", "response"),
    "semantic_similarity": ("reference", "response"),
    "faithfulness": (
        "user_input",
        "response",
        "retrieved_contexts",
    ),
    "answer_relevancy": ("user_input", "response"),
    "context_precision": (
        "user_input",
        "reference",
        "retrieved_contexts",
    ),
    "context_recall": (
        "user_input",
        "retrieved_contexts",
        "reference",
    ),
    "answer_correctness": (
        "user_input",
        "response",
        "reference",
    ),
    "noise_sensitivity": (
        "user_input",
        "response",
        "reference",
        "retrieved_contexts",
    ),
}


async def score_generated_cases(
    generation_result: dict[str, Any],
    *,
    include_llm: bool = False,
    metric_suite: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score generated answers using RAGAS metrics sequentially.

    Args:
        generation_result: Output returned by run_generation().
        include_llm: Whether to include Groq-backed evaluator metrics.
        metric_suite: Optional metric overrides for deterministic tests.

    Returns:
        Per-case metric scores and aggregate metric summaries.
    """

    if not isinstance(generation_result, dict):
        raise TypeError("generation_result must be a dictionary.")

    cases = generation_result.get("cases")

    if not isinstance(cases, list) or not cases:
        raise ValueError(
            "generation_result must contain a non-empty cases list."
        )

    if include_llm and not settings.ragas_llm_metrics_enabled:
        raise RuntimeError(
            "RAGAS LLM metrics are disabled. Set "
            "RAGAS_LLM_METRICS_ENABLED=true to enable them."
        )

    active_metrics = (
        metric_suite
        if metric_suite is not None
        else build_metric_suite(include_llm=include_llm)
    )

    if not active_metrics:
        raise ValueError("At least one evaluation metric is required.")

    unknown_metrics = set(active_metrics) - set(METRIC_INPUT_FIELDS)

    if unknown_metrics:
        raise ValueError(
            f"Unsupported evaluation metrics: {sorted(unknown_metrics)}"
        )

    case_results = []

    # Sequential execution avoids sending a burst of evaluator requests.
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Each generated case must be a dictionary.")

        required_fields = (
            "id",
            "user_input",
            "response",
            "reference",
            "retrieved_contexts",
        )

        for field in required_fields:
            if field not in case:
                raise ValueError(
                    f"Generated case is missing required field: {field}"
                )

        if not isinstance(case["retrieved_contexts"], list):
            raise ValueError(
                f"retrieved_contexts must be a list in case {case['id']}."
            )

        case_scores = {}

        for metric_name, metric in active_metrics.items():
            arguments = {
                field: case[field]
                for field in METRIC_INPUT_FIELDS[metric_name]
            }

            try:
                result = await metric.ascore(**arguments)
                case_scores[metric_name] = serialize_metric_result(result)
            except Exception as exc:
                # Preserve the rest of the evaluation if one metric fails.
                case_scores[metric_name] = {
                    "score": None,
                    "reason": None,
                    "error": {
                        "type": type(exc).__name__,
                        "message": str(exc),
                    },
                }

        case_results.append({
            "id": case["id"],
            "role": case.get("role"),
            "user_input": case["user_input"],
            "response": case["response"],
            "reference": case["reference"],
            "reference_contexts": case.get("reference_contexts", []),
            "retrieved_contexts": list(case["retrieved_contexts"]),
            "expected_source": case.get("expected_source"),
            "sources": case.get("sources", []),
            "retrieved_chunks": case.get(
                "retrieved_chunks",
                len(case["retrieved_contexts"]),
            ),
            "metrics": case_scores,
        })

    # Calculate per-metric means using successful numeric scores only.
    summary = {}

    for metric_name in active_metrics:
        successful_scores = [
            result["metrics"][metric_name]["score"]
            for result in case_results
            if isinstance(
                result["metrics"][metric_name]["score"],
                (int, float),
            )
            and not isinstance(
                result["metrics"][metric_name]["score"],
                bool,
            )
        ]

        failed_count = len(case_results) - len(successful_scores)

        summary[metric_name] = {
            "mean_score": (
                round(
                    sum(successful_scores) / len(successful_scores),
                    4,
                )
                if successful_scores
                else None
            ),
            "successful": len(successful_scores),
            "failed": failed_count,
            "total": len(case_results),
        }

    return {
        "dataset_name": generation_result.get("dataset_name"),
        "generation_model": generation_result.get("generation_model"),
        "evaluation_type": (
            "hybrid" if include_llm else "non_llm"
        ),
        "evaluated_cases": len(case_results),
        "metrics": list(active_metrics.keys()),
        "summary": summary,
        "cases": case_results,
    }
