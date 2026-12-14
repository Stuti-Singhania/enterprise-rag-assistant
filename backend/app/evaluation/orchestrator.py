"""Orchestrate RAGAS generation, security evaluation and reporting."""

from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from backend.app.core.config import settings
from backend.app.evaluation.runner import run_generation
from backend.app.evaluation.scoring import score_generated_cases
from backend.app.evaluation.security import run_security_evaluation
from backend.app.evaluation.reporting import write_evaluation_report


async def run_evaluation_pipeline(
    *,
    include_llm: bool = False,
    generation_llm: BaseChatModel | None = None,
    dataset_path: str | Path | None = None,
    max_cases: int | None = None,
    output_directory: str | Path | None = None,
    report_name: str | None = None,
    metric_suite: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run generation, RBAC security evaluation, scoring and reporting.

    Live answer generation and LLM-based judging are independently
    controlled by their application settings.
    """

    if not settings.ragas_generation_enabled:
        raise RuntimeError(
            "RAGAS generation is disabled. Set "
            "RAGAS_GENERATION_ENABLED=true to enable the pipeline."
        )

    if include_llm and not settings.ragas_llm_metrics_enabled:
        raise RuntimeError(
            "RAGAS LLM metrics are disabled. Set "
            "RAGAS_LLM_METRICS_ENABLED=true to enable them."
        )

    generation_result = run_generation(
        llm=generation_llm,
        dataset_path=dataset_path,
        max_cases=max_cases,
    )

    security_result = run_security_evaluation(
        llm=generation_llm,
        dataset_path=dataset_path,
    )

    scoring_result = await score_generated_cases(
        generation_result,
        include_llm=include_llm,
        metric_suite=metric_suite,
    )

    report_result = {
        **scoring_result,
        "security_evaluation": security_result,
    }

    report_paths = write_evaluation_report(
        report_result,
        output_directory=output_directory,
        report_name=report_name,
    )

    return {
        "generation": {
            "dataset_name": generation_result["dataset_name"],
            "generation_model": generation_result["generation_model"],
            "generated_cases": generation_result["generated_cases"],
        },
        "security_evaluation": security_result,
        "scoring": scoring_result,
        "reports": report_paths,
    }
