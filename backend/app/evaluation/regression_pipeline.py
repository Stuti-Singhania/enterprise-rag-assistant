
"""Run offline regression comparisons and export their reports."""

import json
from pathlib import Path
from typing import Any

from backend.app.evaluation.regression import compare_evaluation_report
from backend.app.evaluation.regression_reporting import (
    write_regression_report,
)


def run_regression_check(
    current_report_path: str | Path,
    *,
    baseline_path: str | Path | None = None,
    thresholds_path: str | Path | None = None,
    output_directory: str | Path | None = None,
    report_name: str | None = None,
) -> dict[str, Any]:
    """Compare a saved evaluation report with an approved baseline.

    This workflow performs no answer generation, document retrieval,
    embedding computation, or LLM API calls.

    A regression produces a report with overall_passed=False.
    Invalid inputs raise an exception instead of producing a report.
    """

    current_path = Path(current_report_path).expanduser()

    if not current_path.is_file():
        raise FileNotFoundError(
            f"Current evaluation report not found: {current_path}"
        )

    try:
        current_report = json.loads(
            current_path.read_text(encoding="utf-8")
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid evaluation report JSON: {exc}"
        ) from exc

    if not isinstance(current_report, dict):
        raise ValueError(
            "Current evaluation report must contain a JSON object."
        )

    comparison = compare_evaluation_report(
        current_report,
        baseline_path=baseline_path,
        thresholds_path=thresholds_path,
    )

    report_paths = write_regression_report(
        comparison,
        output_directory=output_directory,
        report_name=report_name,
    )

    return {
        "overall_passed": comparison["overall_passed"],
        "status": comparison["status"],
        "comparison": comparison,
        "reports": report_paths,
    }
