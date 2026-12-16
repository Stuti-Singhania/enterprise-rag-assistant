
"""Manage approved evaluation baselines for regression testing."""

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BASELINE_PATH = PROJECT_ROOT / "evals" / "baseline.json"
BASELINE_SCHEMA_VERSION = 1


def _extract_results(report: dict[str, Any]) -> dict[str, Any]:
    """Support both wrapped report JSON and direct scoring results."""

    if not isinstance(report, dict):
        raise TypeError("Evaluation report must be a dictionary.")

    results = report.get("results", report)

    if not isinstance(results, dict):
        raise ValueError("Evaluation report must contain valid results.")

    return results


def _validate_baseline(baseline: dict[str, Any]) -> None:
    """Validate the structure and values of a saved baseline."""

    if not isinstance(baseline, dict):
        raise TypeError("Baseline must be a dictionary.")

    if baseline.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueError("Unsupported baseline schema version.")

    if not isinstance(baseline.get("dataset_name"), str):
        raise ValueError("Baseline requires a dataset_name.")

    metrics = baseline.get("metrics")

    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("Baseline must contain metric scores.")

    for metric_name, metric in metrics.items():
        if not isinstance(metric, dict):
            raise ValueError(f"Invalid baseline metric: {metric_name}")

        score = metric.get("mean_score")
        successful = metric.get("successful")
        total = metric.get("total")
        failed = metric.get("failed")

        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError(f"Invalid baseline score: {metric_name}")

        if (
            not isinstance(successful, int)
            or isinstance(successful, bool)
            or not isinstance(total, int)
            or isinstance(total, bool)
            or not isinstance(failed, int)
            or isinstance(failed, bool)
            or successful <= 0
            or successful != total
            or failed != 0
        ):
            raise ValueError(
                f"Invalid baseline metric coverage: {metric_name}"
            )

    security = baseline.get("security")

    if not isinstance(security, dict) or security.get("passed") is not True:
        raise ValueError("Baseline security evaluation must pass.")

    security_cases = security.get("cases")

    if not isinstance(security_cases, list) or not security_cases:
        raise ValueError("Baseline must contain security cases.")

    total_cases = security.get("total_cases")

    if (
        not isinstance(total_cases, int)
        or isinstance(total_cases, bool)
        or total_cases != len(security_cases)
    ):
        raise ValueError("Invalid baseline security case count.")

    case_ids = set()

    for case in security_cases:
        if not isinstance(case, dict):
            raise ValueError("Invalid baseline security case.")

        case_id = case.get("id")

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Security cases require a valid ID.")

        if case_id in case_ids:
            raise ValueError(f"Duplicate baseline security case: {case_id}")

        case_ids.add(case_id)

        if (
            case.get("passed") is not True
            or case.get("retrieval_passed") is not True
            or case.get("answer_passed") is not True
        ):
            raise ValueError(
                f"Baseline security case did not pass: {case_id}"
            )


def build_baseline(
    report: dict[str, Any],
    *,
    source_report: str | None = None,
) -> dict[str, Any]:
    """Build a baseline from a complete and successful evaluation report."""

    results = _extract_results(report)

    dataset_name = results.get("dataset_name")

    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError("Evaluation report requires a dataset_name.")

    metric_names = results.get("metrics")
    summary = results.get("summary")

    if not isinstance(metric_names, list) or not metric_names:
        raise ValueError("Evaluation report must contain metrics.")

    if not isinstance(summary, dict):
        raise ValueError("Evaluation report must contain a metric summary.")

    if set(metric_names) != set(summary):
        raise ValueError(
            "Evaluation metric names do not match the metric summary."
        )

    baseline_metrics = {}

    for metric_name in metric_names:
        if not isinstance(metric_name, str) or not metric_name.strip():
            raise ValueError("Metric names must be non-empty strings.")

        metric = summary[metric_name]

        if not isinstance(metric, dict):
            raise ValueError(f"Invalid metric summary: {metric_name}")

        score = metric.get("mean_score")
        successful = metric.get("successful")
        failed = metric.get("failed")
        total = metric.get("total")

        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError(
                f"Metric {metric_name} has no valid mean score."
            )

        if (
            not isinstance(successful, int)
            or isinstance(successful, bool)
            or not isinstance(failed, int)
            or isinstance(failed, bool)
            or not isinstance(total, int)
            or isinstance(total, bool)
            or total <= 0
            or successful != total
            or failed != 0
        ):
            raise ValueError(
                f"Metric {metric_name} has incomplete evaluation coverage."
            )

        baseline_metrics[metric_name] = {
            "mean_score": round(float(score), 6),
            "successful": successful,
            "total": total,
            "failed": failed,
        }

    security = results.get("security_evaluation")

    if not isinstance(security, dict):
        raise ValueError(
            "A successful RBAC security evaluation is required."
        )

    security_cases = security.get("cases")

    if (
        security.get("passed") is not True
        or not isinstance(security_cases, list)
        or not security_cases
        or security.get("total_cases") != len(security_cases)
        or security.get("failed_cases") != 0
        or security.get("passed_cases") != len(security_cases)
        or security.get("dataset_name") != dataset_name
    ):
        raise ValueError(
            "Cannot establish a baseline from failed security evaluation."
        )

    baseline_security_cases = []

    for case in security_cases:
        if not isinstance(case, dict):
            raise ValueError("Invalid security evaluation case.")

        case_id = case.get("id")
        role = case.get("role")

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Security evaluation case requires an ID.")

        if not isinstance(role, str) or not role.strip():
            raise ValueError(
                f"Security evaluation case {case_id} requires a role."
            )

        if (
            case.get("passed") is not True
            or case.get("retrieval_passed") is not True
            or case.get("answer_passed") is not True
        ):
            raise ValueError(
                f"Security evaluation failed for case {case_id}."
            )

        baseline_security_cases.append({
            "id": case_id,
            "role": role,
            "passed": True,
            "retrieval_passed": True,
            "answer_passed": True,
        })

    baseline = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_name,
        "evaluation_type": results.get("evaluation_type"),
        "generation_model": results.get("generation_model"),
        "source_report": (
            Path(source_report).name if source_report else None
        ),
        "metrics": baseline_metrics,
        "security": {
            "passed": True,
            "total_cases": len(baseline_security_cases),
            "cases": baseline_security_cases,
        },
    }

    _validate_baseline(baseline)

    return baseline


def write_baseline(
    baseline: dict[str, Any],
    *,
    baseline_path: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Save a validated baseline without accidental replacement."""

    _validate_baseline(baseline)

    path = Path(baseline_path or DEFAULT_BASELINE_PATH).expanduser()

    path.parent.mkdir(parents=True, exist_ok=True)

    serialized = json.dumps(
        baseline,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"

    mode = "w" if overwrite else "x"

    with path.open(mode, encoding="utf-8") as file:
        file.write(serialized)

    return path


def load_baseline(
    baseline_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load and validate an existing evaluation baseline."""

    path = Path(baseline_path or DEFAULT_BASELINE_PATH).expanduser()

    if not path.is_file():
        raise FileNotFoundError(f"Evaluation baseline not found: {path}")

    try:
        baseline = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid baseline JSON: {exc}") from exc

    _validate_baseline(baseline)

    return baseline


def create_baseline_from_report(
    report_path: str | Path,
    *,
    baseline_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create and save an approved baseline from an evaluation report."""

    report_file = Path(report_path).expanduser()

    if not report_file.is_file():
        raise FileNotFoundError(
            f"Evaluation report not found: {report_file}"
        )

    try:
        report = json.loads(report_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid evaluation report JSON: {exc}") from exc

    baseline = build_baseline(
        report,
        source_report=report_file.name,
    )

    write_baseline(
        baseline,
        baseline_path=baseline_path,
        overwrite=overwrite,
    )

    return baseline