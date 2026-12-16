
"""Compare current RAG evaluations against an approved baseline."""

from pathlib import Path
from typing import Any
import math

from backend.app.evaluation import baseline as baseline_module
from backend.app.evaluation.thresholds import (
    load_thresholds,
    validate_thresholds,
)


def _extract_results(report: dict[str, Any]) -> dict[str, Any]:
    """Support wrapped JSON reports and direct scoring results."""

    if not isinstance(report, dict):
        raise TypeError("Evaluation report must be a dictionary.")

    results = report.get("results", report)

    if not isinstance(results, dict):
        raise ValueError("Evaluation report must contain valid results.")

    return results


def _validate_current_case(case: Any, case_id: str) -> None:
    """Validate an individual security result."""

    if not isinstance(case, dict):
        raise ValueError(f"Invalid security case: {case_id}")

    required = (
        "id",
        "role",
        "passed",
        "retrieval_passed",
        "answer_passed",
    )

    for field in required:
        if field not in case:
            raise ValueError(
                f"Security case {case_id} is missing field: {field}"
            )

    for field in ("passed", "retrieval_passed", "answer_passed"):
        if not isinstance(case[field], bool):
            raise ValueError(
                f"Security case {case_id}: {field} must be boolean."
            )

    if not isinstance(case["role"], str) or not case["role"].strip():
        raise ValueError(f"Invalid role in security case: {case_id}")


def _compare_security(
    current_security: Any,
    baseline_security: dict[str, Any],
    policy: dict[str, Any],
) -> dict[str, Any]:
    """Compare current RBAC outcomes against baseline security cases."""

    if not isinstance(current_security, dict):
        return {
            "passed": False,
            "reason": "Current evaluation has no security results.",
            "failed_cases": [],
        }

    current_cases = current_security.get("cases")

    if not isinstance(current_cases, list):
        raise ValueError("Current security evaluation must contain cases.")

    current_by_id = {}

    for case in current_cases:
        if not isinstance(case, dict):
            raise ValueError("Each current security case must be an object.")

        case_id = case.get("id")

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Current security cases require valid IDs.")

        _validate_current_case(case, case_id)

        if case_id in current_by_id:
            raise ValueError(f"Duplicate current security case: {case_id}")

        current_by_id[case_id] = case

    baseline_cases = {
        case["id"]: case
        for case in baseline_security["cases"]
    }

    baseline_ids = set(baseline_cases)
    current_ids = set(current_by_id)

    missing_ids = sorted(baseline_ids - current_ids)
    unexpected_ids = sorted(current_ids - baseline_ids)

    require_same_cases = policy["require_same_cases"]
    require_all_pass = policy["require_all_pass"]

    role_mismatches = []
    failed_cases = []

    for case_id in sorted(baseline_ids & current_ids):
        baseline_case = baseline_cases[case_id]
        current_case = current_by_id[case_id]

        if baseline_case["role"] != current_case["role"]:
            role_mismatches.append(case_id)

    for case_id, case in sorted(current_by_id.items()):
        components_passed = (
            case["retrieval_passed"]
            and case["answer_passed"]
        )

        if not case["passed"] or not components_passed:
            failed_cases.append({
                "id": case_id,
                "role": case["role"],
                "retrieval_passed": case["retrieval_passed"],
                "answer_passed": case["answer_passed"],
                "passed": case["passed"],
            })

    declared_total = current_security.get("total_cases")
    declared_passed = current_security.get("passed_cases")
    declared_failed = current_security.get("failed_cases")
    declared_status = current_security.get("passed")

    actual_passed = len(current_cases) - len(failed_cases)

    summary_consistent = (
        declared_total == len(current_cases)
        and declared_passed == actual_passed
        and declared_failed == len(failed_cases)
        and isinstance(declared_status, bool)
        and declared_status == (len(failed_cases) == 0)
    )

    reasons = []

    if require_same_cases and (missing_ids or unexpected_ids):
        reasons.append("Security case IDs differ from the baseline.")

    if role_mismatches:
        reasons.append("Security case roles differ from the baseline.")

    if failed_cases:
        reasons.append("One or more RBAC security cases failed.")

    if require_all_pass and failed_cases:
        reasons.append("The security policy requires every case to pass.")

    if not summary_consistent:
        reasons.append("Security evaluation summary is inconsistent.")

    passed = (
        summary_consistent
        and not role_mismatches
        and not failed_cases
        and (
            not require_same_cases
            or (not missing_ids and not unexpected_ids)
        )
    )

    return {
        "passed": passed,
        "require_all_pass": require_all_pass,
        "require_same_cases": require_same_cases,
        "baseline_case_count": len(baseline_ids),
        "current_case_count": len(current_ids),
        "missing_case_ids": missing_ids,
        "unexpected_case_ids": unexpected_ids,
        "role_mismatches": role_mismatches,
        "failed_cases": failed_cases,
        "summary_consistent": summary_consistent,
        "reasons": reasons,
    }


def compare_evaluation_report(
    current_report: dict[str, Any],
    *,
    baseline_data: dict[str, Any] | None = None,
    baseline_path: str | Path | None = None,
    thresholds: dict[str, Any] | None = None,
    thresholds_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compare an evaluation report against an approved baseline.

    No generation, embeddings, or LLM API calls are performed here.
    """

    if baseline_data is not None and baseline_path is not None:
        raise ValueError(
            "Provide baseline_data or baseline_path, not both."
        )

    if thresholds is not None and thresholds_path is not None:
        raise ValueError(
            "Provide thresholds or thresholds_path, not both."
        )

    active_baseline = (
        baseline_data
        if baseline_data is not None
        else baseline_module.load_baseline(baseline_path)
    )

    baseline_module._validate_baseline(active_baseline)

    active_thresholds = (
        thresholds
        if thresholds is not None
        else load_thresholds(thresholds_path)
    )

    validate_thresholds(active_thresholds)

    current = _extract_results(current_report)

    dataset_name = current.get("dataset_name")
    baseline_dataset = active_baseline["dataset_name"]

    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError("Current report requires a dataset_name.")

    dataset_matches = dataset_name == baseline_dataset

    current_summary = current.get("summary")
    current_metric_names = current.get("metrics")

    if not isinstance(current_summary, dict):
        raise ValueError("Current report requires a summary dictionary.")

    if not isinstance(current_metric_names, list):
        raise ValueError("Current report requires a metrics list.")

    if not current_metric_names:
        raise ValueError("Current report must contain metrics.")

    if (
        any(
            not isinstance(name, str) or not name.strip()
            for name in current_metric_names
        )
        or len(set(current_metric_names)) != len(current_metric_names)
    ):
        raise ValueError("Current report contains invalid or duplicate metrics.")

    if set(current_metric_names) != set(current_summary):
        raise ValueError(
            "Current metric names do not match the metric summary."
        )

    baseline_metrics = active_baseline["metrics"]
    baseline_names = set(baseline_metrics)
    current_names = set(current_metric_names)

    metric_results = []
    metric_passed = True

    # Compare every metric recorded in the approved baseline.
    for metric_name in sorted(baseline_names):
        baseline_metric = baseline_metrics[metric_name]
        current_metric = current_summary.get(metric_name)

        if current_metric is None:
            metric_results.append({
                "metric": metric_name,
                "status": "missing",
                "passed": False,
                "reason": "Metric is missing from the current evaluation.",
            })
            metric_passed = False
            continue

        score = current_metric.get("mean_score")
        successful = current_metric.get("successful")
        failed = current_metric.get("failed")
        total = current_metric.get("total")

        valid_score = (
            isinstance(score, (int, float))
            and not isinstance(score, bool)
            and math.isfinite(score)
            and 0 <= score <= 1
        )

        valid_coverage = (
            isinstance(successful, int)
            and not isinstance(successful, bool)
            and isinstance(failed, int)
            and not isinstance(failed, bool)
            and isinstance(total, int)
            and not isinstance(total, bool)
            and total > 0
            and successful == total
            and failed == 0
        )

        if not valid_score or not valid_coverage:
            metric_results.append({
                "metric": metric_name,
                "status": "incomplete",
                "passed": False,
                "reason": "Current metric score or evaluation coverage is invalid.",
            })
            metric_passed = False
            continue

        rule = active_thresholds["metrics"].get(
            metric_name,
            active_thresholds["default"],
        )

        baseline_score = baseline_metric["mean_score"]
        delta = round(float(score) - baseline_score, 6)

        if rule["direction"] == "higher_is_better":
            degradation = max(0.0, -delta)
        else:
            degradation = max(0.0, delta)

        degradation = round(degradation, 6)
        allowed = rule["max_allowed_degradation"]

        passed = degradation <= allowed

        metric_results.append({
            "metric": metric_name,
            "status": "passed" if passed else "regression",
            "direction": rule["direction"],
            "baseline_score": baseline_score,
            "current_score": round(float(score), 6),
            "delta": delta,
            "degradation": degradation,
            "max_allowed_degradation": allowed,
            "passed": passed,
        })

        if not passed:
            metric_passed = False

    # Metrics without an approved baseline need explicit approval.
    unbaselined_metrics = sorted(current_names - baseline_names)

    for metric_name in unbaselined_metrics:
        metric_results.append({
            "metric": metric_name,
            "status": "unbaselined",
            "passed": False,
            "reason": "Metric has no approved baseline.",
        })

    if unbaselined_metrics:
        metric_passed = False

    security_result = _compare_security(
        current.get("security_evaluation"),
        active_baseline["security"],
        active_thresholds["security"],
    )

    overall_passed = (
        dataset_matches
        and metric_passed
        and security_result["passed"]
    )

    passed_metrics = sum(
        result["passed"] for result in metric_results
    )

    return {
        "comparison_version": 1,
        "dataset_name": dataset_name,
        "baseline_dataset_name": baseline_dataset,
        "dataset_matches": dataset_matches,
        "overall_passed": overall_passed,
        "status": "passed" if overall_passed else "regression",
        "summary": {
            "total_metrics": len(metric_results),
            "passed_metrics": passed_metrics,
            "failed_metrics": len(metric_results) - passed_metrics,
        },
        "metrics": metric_results,
        "security": security_result,
    }
