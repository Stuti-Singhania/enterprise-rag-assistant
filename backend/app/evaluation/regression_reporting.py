
"""Export evaluation regression comparison results to JSON and CSV."""

import csv
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REGRESSION_REPORT_DIRECTORY = (
    PROJECT_ROOT / "evals" / "regression_reports"
)


def _validate_result(result: dict[str, Any]) -> None:
    """Validate a regression comparison result before exporting."""

    if not isinstance(result, dict):
        raise TypeError("comparison_result must be a dictionary.")

    required = (
        "dataset_name",
        "baseline_dataset_name",
        "overall_passed",
        "status",
        "summary",
        "metrics",
        "security",
    )

    for field in required:
        if field not in result:
            raise ValueError(
                f"Regression result is missing field: {field}"
            )

    if not isinstance(result["overall_passed"], bool):
        raise ValueError("overall_passed must be a boolean.")

    expected_status = (
        "passed" if result["overall_passed"] else "regression"
    )

    if result["status"] != expected_status:
        raise ValueError("Regression status does not match overall_passed.")

    if not isinstance(result["summary"], dict):
        raise ValueError("Regression summary must be a dictionary.")

    if not isinstance(result["metrics"], list):
        raise ValueError("Regression metrics must be a list.")

    for metric in result["metrics"]:
        if not isinstance(metric, dict):
            raise ValueError("Each regression metric must be a dictionary.")

        if not isinstance(metric.get("metric"), str):
            raise ValueError("Each regression metric requires a name.")

        if not isinstance(metric.get("passed"), bool):
            raise ValueError(
                "Each regression metric requires a boolean passed value."
            )

        for field in (
            "baseline_score",
            "current_score",
            "delta",
            "degradation",
            "max_allowed_degradation",
        ):
            value = metric.get(field)

            if value is not None and (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"Invalid {field} in metric {metric['metric']}."
                )

    security = result["security"]

    if not isinstance(security, dict):
        raise ValueError("Regression security result must be a dictionary.")

    if not isinstance(security.get("passed"), bool):
        raise ValueError("Security passed value must be a boolean.")

    if not isinstance(security.get("failed_cases"), list):
        raise ValueError("Security failed_cases must be a list.")

    for field in (
        "missing_case_ids",
        "unexpected_case_ids",
        "role_mismatches",
        "reasons",
    ):
        if field not in security or not isinstance(security[field], list):
            raise ValueError(f"Security {field} must be a list.")

    for case in security["failed_cases"]:
        if not isinstance(case, dict):
            raise ValueError("Each failed security case must be a dictionary.")

        for field in ("id", "role", "passed"):
            if field not in case:
                raise ValueError(
                    f"Failed security case is missing field: {field}"
                )


def write_regression_report(
    comparison_result: dict[str, Any],
    *,
    output_directory: str | Path | None = None,
    report_name: str | None = None,
) -> dict[str, str]:
    """Write a JSON and CSV regression comparison report.

    Reports contain metric scores and security outcomes only.
    Generated answers and retrieved document contents are excluded.
    """

    _validate_result(comparison_result)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    selected_name = report_name or f"regression_{timestamp}"

    if (
        not isinstance(selected_name, str)
        or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
            selected_name,
        )
    ):
        raise ValueError(
            "report_name must contain only letters, numbers, "
            "underscores, and hyphens."
        )

    directory = Path(
        output_directory or DEFAULT_REGRESSION_REPORT_DIRECTORY
    ).expanduser().resolve()

    directory.mkdir(parents=True, exist_ok=True)

    json_path = directory / f"{selected_name}.json"
    csv_path = directory / f"{selected_name}.csv"

    if json_path.exists() or csv_path.exists():
        raise FileExistsError(
            f"Regression report already exists: {selected_name}"
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "comparison": comparison_result,
    }

    fieldnames = [
        "record_type",
        "dataset_name",
        "baseline_dataset_name",
        "overall_status",
        "metric",
        "metric_status",
        "direction",
        "baseline_score",
        "current_score",
        "delta",
        "degradation",
        "max_allowed_degradation",
        "metric_passed",
        "security_status",
        "case_id",
        "role",
        "retrieval_passed",
        "answer_passed",
        "security_passed",
        "details",
    ]

    common = {
        "dataset_name": comparison_result["dataset_name"],
        "baseline_dataset_name": comparison_result["baseline_dataset_name"],
        "overall_status": comparison_result["status"],
    }

    try:
        with json_path.open("x", encoding="utf-8") as file:
            json.dump(
                payload,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            file.write("\n")

        with csv_path.open(
            "x",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()

            # Write one row for each metric comparison.
            for metric in comparison_result["metrics"]:
                writer.writerow({
                    **common,
                    "record_type": "metric",
                    "metric": metric["metric"],
                    "metric_status": metric.get("status"),
                    "direction": metric.get("direction"),
                    "baseline_score": metric.get("baseline_score"),
                    "current_score": metric.get("current_score"),
                    "delta": metric.get("delta"),
                    "degradation": metric.get("degradation"),
                    "max_allowed_degradation": metric.get(
                        "max_allowed_degradation"
                    ),
                    "metric_passed": metric["passed"],
                    "details": metric.get("reason", ""),
                })

            # Write the overall security comparison.
            security = comparison_result["security"]

            writer.writerow({
                **common,
                "record_type": "security_summary",
                "security_status": (
                    "passed" if security["passed"] else "regression"
                ),
                "security_passed": security["passed"],
                "details": json.dumps(
                    {
                        "baseline_case_count": security.get(
                            "baseline_case_count"
                        ),
                        "current_case_count": security.get(
                            "current_case_count"
                        ),
                        "missing_case_ids": security["missing_case_ids"],
                        "unexpected_case_ids": security[
                            "unexpected_case_ids"
                        ],
                        "role_mismatches": security["role_mismatches"],
                        "reasons": security["reasons"],
                    },
                    ensure_ascii=False,
                ),
            })

            # Write individual failed RBAC security cases.
            for case in security["failed_cases"]:
                writer.writerow({
                    **common,
                    "record_type": "security_case",
                    "security_status": "regression",
                    "case_id": case["id"],
                    "role": case["role"],
                    "retrieval_passed": case.get("retrieval_passed"),
                    "answer_passed": case.get("answer_passed"),
                    "security_passed": case["passed"],
                })

            # Record missing, unexpected, and role-mismatched cases.
            for case_id in security["missing_case_ids"]:
                writer.writerow({
                    **common,
                    "record_type": "security_case_set",
                    "security_status": "regression",
                    "case_id": case_id,
                    "details": "Missing security case.",
                })

            for case_id in security["unexpected_case_ids"]:
                writer.writerow({
                    **common,
                    "record_type": "security_case_set",
                    "security_status": "regression",
                    "case_id": case_id,
                    "details": "Unexpected security case.",
                })

            for case_id in security["role_mismatches"]:
                writer.writerow({
                    **common,
                    "record_type": "security_role",
                    "security_status": "regression",
                    "case_id": case_id,
                    "details": "Security role differs from baseline.",
                })

    except Exception:
        json_path.unlink(missing_ok=True)
        csv_path.unlink(missing_ok=True)
        raise

    return {
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }
