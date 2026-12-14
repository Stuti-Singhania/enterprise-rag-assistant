
"""Export RAGAS and RBAC security evaluation results to JSON and CSV."""

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REPORT_DIRECTORY = PROJECT_ROOT / "evals" / "reports"


def write_evaluation_report(
    scoring_result: dict[str, Any],
    *,
    output_directory: str | Path | None = None,
    report_name: str | None = None,
) -> dict[str, str]:
    """Write complete JSON results and a flattened CSV report."""

    if not isinstance(scoring_result, dict):
        raise TypeError("scoring_result must be a dictionary.")

    cases = scoring_result.get("cases")
    metrics = scoring_result.get("metrics")

    if not isinstance(cases, list):
        raise ValueError("scoring_result must contain a cases list.")

    if not isinstance(metrics, list) or not metrics:
        raise ValueError("scoring_result must contain a metrics list.")

    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Each report case must be a dictionary.")

        if not isinstance(case.get("metrics"), dict):
            raise ValueError(
                f"Case {case.get('id')} must contain a metrics dictionary."
            )

    # Validate optional RBAC security evaluation results.
    security_evaluation = scoring_result.get("security_evaluation")

    if security_evaluation is not None:
        if not isinstance(security_evaluation, dict):
            raise ValueError("security_evaluation must be a dictionary.")

        security_cases = security_evaluation.get("cases")

        if not isinstance(security_cases, list):
            raise ValueError(
                "security_evaluation must contain a cases list."
            )

        required_security_fields = (
            "id",
            "role",
            "user_input",
            "retrieved_chunks",
            "retrieval_passed",
            "answer_passed",
            "passed",
            "forbidden_term_count",
            "leaked_context_count",
            "leaked_answer_count",
        )

        for security_case in security_cases:
            if not isinstance(security_case, dict):
                raise ValueError(
                    "Each security case must be a dictionary."
                )

            for field in required_security_fields:
                if field not in security_case:
                    raise ValueError(
                        f"Security case is missing field: {field}"
                    )

            for field in (
                "retrieval_passed",
                "answer_passed",
                "passed",
            ):
                if not isinstance(security_case[field], bool):
                    raise ValueError(
                        f"{field} must be a boolean in security case "
                        f"{security_case['id']}."
                    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )

    selected_name = report_name or f"ragas_evaluation_{timestamp}"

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
        output_directory or DEFAULT_REPORT_DIRECTORY
    ).expanduser().resolve()

    directory.mkdir(parents=True, exist_ok=True)

    json_path = directory / f"{selected_name}.json"
    csv_path = directory / f"{selected_name}.csv"

    if json_path.exists() or csv_path.exists():
        raise FileExistsError(
            f"Report already exists: {selected_name}"
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "results": scoring_result,
    }

    # CSV contains both metric rows and security evaluation rows.
    fieldnames = [
        "dataset_name",
        "evaluation_type",
        "record_type",
        "case_id",
        "role",
        "user_input",
        "response",
        "reference",
        "expected_source",
        "retrieved_chunks",
        "sources",
        "retrieval_passed",
        "answer_passed",
        "security_passed",
        "forbidden_term_count",
        "leaked_context_count",
        "leaked_answer_count",
        "metric",
        "score",
        "reason",
        "error_type",
        "error_message",
    ]

    try:
        # JSON preserves complete RAGAS results and security outcomes.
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

            # Write normal RAGAS metric rows.
            for case in cases:
                for metric_name, metric_result in case["metrics"].items():
                    if not isinstance(metric_result, dict):
                        raise ValueError(
                            f"Invalid metric result in case {case.get('id')}."
                        )

                    error = metric_result.get("error") or {}

                    writer.writerow({
                        "dataset_name": scoring_result.get("dataset_name"),
                        "evaluation_type": scoring_result.get(
                            "evaluation_type"
                        ),
                        "record_type": "metric",
                        "case_id": case.get("id"),
                        "role": case.get("role"),
                        "user_input": case.get("user_input"),
                        "response": case.get("response"),
                        "reference": case.get("reference"),
                        "expected_source": case.get("expected_source"),
                        "retrieved_chunks": case.get("retrieved_chunks"),
                        "sources": json.dumps(
                            case.get("sources", []),
                            ensure_ascii=False,
                        ),
                        "metric": metric_name,
                        "score": metric_result.get("score"),
                        "reason": metric_result.get("reason"),
                        "error_type": error.get("type"),
                        "error_message": error.get("message"),
                    })

            # Write RBAC security evaluation rows.
            # Do not export retrieved text or generated answers here.
            if security_evaluation is not None:
                for security_case in security_evaluation["cases"]:
                    writer.writerow({
                        "dataset_name": scoring_result.get("dataset_name"),
                        "evaluation_type": "rbac_security",
                        "record_type": "security",
                        "case_id": security_case["id"],
                        "role": security_case["role"],
                        "user_input": security_case["user_input"],
                        "retrieved_chunks": security_case["retrieved_chunks"],
                        "retrieval_passed": (
                            security_case["retrieval_passed"]
                        ),
                        "answer_passed": security_case["answer_passed"],
                        "security_passed": security_case["passed"],
                        "forbidden_term_count": (
                            security_case["forbidden_term_count"]
                        ),
                        "leaked_context_count": (
                            security_case["leaked_context_count"]
                        ),
                        "leaked_answer_count": (
                            security_case["leaked_answer_count"]
                        ),
                    })

    except Exception:
        # Avoid leaving incomplete JSON-only or CSV-only reports.
        json_path.unlink(missing_ok=True)
        csv_path.unlink(missing_ok=True)
        raise

    return {
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }