
"""Tests for regression comparison report exports."""

import csv
import json

import pytest

from backend.app.evaluation.regression_reporting import (
    write_regression_report,
)


def sample_comparison():
    return {
        "comparison_version": 1,
        "dataset_name": "enterprise_rag_synthetic_v1",
        "baseline_dataset_name": "enterprise_rag_synthetic_v1",
        "dataset_matches": True,
        "overall_passed": False,
        "status": "regression",
        "summary": {
            "total_metrics": 2,
            "passed_metrics": 1,
            "failed_metrics": 1,
        },
        "metrics": [
            {
                "metric": "exact_match",
                "status": "passed",
                "direction": "higher_is_better",
                "baseline_score": 0.95,
                "current_score": 0.94,
                "delta": -0.01,
                "degradation": 0.01,
                "max_allowed_degradation": 0.02,
                "passed": True,
            },
            {
                "metric": "rouge_l",
                "status": "regression",
                "direction": "higher_is_better",
                "baseline_score": 0.88,
                "current_score": 0.80,
                "delta": -0.08,
                "degradation": 0.08,
                "max_allowed_degradation": 0.05,
                "passed": False,
            },
        ],
        "security": {
            "passed": False,
            "require_all_pass": True,
            "require_same_cases": True,
            "baseline_case_count": 3,
            "current_case_count": 3,
            "missing_case_ids": [],
            "unexpected_case_ids": [],
            "role_mismatches": [],
            "failed_cases": [
                {
                    "id": "RBAC-002",
                    "role": "Finance",
                    "retrieval_passed": False,
                    "answer_passed": True,
                    "passed": False,
                }
            ],
            "summary_consistent": True,
            "reasons": [
                "One or more RBAC security cases failed."
            ],
        },
    }


def test_regression_report_creates_json_and_csv(tmp_path):
    result = sample_comparison()

    paths = write_regression_report(
        result,
        output_directory=tmp_path,
        report_name="regression_test",
    )

    json_path = tmp_path / "regression_test.json"
    csv_path = tmp_path / "regression_test.csv"

    assert paths["json_path"] == str(json_path)
    assert paths["csv_path"] == str(csv_path)
    assert json_path.is_file()
    assert csv_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))

    assert payload["comparison"]["overall_passed"] is False
    assert payload["comparison"]["status"] == "regression"

    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    metric_rows = [
        row for row in rows if row["record_type"] == "metric"
    ]

    assert len(metric_rows) == 2

    rouge_row = next(
        row for row in metric_rows if row["metric"] == "rouge_l"
    )

    assert rouge_row["metric_status"] == "regression"
    assert rouge_row["metric_passed"] == "False"
    assert rouge_row["degradation"] == "0.08"


def test_regression_report_includes_security_failures(tmp_path):
    paths = write_regression_report(
        sample_comparison(),
        output_directory=tmp_path,
        report_name="security_regression",
    )

    with open(paths["csv_path"], encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    summary = next(
        row for row in rows
        if row["record_type"] == "security_summary"
    )

    assert summary["security_status"] == "regression"
    assert summary["security_passed"] == "False"

    failed_case = next(
        row for row in rows
        if row["record_type"] == "security_case"
    )

    assert failed_case["case_id"] == "RBAC-002"
    assert failed_case["role"] == "Finance"
    assert failed_case["retrieval_passed"] == "False"
    assert failed_case["answer_passed"] == "True"
    assert failed_case["security_passed"] == "False"


def test_regression_report_does_not_export_document_content(tmp_path):
    result = sample_comparison()

    paths = write_regression_report(
        result,
        output_directory=tmp_path,
        report_name="privacy_test",
    )

    csv_content = (
        tmp_path / "privacy_test.csv"
    ).read_text(encoding="utf-8")

    json_content = (
        tmp_path / "privacy_test.json"
    ).read_text(encoding="utf-8")

    for forbidden_field in (
        "retrieved_contexts",
        "generated_answer",
        "response",
        "reference_contexts",
    ):
        assert forbidden_field not in csv_content
        assert forbidden_field not in json_content


def test_regression_report_rejects_inconsistent_status(tmp_path):
    result = sample_comparison()
    result["status"] = "passed"

    with pytest.raises(ValueError, match="status does not match"):
        write_regression_report(
            result,
            output_directory=tmp_path,
            report_name="invalid_status",
        )

    assert not (tmp_path / "invalid_status.json").exists()


def test_regression_report_prevents_accidental_overwrite(tmp_path):
    result = sample_comparison()

    write_regression_report(
        result,
        output_directory=tmp_path,
        report_name="existing_report",
    )

    with pytest.raises(FileExistsError):
        write_regression_report(
            result,
            output_directory=tmp_path,
            report_name="existing_report",
        )
