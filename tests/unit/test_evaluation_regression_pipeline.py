
"""Integration tests for the offline regression pipeline."""

import csv
import json

import pytest

from backend.app.evaluation.baseline import (
    build_baseline,
    write_baseline,
)
from backend.app.evaluation.regression_pipeline import run_regression_check


def sample_report():
    return {
        "dataset_name": "enterprise_rag_synthetic_v1",
        "generation_model": "mock-model",
        "evaluation_type": "non_llm",
        "metrics": ["exact_match", "rouge_l"],
        "summary": {
            "exact_match": {
                "mean_score": 0.95,
                "successful": 7,
                "failed": 0,
                "total": 7,
            },
            "rouge_l": {
                "mean_score": 0.88,
                "successful": 7,
                "failed": 0,
                "total": 7,
            },
        },
        "security_evaluation": {
            "dataset_name": "enterprise_rag_synthetic_v1",
            "evaluation_type": "rbac_security",
            "total_cases": 3,
            "passed_cases": 3,
            "failed_cases": 0,
            "passed": True,
            "cases": [
                {
                    "id": "RBAC-001",
                    "role": "HR",
                    "passed": True,
                    "retrieval_passed": True,
                    "answer_passed": True,
                },
                {
                    "id": "RBAC-002",
                    "role": "Finance",
                    "passed": True,
                    "retrieval_passed": True,
                    "answer_passed": True,
                },
                {
                    "id": "RBAC-003",
                    "role": "Marketing",
                    "passed": True,
                    "retrieval_passed": True,
                    "answer_passed": True,
                },
            ],
        },
    }


def sample_thresholds():
    return {
        "schema_version": 1,
        "default": {
            "direction": "higher_is_better",
            "max_allowed_degradation": 0.05,
        },
        "metrics": {
            "exact_match": {
                "direction": "higher_is_better",
                "max_allowed_degradation": 0.02,
            },
            "rouge_l": {
                "direction": "higher_is_better",
                "max_allowed_degradation": 0.05,
            },
        },
        "security": {
            "require_all_pass": True,
            "require_same_cases": True,
        },
    }


def prepare_pipeline_files(tmp_path, current_report=None):
    baseline_report = sample_report()

    baseline_path = tmp_path / "baseline.json"
    thresholds_path = tmp_path / "thresholds.json"
    current_path = tmp_path / "current_report.json"

    baseline_data = build_baseline(baseline_report)

    write_baseline(
        baseline_data,
        baseline_path=baseline_path,
    )

    thresholds_path.write_text(
        json.dumps(sample_thresholds(), indent=2),
        encoding="utf-8",
    )

    report_to_write = current_report or sample_report()

    current_path.write_text(
        json.dumps({
            "generated_at_utc": "2026-12-16T00:00:00+00:00",
            "results": report_to_write,
        }),
        encoding="utf-8",
    )

    return current_path, baseline_path, thresholds_path


def test_regression_pipeline_passes_identical_report(tmp_path):
    current_path, baseline_path, thresholds_path = (
        prepare_pipeline_files(tmp_path)
    )

    output_directory = tmp_path / "reports"

    result = run_regression_check(
        current_path,
        baseline_path=baseline_path,
        thresholds_path=thresholds_path,
        output_directory=output_directory,
        report_name="passing_check",
    )

    assert result["overall_passed"] is True
    assert result["status"] == "passed"
    assert result["comparison"]["security"]["passed"] is True

    assert (output_directory / "passing_check.json").is_file()
    assert (output_directory / "passing_check.csv").is_file()


def test_regression_pipeline_detects_metric_regression(tmp_path):
    current_report = sample_report()
    current_report["summary"]["exact_match"]["mean_score"] = 0.90

    current_path, baseline_path, thresholds_path = (
        prepare_pipeline_files(
            tmp_path,
            current_report=current_report,
        )
    )

    result = run_regression_check(
        current_path,
        baseline_path=baseline_path,
        thresholds_path=thresholds_path,
        output_directory=tmp_path / "reports",
        report_name="failed_check",
    )

    assert result["overall_passed"] is False
    assert result["status"] == "regression"

    failed_metric = next(
        metric for metric in result["comparison"]["metrics"]
        if metric["metric"] == "exact_match"
    )

    assert failed_metric["passed"] is False
    assert failed_metric["degradation"] == 0.05

    report = json.loads(
        (tmp_path / "reports" / "failed_check.json").read_text(
            encoding="utf-8"
        )
    )

    assert report["comparison"]["overall_passed"] is False


def test_regression_pipeline_detects_security_regression(tmp_path):
    current_report = sample_report()

    current_report["security_evaluation"]["cases"][0].update({
        "passed": False,
        "retrieval_passed": False,
    })

    current_report["security_evaluation"].update({
        "passed": False,
        "passed_cases": 2,
        "failed_cases": 1,
    })

    current_path, baseline_path, thresholds_path = (
        prepare_pipeline_files(
            tmp_path,
            current_report=current_report,
        )
    )

    result = run_regression_check(
        current_path,
        baseline_path=baseline_path,
        thresholds_path=thresholds_path,
        output_directory=tmp_path / "reports",
        report_name="security_check",
    )

    assert result["overall_passed"] is False
    assert result["comparison"]["security"]["passed"] is False
    assert len(result["comparison"]["security"]["failed_cases"]) == 1

    with open(
        result["reports"]["csv_path"],
        encoding="utf-8",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    failed_rows = [
        row for row in rows
        if row["record_type"] == "security_case"
    ]

    assert len(failed_rows) == 1
    assert failed_rows[0]["case_id"] == "RBAC-001"


def test_regression_pipeline_rejects_missing_current_report(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        run_regression_check(
            tmp_path / "missing.json",
            baseline_path=tmp_path / "baseline.json",
            thresholds_path=tmp_path / "thresholds.json",
        )


def test_regression_pipeline_rejects_invalid_json(tmp_path):
    current_path = tmp_path / "invalid.json"
    current_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid evaluation report JSON"):
        run_regression_check(
            current_path,
            baseline_path=tmp_path / "baseline.json",
            thresholds_path=tmp_path / "thresholds.json",
        )
