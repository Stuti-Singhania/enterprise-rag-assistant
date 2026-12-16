
"""Tests for evaluation baseline management."""

import json

import pytest

from backend.app.evaluation import baseline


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
            "passed": True,
            "total_cases": 3,
            "passed_cases": 3,
            "failed_cases": 0,
            "cases": [
                {
                    "id": "RBAC-001",
                    "role": "HR",
                    "retrieval_passed": True,
                    "answer_passed": True,
                    "passed": True,
                },
                {
                    "id": "RBAC-002",
                    "role": "Finance",
                    "retrieval_passed": True,
                    "answer_passed": True,
                    "passed": True,
                },
                {
                    "id": "RBAC-003",
                    "role": "Marketing",
                    "retrieval_passed": True,
                    "answer_passed": True,
                    "passed": True,
                },
            ],
        },
    }


def test_build_baseline_from_successful_report():
    result = baseline.build_baseline(sample_report())

    assert result["schema_version"] == 1
    assert result["dataset_name"] == "enterprise_rag_synthetic_v1"
    assert result["generation_model"] == "mock-model"

    assert result["metrics"]["exact_match"]["mean_score"] == 0.95
    assert result["metrics"]["rouge_l"]["mean_score"] == 0.88

    assert result["security"]["passed"] is True
    assert result["security"]["total_cases"] == 3

    assert len(result["security"]["cases"]) == 3


def test_baseline_does_not_store_generated_answers_or_contexts():
    report = sample_report()

    report["cases"] = [
        {
            "response": "Synthetic generated answer.",
            "retrieved_contexts": ["Synthetic private context."],
        }
    ]

    result = baseline.build_baseline(report)

    serialized = json.dumps(result)

    assert "Synthetic generated answer." not in serialized
    assert "Synthetic private context." not in serialized


def test_build_baseline_rejects_failed_metric():
    report = sample_report()

    report["summary"]["exact_match"]["successful"] = 6
    report["summary"]["exact_match"]["failed"] = 1

    with pytest.raises(ValueError, match="incomplete evaluation coverage"):
        baseline.build_baseline(report)


def test_build_baseline_rejects_failed_security_evaluation():
    report = sample_report()

    report["security_evaluation"]["passed"] = False
    report["security_evaluation"]["failed_cases"] = 1
    report["security_evaluation"]["cases"][0]["passed"] = False

    with pytest.raises(ValueError, match="failed security evaluation"):
        baseline.build_baseline(report)


def test_write_and_load_baseline(tmp_path):
    baseline_data = baseline.build_baseline(sample_report())
    baseline_path = tmp_path / "baseline.json"

    written_path = baseline.write_baseline(
        baseline_data,
        baseline_path=baseline_path,
    )

    loaded = baseline.load_baseline(baseline_path)

    assert written_path == baseline_path
    assert loaded == baseline_data
    assert baseline_path.is_file()


def test_write_baseline_prevents_accidental_overwrite(tmp_path):
    baseline_data = baseline.build_baseline(sample_report())
    baseline_path = tmp_path / "baseline.json"

    baseline.write_baseline(
        baseline_data,
        baseline_path=baseline_path,
    )

    with pytest.raises(FileExistsError):
        baseline.write_baseline(
            baseline_data,
            baseline_path=baseline_path,
        )


def test_write_baseline_allows_explicit_overwrite(tmp_path):
    baseline_data = baseline.build_baseline(sample_report())
    baseline_path = tmp_path / "baseline.json"

    baseline.write_baseline(
        baseline_data,
        baseline_path=baseline_path,
    )

    written_path = baseline.write_baseline(
        baseline_data,
        baseline_path=baseline_path,
        overwrite=True,
    )

    assert written_path == baseline_path
    assert baseline.load_baseline(baseline_path) == baseline_data


def test_create_baseline_from_report_file(tmp_path):
    report_path = tmp_path / "evaluation_report.json"
    baseline_path = tmp_path / "baseline.json"

    report_path.write_text(
        json.dumps({
            "generated_at_utc": "2026-12-16T00:00:00+00:00",
            "results": sample_report(),
        }),
        encoding="utf-8",
    )

    result = baseline.create_baseline_from_report(
        report_path,
        baseline_path=baseline_path,
    )

    assert result["source_report"] == "evaluation_report.json"
    assert baseline.load_baseline(baseline_path) == result


def test_load_baseline_rejects_invalid_json(tmp_path):
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid baseline JSON"):
        baseline.load_baseline(baseline_path)
