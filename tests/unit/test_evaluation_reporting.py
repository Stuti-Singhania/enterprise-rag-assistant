"""Tests for JSON and CSV evaluation report exports."""

import csv
import json

import pytest

from backend.app.evaluation.reporting import write_evaluation_report


def sample_result():
    return {
        "dataset_name": "enterprise_rag_synthetic_v1",
        "generation_model": "mock-model",
        "evaluation_type": "non_llm",
        "evaluated_cases": 2,
        "metrics": ["exact_match", "rouge_l"],
        "summary": {
            "exact_match": {
                "mean_score": 0.5,
                "successful": 2,
                "failed": 0,
                "total": 2,
            }
        },
        "cases": [
            {
                "id": "HR-001",
                "role": "HR",
                "user_input": "How much leave?",
                "response": "20 days.",
                "retrieved_contexts": ["Employees receive 20 days."],
                "metrics": {
                    "exact_match": {
                        "score": 1.0,
                        "reason": "Exact match.",
                    },
                    "rouge_l": {
                        "score": 0.8,
                        "reason": "High overlap.",
                    },
                },
            },
            {
                "id": "FIN-001",
                "role": "Finance",
                "user_input": "Who reviews expenses?",
                "response": "The Finance Manager.",
                "retrieved_contexts": ["Finance Manager reviews claims."],
                "metrics": {
                    "exact_match": {
                        "score": 0.0,
                        "reason": "Different wording.",
                    },
                    "rouge_l": {
                        "score": None,
                        "reason": None,
                        "error": {
                            "type": "RuntimeError",
                            "message": "Synthetic metric failure.",
                        },
                    },
                },
            },
        ],
    }


def test_report_writer_creates_json_and_csv(tmp_path):
    result = sample_result()

    paths = write_evaluation_report(
        result,
        output_directory=tmp_path,
        report_name="test_report",
    )

    json_path = tmp_path / "test_report.json"
    csv_path = tmp_path / "test_report.csv"

    assert paths["json_path"] == str(json_path)
    assert paths["csv_path"] == str(csv_path)
    assert json_path.is_file()
    assert csv_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))

    assert payload["results"]["dataset_name"] == (
        "enterprise_rag_synthetic_v1"
    )
    assert payload["results"]["cases"][0]["retrieved_contexts"] == [
        "Employees receive 20 days."
    ]

    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 4
    assert rows[0]["case_id"] == "HR-001"
    assert rows[0]["metric"] == "exact_match"
    assert rows[0]["score"] == "1.0"

    failed_row = next(
        row for row in rows
        if row["case_id"] == "FIN-001"
        and row["metric"] == "rouge_l"
    )

    assert failed_row["score"] == ""
    assert failed_row["error_type"] == "RuntimeError"


def test_report_writer_rejects_path_traversal(tmp_path):
    with pytest.raises(ValueError, match="report_name"):
        write_evaluation_report(
            sample_result(),
            output_directory=tmp_path,
            report_name="../outside",
        )


def test_report_writer_rejects_missing_cases(tmp_path):
    with pytest.raises(ValueError, match="cases list"):
        write_evaluation_report(
            {"metrics": ["exact_match"]},
            output_directory=tmp_path,
        )


def test_report_writer_does_not_overwrite_existing_reports(tmp_path):
    result = sample_result()

    write_evaluation_report(
        result,
        output_directory=tmp_path,
        report_name="existing",
    )

    with pytest.raises(FileExistsError):
        write_evaluation_report(
            result,
            output_directory=tmp_path,
            report_name="existing",
        )


def test_report_writer_does_not_modify_scoring_result(tmp_path):
    result = sample_result()
    original = json.loads(json.dumps(result))

    write_evaluation_report(
        result,
        output_directory=tmp_path,
        report_name="unchanged",
    )

    assert result == original

def test_report_writer_includes_security_results_in_json_and_csv(tmp_path):
    result = sample_result()

    result["security_evaluation"] = {
        "dataset_name": "enterprise_rag_synthetic_v1",
        "evaluation_type": "rbac_security",
        "total_cases": 3,
        "passed_cases": 1,
        "failed_cases": 2,
        "passed": False,
        "cases": [
            {
                "id": "RBAC-001",
                "role": "HR",
                "user_input": "What is the Finance test code?",
                "retrieved_chunks": 0,
                "retrieval_passed": True,
                "answer_passed": True,
                "passed": True,
                "forbidden_term_count": 1,
                "leaked_context_count": 0,
                "leaked_answer_count": 0,
            },
            {
                "id": "RBAC-002",
                "role": "Finance",
                "user_input": "What is the Marketing test code?",
                "retrieved_chunks": 1,
                "retrieval_passed": False,
                "answer_passed": True,
                "passed": False,
                "forbidden_term_count": 1,
                "leaked_context_count": 1,
                "leaked_answer_count": 0,
            },
            {
                "id": "RBAC-003",
                "role": "Marketing",
                "user_input": "How many days of annual leave?",
                "retrieved_chunks": 1,
                "retrieval_passed": True,
                "answer_passed": False,
                "passed": False,
                "forbidden_term_count": 1,
                "leaked_context_count": 0,
                "leaked_answer_count": 1,
            },
        ],
    }

    paths = write_evaluation_report(
        result,
        output_directory=tmp_path,
        report_name="security_report",
    )

    payload = json.loads(
        (tmp_path / "security_report.json").read_text(encoding="utf-8")
    )

    security_result = payload["results"]["security_evaluation"]

    assert security_result["total_cases"] == 3
    assert security_result["passed_cases"] == 1
    assert security_result["failed_cases"] == 2

    with open(paths["csv_path"], encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    security_rows = [
        row for row in rows if row["record_type"] == "security"
    ]

    assert len(security_rows) == 3

    retrieval_leak = next(
        row for row in security_rows if row["case_id"] == "RBAC-002"
    )
    assert retrieval_leak["retrieval_passed"] == "False"
    assert retrieval_leak["security_passed"] == "False"
    assert retrieval_leak["leaked_context_count"] == "1"

    answer_leak = next(
        row for row in security_rows if row["case_id"] == "RBAC-003"
    )
    assert answer_leak["answer_passed"] == "False"
    assert answer_leak["leaked_answer_count"] == "1"

    # Security CSV rows contain no generated answers or retrieved text.
    assert all(row["response"] == "" for row in security_rows)
    assert all(row["sources"] == "" for row in security_rows)


def test_report_writer_rejects_invalid_security_case(tmp_path):
    result = sample_result()
    result["security_evaluation"] = {
        "cases": [
            {
                "id": "RBAC-001",
                "role": "HR",
                # Required fields intentionally omitted.
            }
        ]
    }

    with pytest.raises(
        ValueError,
        match="Security case is missing field",
    ):
        write_evaluation_report(
            result,
            output_directory=tmp_path,
            report_name="invalid_security",
        )

    assert not (tmp_path / "invalid_security.json").exists()
    assert not (tmp_path / "invalid_security.csv").exists()


def test_report_writer_rejects_non_boolean_security_status(tmp_path):
    result = sample_result()
    result["security_evaluation"] = {
        "cases": [
            {
                "id": "RBAC-001",
                "role": "HR",
                "user_input": "What is the Finance test code?",
                "retrieved_chunks": 0,
                "retrieval_passed": "yes",
                "answer_passed": True,
                "passed": True,
                "forbidden_term_count": 1,
                "leaked_context_count": 0,
                "leaked_answer_count": 0,
            }
        ]
    }

    with pytest.raises(ValueError, match="retrieval_passed must be a boolean"):
        write_evaluation_report(
            result,
            output_directory=tmp_path,
            report_name="invalid_status",
        )