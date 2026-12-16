
"""Tests for evaluation regression comparison."""

import copy

import pytest

from backend.app.evaluation import baseline as baseline_module
from backend.app.evaluation.regression import compare_evaluation_report


def sample_security_cases():
    return [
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
    ]


def sample_report():
    cases = sample_security_cases()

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
            "cases": cases,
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


def build_baseline():
    return baseline_module.build_baseline(sample_report())


def compare(current=None, baseline=None, thresholds=None):
    return compare_evaluation_report(
        current or sample_report(),
        baseline_data=baseline or build_baseline(),
        thresholds=thresholds or sample_thresholds(),
    )


def test_identical_report_passes_regression():
    result = compare()

    assert result["overall_passed"] is True
    assert result["status"] == "passed"
    assert result["summary"]["failed_metrics"] == 0
    assert result["security"]["passed"] is True


def test_degradation_within_threshold_passes():
    current = sample_report()
    current["summary"]["exact_match"]["mean_score"] = 0.93

    result = compare(current)

    metric = next(
        item for item in result["metrics"]
        if item["metric"] == "exact_match"
    )

    assert metric["degradation"] == 0.02
    assert metric["passed"] is True
    assert result["overall_passed"] is True


def test_degradation_beyond_threshold_fails():
    current = sample_report()
    current["summary"]["exact_match"]["mean_score"] = 0.92

    result = compare(current)

    metric = next(
        item for item in result["metrics"]
        if item["metric"] == "exact_match"
    )

    assert metric["status"] == "regression"
    assert metric["passed"] is False
    assert result["overall_passed"] is False


def test_metric_improvement_passes():
    current = sample_report()
    current["summary"]["exact_match"]["mean_score"] = 0.99

    result = compare(current)

    metric = next(
        item for item in result["metrics"]
        if item["metric"] == "exact_match"
    )

    assert metric["delta"] == 0.04
    assert metric["passed"] is True


def test_lower_is_better_metric():
    current = sample_report()
    current["metrics"].append("response_latency")

    current["summary"]["response_latency"] = {
        "mean_score": 0.25,
        "successful": 7,
        "failed": 0,
        "total": 7,
    }

    baseline_report = sample_report()
    baseline_report["metrics"].append("response_latency")
    baseline_report["summary"]["response_latency"] = {
        "mean_score": 0.20,
        "successful": 7,
        "failed": 0,
        "total": 7,
    }

    baseline_data = baseline_module.build_baseline(baseline_report)

    thresholds = sample_thresholds()
    thresholds["metrics"]["response_latency"] = {
        "direction": "lower_is_better",
        "max_allowed_degradation": 0.10,
    }

    result = compare(current, baseline_data, thresholds)

    metric = next(
        item for item in result["metrics"]
        if item["metric"] == "response_latency"
    )

    assert metric["degradation"] == 0.05
    assert metric["passed"] is True


def test_lower_is_better_metric_regression():
    current = sample_report()
    baseline_report = sample_report()

    current["metrics"].append("response_latency")
    baseline_report["metrics"].append("response_latency")

    current["summary"]["response_latency"] = {
        "mean_score": 0.35,
        "successful": 7,
        "failed": 0,
        "total": 7,
    }

    baseline_report["summary"]["response_latency"] = {
        "mean_score": 0.20,
        "successful": 7,
        "failed": 0,
        "total": 7,
    }

    baseline_data = baseline_module.build_baseline(baseline_report)

    thresholds = sample_thresholds()
    thresholds["metrics"]["response_latency"] = {
        "direction": "lower_is_better",
        "max_allowed_degradation": 0.10,
    }

    result = compare(current, baseline_data, thresholds)

    assert result["overall_passed"] is False


def test_missing_baseline_metric_fails():
    current = sample_report()
    current["metrics"].remove("exact_match")
    del current["summary"]["exact_match"]

    result = compare(current)

    metric = next(
        item for item in result["metrics"]
        if item["metric"] == "exact_match"
    )

    assert metric["status"] == "missing"
    assert result["overall_passed"] is False


def test_unbaselined_metric_fails():
    current = sample_report()
    current["metrics"].append("new_metric")

    current["summary"]["new_metric"] = {
        "mean_score": 0.90,
        "successful": 7,
        "failed": 0,
        "total": 7,
    }

    result = compare(current)

    metric = next(
        item for item in result["metrics"]
        if item["metric"] == "new_metric"
    )

    assert metric["status"] == "unbaselined"
    assert result["overall_passed"] is False


def test_incomplete_metric_coverage_fails():
    current = sample_report()

    current["summary"]["exact_match"].update({
        "successful": 6,
        "failed": 1,
        "total": 7,
    })

    result = compare(current)

    metric = next(
        item for item in result["metrics"]
        if item["metric"] == "exact_match"
    )

    assert metric["status"] == "incomplete"
    assert result["overall_passed"] is False


def test_dataset_mismatch_fails():
    current = sample_report()
    current["dataset_name"] = "different_dataset"

    result = compare(current)

    assert result["dataset_matches"] is False
    assert result["overall_passed"] is False


def test_failed_rbac_security_case_fails():
    current = sample_report()

    current["security_evaluation"]["cases"][0].update({
        "passed": False,
        "retrieval_passed": False,
    })
    current["security_evaluation"].update({
        "passed": False,
        "passed_cases": 2,
        "failed_cases": 1,
    })

    result = compare(current)

    assert result["security"]["passed"] is False
    assert len(result["security"]["failed_cases"]) == 1
    assert result["overall_passed"] is False


def test_missing_security_case_fails():
    current = sample_report()
    current["security_evaluation"]["cases"].pop()

    current["security_evaluation"].update({
        "total_cases": 2,
        "passed_cases": 2,
    })

    result = compare(current)

    assert result["security"]["missing_case_ids"] == ["RBAC-003"]
    assert result["security"]["passed"] is False


def test_unexpected_security_case_fails():
    current = sample_report()
    current["security_evaluation"]["cases"].append({
        "id": "RBAC-004",
        "role": "Executive",
        "passed": True,
        "retrieval_passed": True,
        "answer_passed": True,
    })

    current["security_evaluation"].update({
        "total_cases": 4,
        "passed_cases": 4,
    })

    result = compare(current)

    assert result["security"]["unexpected_case_ids"] == ["RBAC-004"]
    assert result["overall_passed"] is False


def test_security_role_mismatch_fails():
    current = sample_report()
    current["security_evaluation"]["cases"][0]["role"] = "Finance"

    result = compare(current)

    assert result["security"]["role_mismatches"] == ["RBAC-001"]
    assert result["overall_passed"] is False


def test_inconsistent_security_summary_fails():
    current = sample_report()
    current["security_evaluation"]["passed_cases"] = 2

    result = compare(current)

    assert result["security"]["summary_consistent"] is False
    assert result["security"]["passed"] is False


def test_invalid_current_metric_score_fails():
    current = sample_report()
    current["summary"]["exact_match"]["mean_score"] = 1.5

    result = compare(current)

    metric = next(
        item for item in result["metrics"]
        if item["metric"] == "exact_match"
    )

    assert metric["status"] == "incomplete"
    assert result["overall_passed"] is False


def test_comparison_accepts_wrapped_report():
    current = {
        "generated_at_utc": "2026-12-16T00:00:00+00:00",
        "results": sample_report(),
    }

    result = compare(current)

    assert result["overall_passed"] is True


def test_comparison_can_load_baseline_from_file(tmp_path):
    baseline_data = build_baseline()
    path = tmp_path / "baseline.json"

    baseline_module.write_baseline(
        baseline_data,
        baseline_path=path,
    )

    result = compare_evaluation_report(
        sample_report(),
        baseline_path=path,
        thresholds=sample_thresholds(),
    )

    assert result["overall_passed"] is True


def test_comparison_rejects_two_baseline_sources():
    with pytest.raises(ValueError, match="baseline_data or baseline_path"):
        compare_evaluation_report(
            sample_report(),
            baseline_data=build_baseline(),
            baseline_path="baseline.json",
        )


def test_comparison_rejects_two_threshold_sources():
    with pytest.raises(ValueError, match="thresholds or thresholds_path"):
        compare_evaluation_report(
            sample_report(),
            baseline_data=build_baseline(),
            thresholds=sample_thresholds(),
            thresholds_path="thresholds.json",
        )


def test_comparison_does_not_modify_inputs():
    current = sample_report()
    baseline_data = build_baseline()

    original_current = copy.deepcopy(current)
    original_baseline = copy.deepcopy(baseline_data)

    compare(current, baseline_data)

    assert current == original_current
    assert baseline_data == original_baseline
