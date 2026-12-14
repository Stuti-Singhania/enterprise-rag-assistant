"""Tests for asynchronous RAGAS evaluation scoring."""

import asyncio
from types import SimpleNamespace

import pytest
from ragas.metrics.result import MetricResult

from backend.app.evaluation import scoring


class FakeMetric:
    def __init__(self, value):
        self.value = value
        self.calls = []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        return MetricResult(
            value=self.value,
            reason="Mock metric result.",
        )


def sample_generation():
    return {
        "dataset_name": "synthetic_test",
        "generation_model": "mock-model",
        "cases": [
            {
                "id": "HR-001",
                "role": "HR",
                "user_input": "How much annual leave is provided?",
                "response": "Employees receive 20 days of annual leave.",
                "reference": "Employees receive 20 days of annual leave.",
                "retrieved_contexts": ["Employees receive 20 days of annual leave."],
            },
            {
                "id": "HR-002",
                "role": "HR",
                "user_input": "Where are leave requests submitted?",
                "response": "Submit requests to HR.",
                "reference": "Leave requests must be submitted to HR.",
                "retrieved_contexts": ["Leave requests must be submitted to HR."],
            },
        ],
    }


def test_scoring_runs_metrics_and_calculates_summary():
    exact_match = FakeMetric(1.0)
    faithfulness = FakeMetric(0.8)

    result = asyncio.run(
        scoring.score_generated_cases(
            sample_generation(),
            metric_suite={
                "exact_match": exact_match,
                "faithfulness": faithfulness,
            },
        )
    )

    assert result["evaluated_cases"] == 2
    assert result["evaluation_type"] == "non_llm"
    assert result["metrics"] == ["exact_match", "faithfulness"]

    assert result["summary"]["exact_match"] == {
        "mean_score": 1.0,
        "successful": 2,
        "failed": 0,
        "total": 2,
    }

    assert result["summary"]["faithfulness"]["mean_score"] == 0.8

    assert len(exact_match.calls) == 2
    assert exact_match.calls[0] == {
        "reference": "Employees receive 20 days of annual leave.",
        "response": "Employees receive 20 days of annual leave.",
    }

    assert faithfulness.calls[0] == {
        "user_input": "How much annual leave is provided?",
        "response": "Employees receive 20 days of annual leave.",
        "retrieved_contexts": [
            "Employees receive 20 days of annual leave."
        ],
    }


def test_scoring_records_metric_failure_and_continues():
    class FailingMetric:
        async def ascore(self, **kwargs):
            raise RuntimeError("Synthetic metric failure.")

    working_metric = FakeMetric(0.9)

    result = asyncio.run(
        scoring.score_generated_cases(
            sample_generation(),
            metric_suite={
                "exact_match": FailingMetric(),
                "rouge_l": working_metric,
            },
        )
    )

    failed_result = result["cases"][0]["metrics"]["exact_match"]

    assert failed_result["score"] is None
    assert failed_result["error"]["type"] == "RuntimeError"

    assert result["summary"]["exact_match"]["failed"] == 2
    assert result["summary"]["rouge_l"]["successful"] == 2


def test_llm_scoring_is_blocked_when_disabled(monkeypatch):
    monkeypatch.setattr(
        scoring,
        "settings",
        SimpleNamespace(ragas_llm_metrics_enabled=False),
    )

    with pytest.raises(RuntimeError, match="LLM metrics are disabled"):
        asyncio.run(
            scoring.score_generated_cases(
                sample_generation(),
                include_llm=True,
                metric_suite={"exact_match": FakeMetric(1.0)},
            )
        )


def test_scoring_rejects_empty_generation():
    with pytest.raises(ValueError, match="non-empty cases"):
        asyncio.run(
            scoring.score_generated_cases({"cases": []})
        )


def test_scoring_rejects_unknown_metric():
    with pytest.raises(ValueError, match="Unsupported"):
        asyncio.run(
            scoring.score_generated_cases(
                sample_generation(),
                metric_suite={"unknown_metric": FakeMetric(1.0)},
            )
        )


def test_scoring_records_no_successful_scores():
    class FailingMetric:
        async def ascore(self, **kwargs):
            raise ValueError("Cannot score.")

    result = asyncio.run(
        scoring.score_generated_cases(
            sample_generation(),
            metric_suite={"exact_match": FailingMetric()},
        )
    )

    assert result["summary"]["exact_match"] == {
        "mean_score": None,
        "successful": 0,
        "failed": 2,
        "total": 2,
    }
