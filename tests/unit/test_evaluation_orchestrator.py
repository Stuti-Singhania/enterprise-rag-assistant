
"""Tests for the complete RAGAS evaluation orchestrator."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.app.evaluation import orchestrator


def test_pipeline_stops_when_generation_is_disabled(monkeypatch):
    monkeypatch.setattr(
        orchestrator,
        "settings",
        SimpleNamespace(
            ragas_generation_enabled=False,
            ragas_llm_metrics_enabled=False,
        ),
    )

    generation = Mock()
    security = Mock()

    monkeypatch.setattr(orchestrator, "run_generation", generation)
    monkeypatch.setattr(
        orchestrator, "run_security_evaluation", security
    )

    with pytest.raises(RuntimeError, match="generation is disabled"):
        asyncio.run(orchestrator.run_evaluation_pipeline())

    generation.assert_not_called()
    security.assert_not_called()


def test_pipeline_stops_when_llm_metrics_are_disabled(monkeypatch):
    monkeypatch.setattr(
        orchestrator,
        "settings",
        SimpleNamespace(
            ragas_generation_enabled=True,
            ragas_llm_metrics_enabled=False,
        ),
    )

    generation = Mock()
    security = Mock()

    monkeypatch.setattr(orchestrator, "run_generation", generation)
    monkeypatch.setattr(
        orchestrator, "run_security_evaluation", security
    )

    with pytest.raises(RuntimeError, match="LLM metrics are disabled"):
        asyncio.run(
            orchestrator.run_evaluation_pipeline(include_llm=True)
        )

    generation.assert_not_called()
    security.assert_not_called()


def test_pipeline_connects_generation_security_scoring_and_reporting(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        orchestrator,
        "settings",
        SimpleNamespace(
            ragas_generation_enabled=True,
            ragas_llm_metrics_enabled=False,
        ),
    )

    generation_result = {
        "dataset_name": "synthetic_test",
        "generation_model": "mock-model",
        "generated_cases": 2,
        "cases": [{"id": "HR-001"}, {"id": "FIN-001"}],
    }

    security_result = {
        "dataset_name": "synthetic_test",
        "evaluation_type": "rbac_security",
        "total_cases": 3,
        "passed_cases": 3,
        "failed_cases": 0,
        "passed": True,
        "cases": [],
    }

    scoring_result = {
        "dataset_name": "synthetic_test",
        "evaluation_type": "non_llm",
        "evaluated_cases": 2,
        "metrics": ["exact_match"],
        "summary": {},
        "cases": [],
    }

    report_paths = {
        "json_path": str(tmp_path / "report.json"),
        "csv_path": str(tmp_path / "report.csv"),
    }

    generation_mock = Mock(return_value=generation_result)
    security_mock = Mock(return_value=security_result)
    report_mock = Mock(return_value=report_paths)

    async def fake_score(*args, **kwargs):
        return scoring_result

    score_mock = Mock(side_effect=fake_score)

    monkeypatch.setattr(
        orchestrator, "run_generation", generation_mock
    )
    monkeypatch.setattr(
        orchestrator, "run_security_evaluation", security_mock
    )
    monkeypatch.setattr(
        orchestrator, "score_generated_cases", score_mock
    )
    monkeypatch.setattr(
        orchestrator, "write_evaluation_report", report_mock
    )

    metric_suite = {"exact_match": object()}
    fake_llm = object()

    result = asyncio.run(
        orchestrator.run_evaluation_pipeline(
            generation_llm=fake_llm,
            max_cases=2,
            include_llm=False,
            output_directory=tmp_path,
            report_name="orchestrator_test",
            metric_suite=metric_suite,
        )
    )

    generation_mock.assert_called_once_with(
        llm=fake_llm,
        dataset_path=None,
        max_cases=2,
    )

    security_mock.assert_called_once_with(
        llm=fake_llm,
        dataset_path=None,
    )

    score_mock.assert_called_once_with(
        generation_result,
        include_llm=False,
        metric_suite=metric_suite,
    )

    expected_report = {
        **scoring_result,
        "security_evaluation": security_result,
    }

    report_mock.assert_called_once_with(
        expected_report,
        output_directory=tmp_path,
        report_name="orchestrator_test",
    )

    assert result["generation"]["generated_cases"] == 2
    assert result["security_evaluation"] is security_result
    assert result["scoring"] is scoring_result
    assert result["reports"] == report_paths
