"""Tests for the RAGAS evaluation generation runner."""

from types import SimpleNamespace

import pytest

from backend.app.evaluation import runner
from backend.app.evaluation.dataset import load_dataset_definition
from backend.app.models.user import UserRole
from backend.app.security.authorization import build_department_filter


class FakeLLM:
    """A fake model that never makes external API requests."""

    model = "mock-evaluator-model"


def test_generation_is_blocked_when_disabled(monkeypatch):
    monkeypatch.setattr(
        runner.settings,
        "ragas_generation_enabled",
        False,
    )

    def unexpected_call(*args, **kwargs):
        raise AssertionError("Generation dependency was unexpectedly called.")

    monkeypatch.setattr(runner, "get_embeddings", unexpected_call)
    monkeypatch.setattr(runner, "answer_question", unexpected_call)

    with pytest.raises(RuntimeError, match="generation is disabled"):
        runner.run_generation(llm=FakeLLM())


def test_runner_generates_all_cases_with_correct_filters(monkeypatch):
    monkeypatch.setattr(
        runner.settings,
        "ragas_generation_enabled",
        True,
    )

    fake_embeddings = object()
    monkeypatch.setattr(
        runner,
        "get_embeddings",
        lambda **kwargs: fake_embeddings,
    )

    observed_calls = []

    def fake_answer_question(**kwargs):
        contexts = [
            f"Sanitized context for: {kwargs['question']}"
        ]

        kwargs["context_callback"](contexts)

        observed_calls.append(kwargs)

        return {
            "answer": f"Mock answer for: {kwargs['question']}",
            "sources": [{"source": "synthetic.pdf", "page": 1}],
            "retrieved_chunks": 1,
        }

    monkeypatch.setattr(
        runner,
        "answer_question",
        fake_answer_question,
    )

    result = runner.run_generation(llm=FakeLLM())
    definition = load_dataset_definition()

    assert result["generated_cases"] == 7
    assert result["dataset_name"] == definition["dataset_name"]
    assert result["generation_model"] == "mock-evaluator-model"
    assert len(result["cases"]) == 7
    assert len(observed_calls) == 7

    for case, call in zip(result["cases"], observed_calls):
        original = next(
            item for item in definition["cases"]
            if item["id"] == case["id"]
        )

        expected_filter = build_department_filter(
            UserRole(original["role"])
        )

        assert call["metadata_filter"] == expected_filter
        assert call["embedding_function"] is fake_embeddings
        assert call["collection_name"] == runner.EVALUATION_COLLECTION_NAME
        assert call["persist_directory"] == runner.EVALUATION_PERSIST_DIRECTORY

        assert case["user_input"] == original["user_input"]
        assert case["reference"] == original["reference"]
        assert case["retrieved_contexts"] == [
            f"Sanitized context for: {original['user_input']}"
        ]
        assert case["response"].startswith("Mock answer for:")


def test_runner_respects_max_cases(monkeypatch):
    monkeypatch.setattr(
        runner.settings,
        "ragas_generation_enabled",
        True,
    )

    monkeypatch.setattr(
        runner,
        "get_embeddings",
        lambda **kwargs: object(),
    )

    calls = []

    def fake_answer_question(**kwargs):
        calls.append(kwargs)
        kwargs["context_callback"](["Synthetic context"])

        return {
            "answer": "Synthetic answer.",
            "sources": [],
            "retrieved_chunks": 1,
        }

    monkeypatch.setattr(
        runner,
        "answer_question",
        fake_answer_question,
    )

    result = runner.run_generation(
        llm=FakeLLM(),
        max_cases=2,
    )

    assert result["generated_cases"] == 2
    assert len(calls) == 2


def test_runner_rejects_invalid_max_cases(monkeypatch):
    monkeypatch.setattr(
        runner.settings,
        "ragas_generation_enabled",
        True,
    )

    with pytest.raises(ValueError, match="max_cases"):
        runner.run_generation(
            llm=FakeLLM(),
            max_cases=0,
        )
