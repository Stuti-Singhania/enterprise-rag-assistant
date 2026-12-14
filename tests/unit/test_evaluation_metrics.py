"""Tests for RAGAS metric factories and evaluator safety."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from ragas.metrics.result import MetricResult

from backend.app.evaluation import metrics


def test_non_llm_metric_factory_builds_four_local_metrics(monkeypatch):
    embeddings = object()

    constructors = {
        "ExactMatch": Mock(return_value="exact"),
        "RougeScore": Mock(return_value="rouge"),
        "NonLLMStringSimilarity": Mock(return_value="string"),
        "SemanticSimilarity": Mock(return_value="semantic"),
    }

    for name, constructor in constructors.items():
        monkeypatch.setattr(metrics, name, constructor)

    result = metrics.build_non_llm_metrics(embeddings=embeddings)

    assert result == {
        "exact_match": "exact",
        "rouge_l": "rouge",
        "string_similarity": "string",
        "semantic_similarity": "semantic",
    }

    constructors["ExactMatch"].assert_called_once_with()
    constructors["RougeScore"].assert_called_once_with(
        rouge_type="rougeL"
    )
    constructors["NonLLMStringSimilarity"].assert_called_once_with()
    constructors["SemanticSimilarity"].assert_called_once_with(
        embeddings=embeddings
    )


def test_llm_metrics_are_blocked_when_disabled(monkeypatch):
    monkeypatch.setattr(
        metrics,
        "settings",
        SimpleNamespace(ragas_llm_metrics_enabled=False),
    )

    groq_mock = Mock()
    monkeypatch.setattr(metrics, "Groq", groq_mock)

    with pytest.raises(RuntimeError, match="LLM metrics are disabled"):
        metrics.build_llm_metrics(
            llm=object(),
            embeddings=object(),
        )

    groq_mock.assert_not_called()


def test_llm_metric_factory_builds_six_metrics_when_enabled(monkeypatch):
    monkeypatch.setattr(
        metrics,
        "settings",
        SimpleNamespace(ragas_llm_metrics_enabled=True),
    )

    llm = object()
    embeddings = object()

    constructors = {
        "Faithfulness": Mock(return_value="faithfulness"),
        "AnswerRelevancy": Mock(return_value="relevancy"),
        "ContextPrecisionWithReference": Mock(
            return_value="precision"
        ),
        "ContextRecall": Mock(return_value="recall"),
        "AnswerCorrectness": Mock(return_value="correctness"),
        "NoiseSensitivity": Mock(return_value="noise"),
    }

    for name, constructor in constructors.items():
        monkeypatch.setattr(metrics, name, constructor)

    result = metrics.build_llm_metrics(
        llm=llm,
        embeddings=embeddings,
    )

    assert result == {
        "faithfulness": "faithfulness",
        "answer_relevancy": "relevancy",
        "context_precision": "precision",
        "context_recall": "recall",
        "answer_correctness": "correctness",
        "noise_sensitivity": "noise",
    }

    constructors["Faithfulness"].assert_called_once_with(llm=llm)
    constructors["AnswerRelevancy"].assert_called_once_with(
        llm=llm,
        embeddings=embeddings,
    )
    constructors["ContextPrecisionWithReference"].assert_called_once_with(
        llm=llm,
    )
    constructors["ContextRecall"].assert_called_once_with(llm=llm)
    constructors["AnswerCorrectness"].assert_called_once_with(
        llm=llm,
        embeddings=embeddings,
    )
    constructors["NoiseSensitivity"].assert_called_once_with(llm=llm)


def test_evaluator_factory_uses_configured_groq_client(monkeypatch):
    monkeypatch.setattr(
        metrics,
        "settings",
        SimpleNamespace(
            ragas_llm_metrics_enabled=True,
            ragas_evaluator_model="openai/gpt-oss-20b",
            ragas_evaluator_provider="groq",
        ),
    )
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    fake_client = object()
    fake_evaluator = object()

    groq_mock = Mock(return_value=fake_client)
    factory_mock = Mock(return_value=fake_evaluator)

    monkeypatch.setattr(metrics, "Groq", groq_mock)
    monkeypatch.setattr(metrics, "llm_factory", factory_mock)
    monkeypatch.setattr(metrics, "load_dotenv", Mock())

    result = metrics.create_ragas_evaluator_llm()

    assert result is fake_evaluator
    groq_mock.assert_called_once_with(api_key="test-key")
    factory_mock.assert_called_once_with(
        model="openai/gpt-oss-20b",
        provider="groq",
        client=fake_client,
    )


def test_metric_suite_omits_llm_metrics_by_default(monkeypatch):
    embeddings = object()

    local_metrics = {
        "exact_match": object(),
        "rouge_l": object(),
        "string_similarity": object(),
        "semantic_similarity": object(),
    }

    local_factory = Mock(return_value=local_metrics)
    llm_factory_mock = Mock()

    monkeypatch.setattr(
        metrics,
        "build_non_llm_metrics",
        local_factory,
    )
    monkeypatch.setattr(
        metrics,
        "build_llm_metrics",
        llm_factory_mock,
    )

    result = metrics.build_metric_suite(
        include_llm=False,
        embeddings=embeddings,
    )

    assert result == local_metrics
    local_factory.assert_called_once_with(embeddings=embeddings)
    llm_factory_mock.assert_not_called()


def test_metric_result_serialization():
    result = MetricResult(
        value=0.92,
        reason="The answer is supported by the reference.",
    )

    assert metrics.serialize_metric_result(result) == {
        "score": 0.92,
        "reason": "The answer is supported by the reference.",
    }


def test_metric_result_serialization_rejects_invalid_input():
    with pytest.raises(TypeError, match="MetricResult"):
        metrics.serialize_metric_result({"score": 0.9})
