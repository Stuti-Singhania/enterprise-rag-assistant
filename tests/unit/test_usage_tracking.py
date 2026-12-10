"""Tests for LLM token extraction and usage tracking."""

from types import SimpleNamespace

import pytest

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.core.config import settings
from backend.app.core.database import Base
from backend.app.models.llm_usage import LLMUsage
from backend.app.models.user import User  # Register users table.

from backend.app.monitoring.usage import (
    TokenUsage,
    calculate_estimated_cost_usd,
    extract_token_usage,
    persist_llm_usage,
)


@pytest.fixture
def db_session():
    """Provide an isolated in-memory SQLite database."""

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=engine)

    session_factory = sessionmaker(
        bind=engine,
        expire_on_commit=False,
    )

    session = session_factory()

    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def test_extracts_langchain_usage_metadata():
    response = SimpleNamespace(
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 40,
            "total_tokens": 140,
        }
    )

    usage = extract_token_usage(response)

    assert usage.input_tokens == 100
    assert usage.output_tokens == 40
    assert usage.total_tokens == 140
    assert usage.source == "langchain_usage_metadata"


def test_extracts_groq_provider_metadata():
    response = SimpleNamespace(
        usage_metadata=None,
        response_metadata={
            "token_usage": {
                "prompt_tokens": 200,
                "completion_tokens": 50,
                "total_tokens": 250,
            }
        },
    )

    usage = extract_token_usage(response)

    assert usage.input_tokens == 200
    assert usage.output_tokens == 50
    assert usage.total_tokens == 250
    assert usage.source == "provider_token_usage"


def test_calculates_total_when_provider_omits_it():
    response = SimpleNamespace(
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 25,
        }
    )

    usage = extract_token_usage(response)

    assert usage.total_tokens == 125


def test_provider_metadata_is_used_when_standard_metadata_is_empty():
    response = SimpleNamespace(
        usage_metadata={},
        response_metadata={
            "token_usage": {
                "prompt_tokens": 80,
                "completion_tokens": 20,
            }
        },
    )

    usage = extract_token_usage(response)

    assert usage.input_tokens == 80
    assert usage.output_tokens == 20
    assert usage.total_tokens == 100


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(),
        SimpleNamespace(usage_metadata=None),
        SimpleNamespace(
            usage_metadata={
                "input_tokens": -1,
                "output_tokens": "invalid",
            }
        ),
        SimpleNamespace(
            usage_metadata={
                "input_tokens": True,
                "output_tokens": False,
            }
        ),
    ],
)
def test_missing_or_invalid_usage_is_not_assumed_to_be_zero(response):
    usage = extract_token_usage(response)

    assert usage.input_tokens is None
    assert usage.output_tokens is None
    assert usage.total_tokens is None
    assert usage.source == "unavailable"


def test_estimated_cost_uses_configured_rates(monkeypatch):
    monkeypatch.setattr(
        settings,
        "groq_input_cost_per_million_tokens",
        0.075,
    )

    monkeypatch.setattr(
        settings,
        "groq_output_cost_per_million_tokens",
        0.30,
    )

    usage = TokenUsage(
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        total_tokens=2_000_000,
        source="test",
    )

    assert calculate_estimated_cost_usd(usage) == pytest.approx(
        0.375
    )


def test_cost_is_unknown_when_token_usage_is_incomplete():
    usage = TokenUsage(
        input_tokens=100,
        output_tokens=None,
        total_tokens=None,
        source="test",
    )

    assert calculate_estimated_cost_usd(usage) is None


def test_persists_usage_without_storing_conversation_content(
    db_session,
):
    usage = TokenUsage(
        input_tokens=120,
        output_tokens=30,
        total_tokens=150,
        source="langchain_usage_metadata",
    )

    success = persist_llm_usage(
        db_session,
        user_id=None,
        model_name="openai/gpt-oss-20b",
        usage=usage,
        latency_ms=850.5,
    )

    assert success is True

    record = db_session.scalar(
        select(LLMUsage)
    )

    assert record is not None
    assert record.model_name == "openai/gpt-oss-20b"
    assert record.input_tokens == 120
    assert record.output_tokens == 30
    assert record.total_tokens == 150
    assert record.latency_ms == 850.5
    assert record.estimated_cost_usd is not None
    assert record.billed_cost_usd is None
    assert record.billing_tier == "free"

    # The table intentionally has no question/answer fields.
    assert not hasattr(record, "question")
    assert not hasattr(record, "answer")


def test_persistence_failure_does_not_raise(
    db_session,
    monkeypatch,
):
    """A database commit failure must not crash RAG."""

    usage = TokenUsage(
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        source="test",
    )

    rollback_called = False
    original_rollback = db_session.rollback

    def failing_commit():
        raise RuntimeError("Simulated database failure")

    def tracking_rollback():
        nonlocal rollback_called
        rollback_called = True
        original_rollback()

    monkeypatch.setattr(
        db_session,
        "commit",
        failing_commit,
    )

    monkeypatch.setattr(
        db_session,
        "rollback",
        tracking_rollback,
    )

    success = persist_llm_usage(
        db_session,
        user_id=None,
        model_name="test-model",
        usage=usage,
        latency_ms=100,
    )

    assert success is False
    assert rollback_called is True


@pytest.mark.parametrize(
    "latency",
    [-1, float("nan"), float("inf"), True, "100"],
)
def test_invalid_latency_is_rejected(
    db_session,
    latency,
):
    success = persist_llm_usage(
        db_session,
        user_id=None,
        model_name="test-model",
        usage=TokenUsage(10, 5, 15, "test"),
        latency_ms=latency,
    )

    assert success is False
