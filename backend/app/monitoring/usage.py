"""Privacy-preserving LLM usage extraction and persistence."""

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.models.llm_usage import LLMUsage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TokenUsage:
    """Normalized token usage extracted from an LLM response."""

    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    source: str


def _valid_token_count(value: object) -> int | None:
    """Accept only non-negative integer token counts."""

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
    ):
        return None

    return value


def _first_token_count(
    data: Mapping,
    *keys: str,
) -> int | None:
    """Return the first valid token count from alternative keys."""

    for key in keys:
        if key in data:
            value = _valid_token_count(data[key])
            if value is not None:
                return value

    return None


def _normalize_usage(
    data: Mapping,
    source: str,
) -> TokenUsage:
    """Normalize LangChain or provider-specific usage fields."""

    input_tokens = _first_token_count(
        data,
        "input_tokens",
        "prompt_tokens",
    )

    output_tokens = _first_token_count(
        data,
        "output_tokens",
        "completion_tokens",
    )

    total_tokens = _first_token_count(
        data,
        "total_tokens",
    )

    if total_tokens is None:
        if input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens

    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        source=source,
    )


def extract_token_usage(response: object) -> TokenUsage:
    """
    Extract standardized LangChain token usage.

    Falls back to Groq/provider response metadata when needed.
    Never assumes missing token counts are zero.
    """

    usage_metadata = getattr(
        response,
        "usage_metadata",
        None,
    )

    if isinstance(usage_metadata, Mapping):
        usage = _normalize_usage(
            usage_metadata,
            "langchain_usage_metadata",
        )

        if any(
            count is not None
            for count in (
                usage.input_tokens,
                usage.output_tokens,
                usage.total_tokens,
            )
        ):
            return usage

    response_metadata = getattr(
        response,
        "response_metadata",
        None,
    )

    if isinstance(response_metadata, Mapping):
        candidates = [
            (
                response_metadata.get("token_usage"),
                "provider_token_usage",
            ),
            (
                response_metadata.get("usage"),
                "provider_usage",
            ),
            (
                response_metadata,
                "provider_response_metadata",
            ),
        ]

        for data, source in candidates:
            if not isinstance(data, Mapping):
                continue

            usage = _normalize_usage(data, source)

            if any(
                count is not None
                for count in (
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.total_tokens,
                )
            ):
                return usage

    return TokenUsage(
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        source="unavailable",
    )


def calculate_estimated_cost_usd(
    usage: TokenUsage,
) -> float | None:
    """
    Calculate an estimated list-price cost.

    This is not the actual amount charged by the provider.
    """

    if (
        usage.input_tokens is None
        or usage.output_tokens is None
    ):
        return None

    input_rate = Decimal(
        str(settings.groq_input_cost_per_million_tokens)
    )

    output_rate = Decimal(
        str(settings.groq_output_cost_per_million_tokens)
    )

    estimated_cost = (
        Decimal(usage.input_tokens) * input_rate
        + Decimal(usage.output_tokens) * output_rate
    ) / Decimal(1_000_000)

    return round(float(estimated_cost), 12)


def persist_llm_usage(
    db: Session,
    *,
    user_id: int | None,
    model_name: str,
    usage: TokenUsage,
    latency_ms: float,
) -> bool:
    """
    Persist token and performance metadata.

    Questions, answers, prompts and retrieved document contents
    are deliberately excluded.

    Returns False instead of interrupting RAG when monitoring fails.
    """

    if (
        isinstance(latency_ms, bool)
        or not isinstance(latency_ms, (int, float))
        or not math.isfinite(latency_ms)
        or latency_ms < 0
    ):
        logger.warning("Invalid LLM latency; usage record skipped.")
        return False

    record = LLMUsage(
        user_id=user_id,
        model_name=model_name[:128],
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        latency_ms=float(latency_ms),
        estimated_cost_usd=calculate_estimated_cost_usd(
            usage
        ),
        # Actual provider billing is not available through this
        # integration, so never present an estimate as an invoice.
        billed_cost_usd=None,
        billing_tier=settings.groq_billing_tier,
        usage_source=usage.source,
    )

    try:
        db.add(record)
        db.commit()
        return True

    except Exception as exc:
        db.rollback()
        logger.warning(
            "LLM usage persistence failed (%s).",
            type(exc).__name__,
        )
        return False
