"""Validation and sanitization of generated LLM responses."""

from backend.app.security.pii import mask_pii


class OutputValidationError(ValueError):
    """Raised when an LLM response fails output validation."""


def validate_generated_output(text: str) -> str:
    """
    Validate and sanitize an LLM-generated response.

    - Reject non-string values.
    - Reject empty or whitespace-only responses.
    - Trim unnecessary surrounding whitespace.
    - Mask detected PII before returning the response.
    """

    if not isinstance(text, str):
        raise TypeError("Generated output must be a string")

    sanitized = text.strip()

    if not sanitized:
        raise OutputValidationError(
            "Generated output cannot be empty."
        )

    return mask_pii(sanitized)
