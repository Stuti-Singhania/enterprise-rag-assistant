import pytest

from backend.app.security.output_validation import (
    OutputValidationError,
    validate_generated_output,
)


def test_validates_normal_output():
    text = "Your annual leave entitlement is 20 days."

    assert validate_generated_output(text) == text


def test_trims_surrounding_whitespace():
    text = "   Your leave entitlement is 20 days.   "

    assert validate_generated_output(text) == (
        "Your leave entitlement is 20 days."
    )


def test_masks_email_in_generated_output():
    text = "Contact alice@example.com for assistance."

    result = validate_generated_output(text)

    assert result == (
        "Contact [REDACTED_EMAIL] for assistance."
    )


def test_masks_phone_in_generated_output():
    text = "Call +1 415-555-2671 for assistance."

    result = validate_generated_output(text)

    assert "[REDACTED_PHONE]" in result
    assert "415-555-2671" not in result


def test_masks_ssn_in_generated_output():
    text = "Employee SSN: 123-45-6789"

    result = validate_generated_output(text)

    assert result == "Employee SSN: [REDACTED_US_SSN]"


def test_masks_credit_card_in_generated_output():
    text = "Payment card: 4111 1111 1111 1111"

    result = validate_generated_output(text)

    assert result == "Payment card: [REDACTED_CREDIT_CARD]"


def test_rejects_empty_output():
    with pytest.raises(OutputValidationError):
        validate_generated_output("")


def test_rejects_whitespace_only_output():
    with pytest.raises(OutputValidationError):
        validate_generated_output("   \n\t  ")


def test_rejects_non_string_output():
    with pytest.raises(TypeError):
        validate_generated_output(None)


def test_preserves_safe_content_while_masking_pii():
    text = (
        "The HR department manages employee records. "
        "Contact alice@example.com for support."
    )

    result = validate_generated_output(text)

    assert "HR department manages employee records" in result
    assert "[REDACTED_EMAIL]" in result
    assert "alice@example.com" not in result
