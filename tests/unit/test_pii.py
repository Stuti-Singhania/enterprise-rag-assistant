import pytest

from backend.app.security.pii import detect_pii, mask_pii


def test_detects_email():
    matches = detect_pii("Contact alice@example.com")

    assert [match.category for match in matches] == ["EMAIL"]


def test_masks_email():
    result = mask_pii("Contact alice@example.com")

    assert result == "Contact [REDACTED_EMAIL]"


def test_detects_phone():
    matches = detect_pii("Call me at +1 415-555-2671")

    assert "PHONE" in [match.category for match in matches]


def test_masks_phone():
    result = mask_pii("Call me at +1 415-555-2671")

    assert "[REDACTED_PHONE]" in result


def test_detects_us_ssn():
    matches = detect_pii("SSN: 123-45-6789")

    assert [match.category for match in matches] == ["US_SSN"]


def test_masks_us_ssn():
    result = mask_pii("SSN: 123-45-6789")

    assert result == "SSN: [REDACTED_US_SSN]"


def test_detects_valid_credit_card():
    matches = detect_pii("Card: 4111 1111 1111 1111")

    assert "CREDIT_CARD" in [match.category for match in matches]


def test_masks_credit_card():
    result = mask_pii("Card: 4111 1111 1111 1111")

    assert result == "Card: [REDACTED_CREDIT_CARD]"


def test_rejects_invalid_luhn_number_as_credit_card():
    matches = detect_pii("Card: 4111 1111 1111 1112")

    assert "CREDIT_CARD" not in [
        match.category for match in matches
    ]


def test_text_without_pii_remains_unchanged():
    text = "What is the company's annual leave policy?"

    assert detect_pii(text) == []
    assert mask_pii(text) == text


def test_empty_string():
    assert detect_pii("") == []
    assert mask_pii("") == ""


def test_non_string_input_raises_type_error():
    with pytest.raises(TypeError):
        detect_pii(None)

    with pytest.raises(TypeError):
        mask_pii(None)
