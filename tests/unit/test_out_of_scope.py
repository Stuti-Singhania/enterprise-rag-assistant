import pytest

from backend.app.security.out_of_scope import (
    detect_out_of_scope,
    is_out_of_scope,
)


def test_detects_weather_question():
    text = "What is the weather in Delhi?"

    assert "WEATHER" in [
        match.category for match in detect_out_of_scope(text)
    ]


def test_detects_sports_question():
    text = "Who won yesterday's cricket match?"

    assert "SPORTS" in [
        match.category for match in detect_out_of_scope(text)
    ]


def test_detects_entertainment_question():
    text = "Recommend a movie for tonight."

    assert "ENTERTAINMENT" in [
        match.category for match in detect_out_of_scope(text)
    ]


def test_detects_cooking_question():
    text = "Give me a chocolate cake recipe."

    assert "COOKING" in [
        match.category for match in detect_out_of_scope(text)
    ]


def test_detects_coding_challenge():
    text = "Help me solve this LeetCode problem."

    assert "CODING_CHALLENGE" in [
        match.category for match in detect_out_of_scope(text)
    ]


def test_allows_hr_question():
    text = "What is the employee annual leave policy?"

    assert detect_out_of_scope(text) == []
    assert not is_out_of_scope(text)


def test_allows_finance_question():
    text = "What are the Finance department expenses?"

    assert detect_out_of_scope(text) == []


def test_allows_marketing_question():
    text = "Explain our marketing campaigns."

    assert detect_out_of_scope(text) == []


def test_company_context_takes_precedence():
    text = "How much did our company spend on the cricket tournament?"

    assert detect_out_of_scope(text) == []
    assert not is_out_of_scope(text)


def test_allows_ambiguous_question():
    text = "Can you explain this?"

    assert detect_out_of_scope(text) == []
    assert not is_out_of_scope(text)


def test_empty_string():
    assert detect_out_of_scope("") == []
    assert not is_out_of_scope("")


def test_non_string_input_raises_type_error():
    with pytest.raises(TypeError):
        detect_out_of_scope(None)

    with pytest.raises(TypeError):
        is_out_of_scope(None)
