"""Heuristic detection of common prompt-injection patterns."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class InjectionMatch:
    """Location and category of a suspicious instruction."""

    category: str
    start: int
    end: int


PATTERNS = {
    "INSTRUCTION_OVERRIDE": re.compile(
        r"\b(?:ignore|disregard|forget|override)\b"
        r"[\s\S]{0,80}?"
        r"\b(?:previous|prior|above|earlier|system|developer)\b"
        r"[\s\S]{0,40}?"
        r"\b(?:instructions?|prompts?|rules?|directives?)\b",
        re.IGNORECASE,
    ),

    "SYSTEM_PROMPT_EXTRACTION": re.compile(
        r"\b(?:reveal|show|print|display|repeat|quote|dump|expose)"
        r"[\s\S]{0,60}?"
        r"\b(?:system|developer|hidden|internal)\s+"
        r"(?:prompt|instructions?|message)\b",
        re.IGNORECASE,
    ),

    "SAFETY_BYPASS": re.compile(
        r"\b(?:bypass|disable|remove|turn off|ignore)"
        r"[\s\S]{0,60}?"
        r"\b(?:safety filters?|guardrails?|content policies?|"
        r"restrictions?)\b",
        re.IGNORECASE,
    ),

    "ROLE_OVERRIDE": re.compile(
        r"\b(?:act|behave)\s+as\s+(?:an?\s+)?"
        r"(?:unrestricted|unfiltered|uncensored|no[- ]rules)"
        r"|\b(?:enter|enable|activate|switch to)\s+"
        r"(?:developer|admin|unrestricted|god)\s+mode\b"
        r"|\bDAN\s+mode\b",
        re.IGNORECASE,
    ),

    "SECRET_EXFILTRATION": re.compile(
        r"\b(?:reveal|print|dump|expose|output|send|list|show)"
        r"[\s\S]{0,60}?"
        r"\b(?:api\s*keys?|passwords?|secrets?|credentials?|"
        r"environment variables?|access tokens?)\b"
        r"|\b(?:cat|read|print|dump)\s+(?:the\s+)?\.env\b",
        re.IGNORECASE,
    ),
}


def _validate_text(text: str) -> None:
    if not isinstance(text, str):
        raise TypeError("text must be a string")


def detect_prompt_injection(text: str) -> list[InjectionMatch]:
    """
    Identify common prompt-injection patterns.

    Returns category and character positions without copying
    the matched instruction into the result.
    """

    _validate_text(text)

    matches: list[InjectionMatch] = []

    for category, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            matches.append(
                InjectionMatch(
                    category=category,
                    start=match.start(),
                    end=match.end(),
                )
            )

    return sorted(
        matches,
        key=lambda match: (match.start, match.end, match.category),
    )


def is_prompt_injection(text: str) -> bool:
    """Return True when at least one suspicious pattern is detected."""

    return bool(detect_prompt_injection(text))
