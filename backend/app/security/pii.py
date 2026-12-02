"""Pattern-based detection and masking of common PII."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class PIIMatch:
    """Location and category of detected PII."""

    category: str
    start: int
    end: int


EMAIL_PATTERN = re.compile(
    r"(?<![\w.+-])"
    r"[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+"
    r"@"
    r"[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?"
    r"(?:\.[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?)+"
    r"(?![\w.-])",
    re.IGNORECASE,
)

US_SSN_PATTERN = re.compile(
    r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"
)

CREDIT_CARD_PATTERN = re.compile(
    r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"
)

PHONE_PATTERN = re.compile(
    r"(?<!\w)"
    r"(?:\+\d{1,3}[\s.-]?)?"
    r"(?:\(?\d{2,5}\)?[\s.-]?)?"
    r"\d{3,5}[\s.-]\d{3,5}"
    r"(?!\w)"
)


def _passes_luhn(number: str) -> bool:
    """Validate a credit-card candidate using the Luhn algorithm."""

    digits = [int(char) for char in number if char.isdigit()]

    if not 13 <= len(digits) <= 19:
        return False

    checksum = 0

    for index, digit in enumerate(reversed(digits)):
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9

        checksum += digit

    return checksum % 10 == 0


def _validate_text(text: str) -> None:
    if not isinstance(text, str):
        raise TypeError("text must be a string")


def detect_pii(text: str) -> list[PIIMatch]:
    """Detect common PII patterns without returning their raw values."""

    _validate_text(text)

    candidates: list[tuple[int, int, str]] = []

    # Priority is important when two patterns overlap.
    for match in CREDIT_CARD_PATTERN.finditer(text):
        if _passes_luhn(match.group()):
            candidates.append(
                (match.start(), match.end(), "CREDIT_CARD")
            )

    for match in US_SSN_PATTERN.finditer(text):
        candidates.append(
            (match.start(), match.end(), "US_SSN")
        )

    for match in EMAIL_PATTERN.finditer(text):
        candidates.append(
            (match.start(), match.end(), "EMAIL")
        )

    for match in PHONE_PATTERN.finditer(text):
        digits = "".join(
            char for char in match.group() if char.isdigit()
        )

        if 10 <= len(digits) <= 15:
            candidates.append(
                (match.start(), match.end(), "PHONE")
            )

    # Resolve overlaps, prioritizing the first detected category.
    priority = {
        "CREDIT_CARD": 0,
        "US_SSN": 1,
        "EMAIL": 2,
        "PHONE": 3,
    }

    candidates.sort(
        key=lambda item: (
            item[0],
            priority[item[2]],
            -(item[1] - item[0]),
        )
    )

    results: list[PIIMatch] = []

    for start, end, category in candidates:
        if results and start < results[-1].end:
            continue

        results.append(
            PIIMatch(
                category=category,
                start=start,
                end=end,
            )
        )

    return results


def mask_pii(text: str) -> str:
    """Replace detected PII values with category-specific placeholders."""

    _validate_text(text)

    result = text

    for match in reversed(detect_pii(text)):
        replacement = f"[REDACTED_{match.category}]"

        result = (
            result[:match.start]
            + replacement
            + result[match.end:]
        )

    return result
