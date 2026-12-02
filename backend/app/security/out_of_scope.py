"""Conservative detection of clearly unrelated user questions."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class OutOfScopeMatch:
    """Category and location of a detected out-of-scope request."""

    category: str
    start: int
    end: int


# Topics that indicate a company-related question.
# These take precedence over unrelated-topic indicators.
SCOPE_INDICATORS = re.compile(
    r"\b(?:"
    r"company|organization|department|employee|employees|staff|"
    r"human resources|HR|payroll|salary|salaries|"
    r"leave policy|annual leave|benefits|onboarding|recruitment|"
    r"finance|financial|budget|expense|expenses|invoice|revenue|"
    r"accounting|payment|payments|cost|profit|spend|"
    r"marketing|campaign|campaigns|customer|customers|sales|"
    r"vendor|supplier|contract|internal|workplace|business|"
    r"project|compliance|reimbursement|procurement|"
    r"performance review|training|insurance|policy|policies"
    r")\b",
    re.IGNORECASE,
)


OUT_OF_SCOPE_PATTERNS = {
    "WEATHER": re.compile(
        r"\b(?:weather|weather forecast|forecast|"
        r"rainfall|humidity|temperature outside)\b",
        re.IGNORECASE,
    ),

    "SPORTS": re.compile(
        r"\b(?:who\s+won|latest\s+(?:sports?\s+)?scores?|"
        r"match\s+result|score\s+of\s+(?:the\s+)?(?:game|match)|"
        r"(?:cricket|football|soccer|basketball|tennis|baseball|"
        r"hockey)\s+(?:match|game|score|fixture)|"
        r"(?:IPL|NBA|FIFA)\s+(?:score|standings|schedule|results?))\b",
        re.IGNORECASE,
    ),

    "ENTERTAINMENT": re.compile(
        r"\b(?:"
        r"(?:recommend|suggest)\s+(?:me\s+)?(?:a\s+)?"
        r"(?:movie|film|tv\s+show|series|song|album|podcast)|"
        r"song\s+lyrics|celebrity\s+gossip|box\s+office"
        r")\b",
        re.IGNORECASE,
    ),

    "COOKING": re.compile(
        r"\b(?:"
        r"recipe\s+for|"
        r"(?:give|show|share|provide|write)\s+(?:me\s+)?(?:a\s+)?"
        r"(?:[\w-]+\s+){0,6}recipe|"
        r"how\s+to\s+(?:cook|bake)|"
        r"ingredients\s+for"
        r")\b",
        re.IGNORECASE,
    ),

    "CODING_CHALLENGE": re.compile(
        r"\b(?:leetcode|hackerrank|codeforces)\b|"
        r"\bsolve\s+(?:this\s+)?(?:coding|programming)\s+challenge\b",
        re.IGNORECASE,
    ),
}


def _validate_text(text: str) -> None:
    """Validate the supplied question."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")


def detect_out_of_scope(text: str) -> list[OutOfScopeMatch]:
    """
    Detect clearly unrelated requests.

    Company-related indicators take precedence.
    Ambiguous or unrecognized questions are allowed through
    for subsequent RAG retrieval.
    """

    _validate_text(text)

    if not text.strip():
        return []

    # Preserve questions that contain enterprise-related context.
    if SCOPE_INDICATORS.search(text):
        return []

    matches: list[OutOfScopeMatch] = []

    for category, pattern in OUT_OF_SCOPE_PATTERNS.items():
        for match in pattern.finditer(text):
            matches.append(
                OutOfScopeMatch(
                    category=category,
                    start=match.start(),
                    end=match.end(),
                )
            )

    return sorted(
        matches,
        key=lambda match: (match.start, match.end, match.category),
    )


def is_out_of_scope(text: str) -> bool:
    """Return True when a clearly unrelated request is detected."""

    return bool(detect_out_of_scope(text))
