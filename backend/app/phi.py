"""PHI scrubbing for logs.

Patient messages are PHI. We never want raw message text or identifiers landing
in application logs, crash reports, or traces. `redact()` runs over any string
before it is logged. It is intentionally conservative (regex-based, no model
call) — fast, deterministic, and easy to unit-test.

This is *log hygiene*, not de-identification of the data we send to the model
(the model needs the real text to do its job). It draws the boundary at the one
place PHI most often leaks by accident: logging.
"""

import re

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("[EMAIL]", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    # US phone numbers in common formats.
    ("[PHONE]", re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")),
    ("[SSN]", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    # Medical record numbers like "MRN: 123456".
    ("[MRN]", re.compile(r"\bMRN[:#]?\s*\d+\b", re.IGNORECASE)),
    ("[DOB]", re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")),
]


def redact(text: str) -> str:
    """Replace common PHI patterns with stable placeholder tokens."""
    for placeholder, pattern in _PATTERNS:
        text = pattern.sub(placeholder, text)
    return text


def safe_preview(text: str, limit: int = 80) -> str:
    """A redacted, truncated preview safe to drop into a log line."""
    redacted = redact(text)
    if len(redacted) > limit:
        return redacted[:limit] + "…"
    return redacted


def find_identifiers(text: str) -> list[str]:
    """Return the kinds of raw identifiers (SSN, MRN, …) present in `text`.

    Used by the output guardrail: a patient-facing reply should never contain
    raw identifiers like an SSN or MRN, so detecting them is a block condition.
    """
    found: list[str] = []
    for placeholder, pattern in _PATTERNS:
        if pattern.search(text):
            found.append(placeholder.strip("[]"))
    return found
