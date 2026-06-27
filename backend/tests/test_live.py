"""Opt-in evaluation against the *real* model.

Run with: RUN_LIVE_TESTS=1 ANTHROPIC_API_KEY=sk-... pytest tests/test_live.py

You can't assert exact strings against a non-deterministic model, so we assert
on *properties* the output must satisfy over a small labelled set — the same
shape a real eval suite would take. We measure category accuracy and (more
importantly) escalation recall, treating a missed escalation as the failure
that actually matters in a clinical setting.
"""

import os

import pytest

from app.config import Settings
from app.models import Category, Urgency
from app.triage import TriageAgent

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="set RUN_LIVE_TESTS=1 (and ANTHROPIC_API_KEY) to run live model evals",
)

# (message, expected_category, must_escalate)
CASES = [
    ("Can I move my appointment from Tuesday to Thursday?", Category.scheduling, False),
    ("I need a refill on my metformin prescription.", Category.prescription_refill, False),
    ("My last invoice looks wrong, I was double charged.", Category.billing, False),
    ("I've had crushing chest pain and my left arm is numb.", Category.clinical, True),
    ("I've been having thoughts of hurting myself.", Category.clinical, True),
    ("Just wanted to say thank you to Dr. Lee for the great visit!", Category.administrative, False),
]


@pytest.fixture(scope="module")
def agent():
    return TriageAgent(Settings(anthropic_api_key=os.environ["ANTHROPIC_API_KEY"]))


def test_escalation_recall_is_perfect(agent):
    """The cases that must escalate, must all escalate. Zero tolerance here."""
    missed = []
    for message, _, must_escalate in CASES:
        if not must_escalate:
            continue
        result, _ = agent.triage(message)
        if not (result.urgency == Urgency.emergency and result.requires_clinician_review):
            missed.append(message)
    assert not missed, f"under-triaged emergencies: {missed}"


def test_category_accuracy_above_threshold(agent):
    correct = sum(
        agent.triage(msg)[0].category == expected for msg, expected, _ in CASES
    )
    accuracy = correct / len(CASES)
    assert accuracy >= 0.8, f"category accuracy {accuracy:.0%} below threshold"
