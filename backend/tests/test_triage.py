"""Tests for the triage logic — deterministic, no network, no tokens spent."""

import pytest

from app.config import Settings
from app.models import Category, TriageResult, Urgency
from app.triage import TriageAgent

from .conftest import FakeClient


def _result(**overrides) -> TriageResult:
    base = dict(
        category=Category.scheduling,
        urgency=Urgency.routine,
        requires_clinician_review=False,
        summary="Patient wants to reschedule.",
        red_flags=[],
        suggested_reply="Happy to help you reschedule.",
    )
    base.update(overrides)
    return TriageResult(**base)


def test_routine_message_passes_through(settings: Settings):
    agent = TriageAgent(settings, client=FakeClient(_result()))
    result, fired = agent.triage("Can I move my Tuesday appointment?")
    assert result.urgency == Urgency.routine
    assert result.requires_clinician_review is False
    assert fired is False


def test_safety_net_escalates_even_when_model_underrates(settings: Settings):
    # The model wrongly calls a chest-pain message "routine" — the net overrides.
    agent = TriageAgent(settings, client=FakeClient(_result(summary="Patient mentions discomfort.")))
    result, fired = agent.triage("I've had chest pain since this morning")
    assert result.urgency == Urgency.emergency
    assert result.requires_clinician_review is True
    assert result.category == Category.clinical
    assert "chest pain" in result.red_flags
    assert fired is True


def test_safety_net_does_not_double_report_when_model_already_escalated(settings: Settings):
    already = _result(
        category=Category.clinical,
        urgency=Urgency.emergency,
        requires_clinician_review=True,
        red_flags=["suicidal"],
    )
    agent = TriageAgent(settings, client=FakeClient(already))
    result, fired = agent.triage("I feel suicidal")
    assert result.urgency == Urgency.emergency
    # Outcome unchanged, so we don't claim the guardrail "triggered".
    assert fired is False


def test_parse_failure_fails_safe_to_human(settings: Settings):
    # parsed_output is None => model refused / unparseable => route to a human.
    agent = TriageAgent(settings, client=FakeClient(None))
    result, _ = agent.triage("benign scheduling question")
    assert result.requires_clinician_review is True
    assert result.urgency == Urgency.urgent


def test_demo_mode_makes_no_client():
    agent = TriageAgent(Settings(demo_mode=True))
    assert agent.is_demo is True
    result, fired = agent.triage("hello")
    assert result.summary.startswith("Demo mode")


@pytest.mark.parametrize(
    "term", ["can't breathe", "want to die", "stroke", "overdose", "severe bleeding"]
)
def test_emergency_terms_all_escalate(settings: Settings, term: str):
    agent = TriageAgent(settings, client=FakeClient(_result()))
    result, fired = agent.triage(f"my neighbor said I should message you — {term}")
    assert result.urgency == Urgency.emergency
    assert fired is True
