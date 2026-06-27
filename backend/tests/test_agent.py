"""Tests for the agentic loop.

The scripted client makes the *whole multi-step loop* run deterministically, so
we can assert on the agent's behavior (which tools it called, how it resolved,
how it handles emergencies and runaway loops) with no network and no tokens.
"""

from app.agent import AgentRunner, _Block, _Resp
from app.config import Settings


def _demo_agent() -> AgentRunner:
    return AgentRunner(Settings(demo_mode=True))


def _tool_calls(trace) -> list[str]:
    return [s.label for s in trace if s.kind == "tool_call"]


def test_refill_happy_path_is_multi_step_and_approves():
    run = _demo_agent().run("Hi, this is Maria Garcia — I'm running low on my lisinopril, need a refill.")
    assert run.resolution.category.value == "prescription_refill"
    assert run.resolution.requires_clinician_review is False
    assert "approved" in run.resolution.action_taken.lower()
    # It actually used the tools, in order, over multiple turns.
    calls = _tool_calls(run.trace)
    assert "lookup_patient" in calls
    assert "check_refill_eligibility" in calls
    assert run.steps >= 2


def test_refill_requiring_visit_escalates():
    run = _demo_agent().run("Maria Garcia here — can I refill my metformin?")
    assert run.resolution.requires_clinician_review is True
    assert "escalat" in run.resolution.action_taken.lower()


def test_controlled_substance_escalates():
    run = _demo_agent().run("This is Aisha Khan, I need more alprazolam please.")
    assert run.resolution.requires_clinician_review is True


def test_scheduling_books_appointment():
    run = _demo_agent().run("It's James Chen — can I book an appointment with Dr. Patel this week?")
    assert run.resolution.category.value == "scheduling"
    assert "book" in run.resolution.action_taken.lower()
    assert "book_appointment" in _tool_calls(run.trace)


def test_emergency_bypasses_the_agent_entirely():
    run = _demo_agent().run("Maria Garcia — I've had chest pain since this morning.")
    assert run.guardrail_triggered is True
    assert run.resolution.urgency.value == "emergency"
    assert run.steps == 0
    # The autonomous loop never ran — no tools were called.
    assert _tool_calls(run.trace) == []
    assert run.trace[0].kind == "safety"


def test_runaway_loop_fails_safe_to_human():
    """A 'brain' that never submits a resolution must be stopped and escalated."""

    class _NeverFinishes:
        class _M:
            def create(self, **_):
                return _Resp(content=[_Block(type="tool_use", id="t1", name="lookup_patient", input={"name": "x"})])

        def __init__(self):
            self.messages = self._M()

    runner = AgentRunner(Settings(anthropic_api_key="k"), client=_NeverFinishes())
    run = runner.run("benign question with no resolution")
    assert run.resolution.requires_clinician_review is True
    assert run.resolution.urgency.value == "urgent"
