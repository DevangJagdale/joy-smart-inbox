"""Pydantic schemas — the contract between the LLM, the API, and the UI.

The triage schema is the single source of truth. We hand it to Claude as a
structured-output format (so the model is *constrained* to return valid JSON),
and FastAPI uses the same models to validate requests and document responses.
"""

from enum import Enum

from pydantic import BaseModel, Field


class Category(str, Enum):
    clinical = "clinical"
    prescription_refill = "prescription_refill"
    billing = "billing"
    scheduling = "scheduling"
    administrative = "administrative"
    other = "other"


class Urgency(str, Enum):
    emergency = "emergency"  # needs attention now — possible acute clinical risk
    urgent = "urgent"        # same-day clinician attention
    routine = "routine"      # handle in the normal queue


class TriageResult(BaseModel):
    """What the triage agent produces for a single patient message."""

    category: Category = Field(description="Primary intent of the message.")
    urgency: Urgency = Field(description="How quickly this needs a human.")
    requires_clinician_review: bool = Field(
        description="True when anything clinical or risky must reach a licensed "
        "provider before a reply is sent."
    )
    summary: str = Field(
        description="One-sentence summary for the provider's queue.",
    )
    red_flags: list[str] = Field(
        default_factory=list,
        description="Specific clinical warning signs detected, if any.",
    )
    suggested_reply: str = Field(
        description="A draft reply the provider can edit and send. Never gives "
        "medical advice — defers clinical questions to the care team.",
    )


class TriageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)
    patient_name: str | None = Field(
        default=None,
        description="Optional. Only used to personalize the draft reply; never logged.",
    )


class TriageResponse(BaseModel):
    result: TriageResult
    model: str = Field(description="Model that produced the result.")
    guardrail_triggered: bool = Field(
        description="True if a deterministic safety rule overrode the model's "
        "urgency/review decision.",
    )
    demo_mode: bool = Field(
        description="True if this response was a deterministic stub (no LLM call).",
    )


# ---------------------------------------------------------------------------
# Agent (tool-using) models
# ---------------------------------------------------------------------------


class AgentResolution(BaseModel):
    """The agent's final, structured answer after it finishes its tool loop."""

    category: Category
    urgency: Urgency
    requires_clinician_review: bool
    action_taken: str = Field(description="What the agent actually did or escalated.")
    reply_to_patient: str = Field(description="Draft reply for staff to send. No medical advice.")
    summary: str = Field(description="One line for the provider's work queue.")


class TraceStep(BaseModel):
    """One observable step in the agent's run — the transparency layer."""

    kind: str = Field(description="thinking | tool_call | tool_result | safety | finish")
    label: str
    detail: str = ""


# ---------------------------------------------------------------------------
# Governance & guardrails models
# ---------------------------------------------------------------------------


class GuardrailFinding(BaseModel):
    """The result of a single guardrail check, input or output."""

    name: str = Field(description="Which guardrail, e.g. 'prompt_injection'.")
    phase: str = Field(description="input | output")
    passed: bool
    action: str = Field(description="allow | flag | block")
    severity: str = Field(description="low | medium | high")
    detail: str = ""


class GovernanceReport(BaseModel):
    """How the run was governed: the guardrail findings and the release decision.

    `status` is the disposition of the agent's reply:
      - auto_send            — low-risk, reply may go out as drafted
      - needs_human_approval — a human must approve before the reply sends
      - escalated            — routed to a clinician (e.g. emergency)
      - blocked              — a guardrail withheld the reply entirely
    """

    status: str
    reply_withheld: bool = Field(description="True if a guardrail suppressed the drafted reply.")
    policy_version: str
    audit_id: str
    findings: list[GuardrailFinding] = Field(default_factory=list)


class AuditRecord(BaseModel):
    """One append-only audit-log entry. PHI is redacted before it lands here."""

    audit_id: str
    timestamp: str
    model: str
    input_preview: str = Field(description="Redacted, truncated message preview.")
    category: Category
    urgency: Urgency
    action_taken: str
    requires_clinician_review: bool
    status: str
    blocked_by: list[str] = Field(default_factory=list)


class AgentRunResponse(BaseModel):
    resolution: AgentResolution
    trace: list[TraceStep]
    steps: int = Field(description="Number of model turns taken.")
    model: str
    demo_mode: bool
    guardrail_triggered: bool = Field(
        description="True if the deterministic safety net escalated before/around the agent.",
    )
    governance: GovernanceReport
