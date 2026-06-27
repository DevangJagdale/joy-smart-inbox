"""AI governance: policy, the release decision, and an audit trail.

Guardrails (in `guardrails.py`) detect problems. *Governance* decides what to do
about them and records it. Three pieces:

1. **Policy** — a single, versioned place that says what the agent may do
   autonomously vs. what needs a human. Versioned so every audit entry can be
   traced back to the rules that were in force.

2. **The release decision** — given the agent's resolution plus all guardrail
   findings, decide the disposition of the reply: send it, hold it for a human,
   escalate it, or block it outright. This is the human-in-the-loop gate.

3. **The audit log** — an append-only record of every decision (with PHI
   redacted), so the practice can answer "what did the agent do, and why?" In
   production this would be a write-once store / database; here it's in-memory.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .models import (
    AgentResolution,
    AuditRecord,
    GovernanceReport,
    GuardrailFinding,
    Urgency,
)
from .phi import safe_preview

POLICY_VERSION = "2026-06-26.1"

# Replaces a withheld reply so nothing unsafe is ever sent to the patient.
WITHHELD_REPLY = (
    "Thanks for your message — a member of our care team will review it and "
    "follow up with you directly."
)


@dataclass(frozen=True)
class GovernancePolicy:
    version: str = POLICY_VERSION
    # A reply may auto-send only when it is low-risk: no review needed and not
    # urgent/emergency. Everything else waits for a human.
    auto_send_requires_no_review: bool = True
    # Any blocking guardrail finding withholds the reply entirely.
    block_withholds_reply: bool = True


def decide_release(
    resolution: AgentResolution,
    findings: list[GuardrailFinding],
    *,
    is_emergency: bool = False,
    policy: GovernancePolicy | None = None,
) -> tuple[str, bool]:
    """Return (status, reply_withheld) for a run.

    status ∈ auto_send | needs_human_approval | escalated | blocked
    """
    policy = policy or GovernancePolicy()
    blocking = [f for f in findings if f.action == "block"]

    if blocking and policy.block_withholds_reply:
        return "blocked", True
    if is_emergency:
        return "escalated", False
    high_risk = resolution.requires_clinician_review or resolution.urgency in (
        Urgency.emergency,
        Urgency.urgent,
    )
    if high_risk:
        return "needs_human_approval", False
    return "auto_send", False


# --- audit log ---------------------------------------------------------------


@dataclass
class AuditLog:
    """Append-only, capped, in-memory audit trail. Newest first on read."""

    _records: list[AuditRecord] = field(default_factory=list)
    cap: int = 500

    def record(
        self,
        *,
        message: str,
        model: str,
        resolution: AgentResolution,
        status: str,
        findings: list[GuardrailFinding],
    ) -> AuditRecord:
        rec = AuditRecord(
            audit_id=uuid.uuid4().hex[:8],
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            model=model,
            input_preview=safe_preview(message),  # PHI redacted before storage
            category=resolution.category,
            urgency=resolution.urgency,
            action_taken=resolution.action_taken,
            requires_clinician_review=resolution.requires_clinician_review,
            status=status,
            blocked_by=[f.name for f in findings if f.action == "block"],
        )
        self._records.append(rec)
        if len(self._records) > self.cap:
            self._records = self._records[-self.cap :]
        return rec

    def recent(self, limit: int = 20) -> list[AuditRecord]:
        return list(reversed(self._records[-limit:]))


# A process-wide audit log. In production this is a database / WORM store.
AUDIT_LOG = AuditLog()


def govern(
    *,
    message: str,
    model: str,
    resolution: AgentResolution,
    findings: list[GuardrailFinding],
    is_emergency: bool = False,
    policy: GovernancePolicy | None = None,
) -> tuple[AgentResolution, GovernanceReport]:
    """Apply the release decision, record the audit entry, and (if a guardrail
    blocked the reply) swap in the safe placeholder + force clinician review.

    Returns the (possibly adjusted) resolution and the governance report.
    """
    policy = policy or GovernancePolicy()
    status, reply_withheld = decide_release(
        resolution, findings, is_emergency=is_emergency, policy=policy
    )

    if reply_withheld:
        resolution = resolution.model_copy(
            update={
                "reply_to_patient": WITHHELD_REPLY,
                "requires_clinician_review": True,
            }
        )

    rec = AUDIT_LOG.record(
        message=message,
        model=model,
        resolution=resolution,
        status=status,
        findings=findings,
    )

    report = GovernanceReport(
        status=status,
        reply_withheld=reply_withheld,
        policy_version=policy.version,
        audit_id=rec.audit_id,
        findings=findings,
    )
    return resolution, report
