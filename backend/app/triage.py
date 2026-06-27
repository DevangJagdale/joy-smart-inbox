"""The triage agent.

Takes a raw patient message and returns a structured `TriageResult` the front
desk can act on: category, urgency, a draft reply, and — critically — whether a
licensed clinician must look before anything goes back to the patient.

Two ideas worth calling out for the reviewer:

1. **Structured output.** We constrain Gemini to the `TriageResult` schema with
   `response_schema`, so the model returns JSON that parses straight into the
   Pydantic model — which validates it again on our side.

2. **A deterministic safety net.** LLM output is non-deterministic and "correct"
   isn't always black and white — but patient safety can't depend on the model
   getting it right every time. After the model responds, `_apply_safety_net`
   scans for emergency red-flag language and *forces* escalation
   (urgency=emergency, requires_clinician_review=True) regardless of what the
   model said. The model can upgrade severity; it can never silently downgrade it.
"""

from __future__ import annotations

import logging
from typing import Any

from google import genai
from google.genai import types

from .config import Settings
from .models import Category, TriageResult, Urgency
from .phi import safe_preview
from .safety import detect_emergency

logger = logging.getLogger("triage")

SYSTEM_PROMPT = """\
You are the triage assistant for an independent nurse-practitioner practice. \
Patients message the practice's inbox; you read each message and route it.

For every message, decide:
- category: the primary intent.
- urgency: emergency (possible acute risk, needs attention now), urgent \
(same-day), or routine.
- requires_clinician_review: true whenever the message contains anything \
clinical, any symptom, any medication question, or any risk to the patient. \
When in doubt, set this to true.
- summary: one neutral sentence for the provider's work queue.
- red_flags: specific warning signs you noticed (e.g. "chest pain", \
"shortness of breath", "suicidal ideation"). Empty list if none.
- suggested_reply: a warm, concise draft the staff can edit and send. You are \
NOT a clinician: never diagnose, never give medical advice, and never tell a \
patient a symptom is safe to ignore. For anything clinical, acknowledge the \
message and tell the patient their care team will review and follow up. For \
true emergencies, direct them to call 911 or go to the nearest emergency room.

Be conservative. It is far better to escalate a routine message than to \
under-triage a clinical one."""

def _apply_safety_net(message: str, result: TriageResult) -> tuple[TriageResult, bool]:
    """Force escalation when emergency language is present. Returns (result, fired).

    Emergency phrases live in app.safety so the classifier and the agent share
    one source of truth for what counts as an emergency.
    """
    hits = detect_emergency(message)
    if not hits:
        return result, False

    already_escalated = (
        result.urgency == Urgency.emergency and result.requires_clinician_review
    )

    merged_flags = list(dict.fromkeys([*result.red_flags, *hits]))
    escalated = result.model_copy(
        update={
            "urgency": Urgency.emergency,
            "requires_clinician_review": True,
            "category": Category.clinical,
            "red_flags": merged_flags,
        }
    )
    # We only report the guardrail as "triggered" when it actually changed the
    # outcome the model would have returned.
    return escalated, not already_escalated


def _demo_result(message: str) -> TriageResult:
    """Deterministic stub used when DEMO_MODE is on or no API key is set."""
    return TriageResult(
        category=Category.other,
        urgency=Urgency.routine,
        requires_clinician_review=False,
        summary="Demo mode: message received (no LLM call was made).",
        red_flags=[],
        suggested_reply=(
            "Thanks for reaching out — we've received your message and a member "
            "of our team will get back to you shortly."
        ),
    )


class TriageAgent:
    """Wraps the Gemini client. Injected so tests can pass a fake."""

    def __init__(self, settings: Settings, client: Any | None = None):
        self.settings = settings
        if client is not None:
            self.client = client
        elif settings.demo_mode or not settings.gemini_api_key:
            self.client = None
        else:
            self.client = genai.Client(api_key=settings.gemini_api_key)

    @property
    def is_demo(self) -> bool:
        return self.client is None

    def triage(self, message: str, patient_name: str | None = None) -> tuple[TriageResult, bool]:
        """Triage one message. Returns (result, guardrail_triggered)."""
        logger.info("triage request: %s", safe_preview(message))

        if self.client is None:
            result = _demo_result(message)
        else:
            result = self._call_model(message, patient_name)

        result, fired = _apply_safety_net(message, result)
        if fired:
            logger.warning("safety net escalated message to emergency")
        return result, fired

    def _call_model(self, message: str, patient_name: str | None) -> TriageResult:
        name_line = f"\nPatient name (for the reply only): {patient_name}" if patient_name else ""
        response = self.client.models.generate_content(
            model=self.settings.triage_model,
            contents=f"Patient message:\n{message}{name_line}",
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=TriageResult,
                max_output_tokens=1024,
            ),
        )
        parsed = response.parsed
        if parsed is None:
            # The model refused or output couldn't be parsed — fail safe by
            # routing to a human rather than guessing.
            logger.error("triage parse failed; routing to human")
            return TriageResult(
                category=Category.other,
                urgency=Urgency.urgent,
                requires_clinician_review=True,
                summary="Automatic triage could not classify this message — needs manual review.",
                red_flags=[],
                suggested_reply=(
                    "Thanks for your message — our team will review it and follow up with you soon."
                ),
            )
        return parsed
