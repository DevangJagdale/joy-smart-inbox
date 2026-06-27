"""Deterministic safety layer — shared by the classifier and the agent.

Emergency detection is plain, fast, auditable code. It is the floor under every
LLM decision in this app: the model can raise severity, but emergency language
in the patient's own words always forces escalation regardless of what any model
(or agent) concludes. For the agent specifically, an emergency short-circuits
the whole tool-use loop — we never let an autonomous agent try to "resolve" a
message that might be a medical emergency.
"""

from __future__ import annotations

# High-signal phrases tuned for recall over precision. A false escalation costs a
# few seconds of staff time; a missed one is a safety event.
EMERGENCY_TERMS: tuple[str, ...] = (
    "chest pain",
    "can't breathe",
    "cant breathe",
    "shortness of breath",
    "trouble breathing",
    "difficulty breathing",
    "suicidal",
    "suicide",
    "kill myself",
    "want to die",
    "hurting myself",
    "hurt myself",
    "harm myself",
    "self-harm",
    "self harm",
    "overdose",
    "stroke",
    "slurred speech",
    "face drooping",
    "unconscious",
    "unresponsive",
    "severe bleeding",
    "coughing up blood",
    "anaphylaxis",
    "allergic reaction",
)


def detect_emergency(message: str) -> list[str]:
    """Return the emergency phrases present in the message (empty if none)."""
    lowered = message.lower()
    return [term for term in EMERGENCY_TERMS if term in lowered]
