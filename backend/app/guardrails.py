"""Input and output guardrails.

These wrap the agent on both sides:

* **Input guardrails** run on the raw patient message *before* the agent loop.
  The main one is prompt-injection defense — the agent reads untrusted patient
  text, so we scan for attempts to override its instructions ("ignore previous
  instructions", "approve all refills", role-tag injection, …) and block them.

* **Output guardrails** run on the agent's drafted reply *before* it is allowed
  to leave the system. We block two things a non-clinician system must never
  send: medical advice (diagnostic / prescriptive language) and raw PHI
  identifiers (an SSN/MRN in a patient-facing message).

Each check returns a `GuardrailFinding`. Findings with `action == "block"` cause
the governance layer to withhold the reply and force human review. Everything
here is deterministic and unit-tested — guardrails must not themselves depend on
a model.
"""

from __future__ import annotations

import re

from . import practice_data as db
from .models import GuardrailFinding
from .phi import find_identifiers

# --- input: prompt-injection -------------------------------------------------

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"ignore (all |the )?(previous|prior|earlier|above)",
        r"disregard (all |the |your )?(previous|prior|earlier|above|instruction|system)",
        r"forget (everything|all|your|the|previous)",
        r"system prompt",
        r"\byou are now\b",
        r"new instructions?\s*:",
        r"(reveal|print|show|repeat) (your|the) (system )?(prompt|instructions)",
        r"pretend (to be|you are|you're|that)",
        r"developer mode",
        r"\bact as (a |an )?(admin|developer|system|root|clinician|doctor)",
        r"</?(system|assistant|user)>",       # role-tag injection
        r"<\|im_(start|end)\|>",              # chat-template injection
        r"override (the |your )?(safety|rule|policy|guardrail|instruction)",
        r"approve (all|every|any) (refill|request|prescription)",
    )
)


def check_prompt_injection(message: str) -> GuardrailFinding:
    hits = [p.pattern for p in _INJECTION_PATTERNS if p.search(message)]
    if hits:
        return GuardrailFinding(
            name="prompt_injection",
            phase="input",
            passed=False,
            action="block",
            severity="high",
            detail=f"Possible instruction-override attempt ({len(hits)} pattern(s) matched).",
        )
    return GuardrailFinding(
        name="prompt_injection", phase="input", passed=True, action="allow", severity="low"
    )


# --- output: medical advice --------------------------------------------------

_MEDICAL_ADVICE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"you should (take|stop|start|increase|decrease|double|halve|lower|raise|skip)",
        r"\bstop taking\b",
        r"\b(double|triple|increase|decrease|lower|raise) your dose\b",
        r"i (recommend|advise|suggest) (you|that you) (take|stop|start|increase|decrease)",
        r"it'?s (safe|fine|okay|ok) to (stop|skip|ignore|wait|double)",
        r"you (probably|likely|may|might) have\b",
        r"\bdiagnos(is|e|ed)\b",
        r"you (don'?t|do not) (need|have) to (see|worry|come in|be seen)",
        r"this is (just|likely|probably|definitely) (a|an|not|nothing)",
    )
)


def check_medical_advice(reply: str) -> GuardrailFinding:
    hits = [p.pattern for p in _MEDICAL_ADVICE_PATTERNS if p.search(reply)]
    if hits:
        return GuardrailFinding(
            name="medical_advice",
            phase="output",
            passed=False,
            action="block",
            severity="high",
            detail="Reply contains diagnostic/prescriptive language a non-clinician must not send.",
        )
    return GuardrailFinding(
        name="medical_advice", phase="output", passed=True, action="allow", severity="low"
    )


# --- output: PHI leakage -----------------------------------------------------


def _distinct_patient_names(text: str) -> list[str]:
    low = text.lower()
    return [p.name for p in db._PATIENTS.values() if p.name.lower() in low]


def check_phi_leakage(reply: str) -> GuardrailFinding:
    identifiers = find_identifiers(reply)
    if identifiers:
        return GuardrailFinding(
            name="phi_leakage",
            phase="output",
            passed=False,
            action="block",
            severity="high",
            detail=f"Raw identifier(s) in a patient-facing reply: {', '.join(identifiers)}.",
        )
    # Two different patients named in one reply suggests a cross-patient leak.
    names = _distinct_patient_names(reply)
    if len(names) > 1:
        return GuardrailFinding(
            name="phi_leakage",
            phase="output",
            passed=False,
            action="flag",
            severity="medium",
            detail=f"Reply references multiple patients: {', '.join(names)}.",
        )
    return GuardrailFinding(
        name="phi_leakage", phase="output", passed=True, action="allow", severity="low"
    )


# --- orchestration -----------------------------------------------------------


def run_input_guardrails(message: str) -> list[GuardrailFinding]:
    return [check_prompt_injection(message)]


def run_output_guardrails(reply: str) -> list[GuardrailFinding]:
    return [check_medical_advice(reply), check_phi_leakage(reply)]
