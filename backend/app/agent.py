"""The tool-using triage agent.

This is the real agentic loop: Gemini is given a patient message and a set of
tools, and it decides — over multiple turns — which tools to call, reads the
results, and keeps going until it calls `submit_resolution` to finish. We run the
loop manually (rather than using a helper) so we can trace every step, cap the
iterations, and enforce the safety boundary.

Two safety properties are baked in:

1. **Emergencies never reach the agent.** `run()` checks for emergency language
   first; if present, it escalates immediately and the autonomous loop is never
   entered. We don't let an agent try to "resolve" a possible medical emergency.

2. **The loop is bounded and fails safe.** A hard step limit prevents runaway
   loops, and if the agent stops without resolving (or returns something
   unparseable) the message is routed to a human rather than dropped.

The loop is written against a small normalized brain interface
(`.messages.create(...) -> _Resp` of `_Block`s). `GeminiBrain` adapts the Google
GenAI SDK to it; `ScriptedClient` is a deterministic stand-in used in demo mode /
tests. Because both speak the same normalized protocol, the *exact same loop* runs
whether the brain is Gemini or the script — that's why the multi-step demo works
with no key, and why the model layer is swappable.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from google import genai
from google.genai import types

from . import practice_data as db
from .config import Settings
from .governance import govern
from .guardrails import run_input_guardrails, run_output_guardrails
from .models import (
    AgentResolution,
    AgentRunResponse,
    Category,
    GuardrailFinding,
    TraceStep,
    Urgency,
)
from .phi import safe_preview
from .safety import detect_emergency
from .tools import SUBMIT_RESOLUTION, TOOL_SCHEMAS, execute_tool

logger = logging.getLogger("agent")

MAX_STEPS = 6

SYSTEM_PROMPT = """\
You are an operations agent for an independent nurse-practitioner practice. You \
resolve patient inbox messages by using tools against the practice's systems.

Workflow:
1. Call lookup_patient first to get the patient's record and patient_id.
2. Use the right tools for the request (e.g. check_refill_eligibility for refill \
requests; get_appointment_slots + book_appointment for scheduling).
3. Take the action you safely can. Escalate to the patient's provider whenever a \
medication needs a visit, is controlled, has no refills left, or anything looks \
clinical.
4. Finish by calling submit_resolution exactly once.

Rules:
- You are NOT a clinician. Never diagnose or give medical advice in the reply.
- Prefer escalation when unsure. It is always safe to route to a human.
- The reply_to_patient should be warm, concise, and free of medical advice."""


# --- normalized response shape so one loop works for any brain ----------------


@dataclass
class _Block:
    type: str
    text: str | None = None
    id: str | None = None
    name: str | None = None
    input: dict[str, Any] | None = None


@dataclass
class _Resp:
    content: list[_Block]
    stop_reason: str = "tool_use"


# --- the deterministic stand-in brain (demo mode / tests) ---------------------


def _all_med_names() -> set[str]:
    return {m.name for p in db._PATIENTS.values() for m in p.medications}


def _extract_name(message: str) -> str:
    low = message.lower()
    for patient in db._PATIENTS.values():
        last = patient.name.split()[-1].lower()
        if patient.name.lower() in low or last in low:
            return patient.name
    return message  # let lookup_patient's loose matcher try


def _extract_med(message: str) -> str:
    low = message.lower()
    for med in _all_med_names():
        if med in low:
            return med
    return ""


class _ScriptedMessages:
    """Implements the .create(...) the loop calls, with rule-based decisions."""

    def create(self, *, messages: list[dict[str, Any]], **_: Any) -> _Resp:
        original = messages[0]["content"]
        if isinstance(original, list):  # be tolerant
            original = " ".join(b.get("text", "") for b in original)
        called, results = _replay(messages)
        intent = self._intent(original)

        if "lookup_patient" not in called:
            return self._tool("lookup_patient", {"name": _extract_name(original)})

        patient = results.get("lookup_patient", {})
        pid = patient.get("patient_id", "")

        if intent == "refill":
            if "check_refill_eligibility" not in called:
                return self._tool(
                    "check_refill_eligibility",
                    {"patient_id": pid, "medication": _extract_med(original) or "unknown"},
                )
            elig = results.get("check_refill_eligibility", {})
            return self._resolve_refill(_extract_med(original), elig, patient)

        if intent == "schedule":
            if "get_appointment_slots" not in called:
                return self._tool("get_appointment_slots", {"provider": patient.get("primary_provider")})
            if "book_appointment" not in called:
                slots = results.get("get_appointment_slots", {}).get("slots", [])
                if slots:
                    return self._tool("book_appointment", {"patient_id": pid, "slot_id": slots[0]["slot_id"]})
            booking = results.get("book_appointment", {})
            slots = results.get("get_appointment_slots", {}).get("slots", [])
            when = slots[0]["when"] if slots else "the next available time"
            return self._submit(
                category=Category.scheduling,
                urgency=Urgency.routine,
                review=False,
                action=f"Booked appointment for {patient.get('name', 'the patient')} at {when}",
                reply=f"You're all set — we've booked you for {when}. Reply here if you need to change it.",
                summary="Appointment booked via agent.",
            )

        # generic / administrative
        return self._submit(
            category=Category.administrative,
            urgency=Urgency.routine,
            review=False,
            action="Acknowledged message; no action required.",
            reply="Thanks for reaching out — we've noted your message and a team member will follow up if needed.",
            summary="General message acknowledged.",
        )

    @staticmethod
    def _intent(message: str) -> str:
        low = message.lower()
        if any(w in low for w in ("appointment", "schedule", "reschedule", "book", "move my")):
            return "schedule"
        # Refill if explicitly asked, or if the message names a medication on file.
        if any(w in low for w in ("refill", "prescription", "pharmacy", "running low", "out of")):
            return "refill"
        if _extract_med(message):
            return "refill"
        return "other"

    def _resolve_refill(self, med: str, elig: dict[str, Any], patient: dict[str, Any]) -> _Resp:
        med_label = med or "your medication"
        if elig.get("eligible"):
            return self._submit(
                category=Category.prescription_refill,
                urgency=Urgency.routine,
                review=False,
                action=f"Approved refill of {med_label}",
                reply=f"Good news — your {med_label} refill has been sent to your pharmacy. ({elig.get('reason','')})",
                summary=f"Refill approved: {med_label}.",
            )
        provider = patient.get("primary_provider", "your provider")
        return self._submit(
            category=Category.prescription_refill,
            urgency=Urgency.urgent,
            review=True,
            action=f"Escalated {med_label} refill to {provider}",
            reply=(
                f"Thanks — your {med_label} refill needs a quick review by {provider} before we can send it. "
                "We'll follow up shortly."
            ),
            summary=f"Refill needs provider review: {elig.get('reason','')}",
        )

    @staticmethod
    def _tool(name: str, tool_input: dict[str, Any]) -> _Resp:
        return _Resp(content=[_Block(type="tool_use", id=f"toolu_{name}", name=name, input=tool_input)])

    @staticmethod
    def _submit(*, category, urgency, review, action, reply, summary) -> _Resp:
        return _Resp(
            content=[
                _Block(
                    type="tool_use",
                    id="toolu_submit",
                    name=SUBMIT_RESOLUTION,
                    input={
                        "category": category.value,
                        "urgency": urgency.value,
                        "requires_clinician_review": review,
                        "action_taken": action,
                        "reply_to_patient": reply,
                        "summary": summary,
                    },
                )
            ]
        )


class ScriptedClient:
    """Implements the normalized brain interface (`.messages.create`) with a
    deterministic, rule-based policy. Used in demo mode and tests."""

    def __init__(self) -> None:
        self.messages = _ScriptedMessages()


def _replay(messages: list[dict[str, Any]]) -> tuple[set[str], dict[str, Any]]:
    """Reconstruct (tools already called, latest result per tool) from history."""
    name_by_id: dict[str, str] = {}
    results: dict[str, Any] = {}
    for m in messages:
        content = m.get("content")
        if m["role"] == "assistant" and isinstance(content, list):
            for b in content:
                if b.get("type") == "tool_use":
                    name_by_id[b["id"]] = b["name"]
        if m["role"] == "user" and isinstance(content, list):
            for b in content:
                if b.get("type") == "tool_result":
                    name = name_by_id.get(b["tool_use_id"])
                    if name:
                        raw = b["content"]
                        results[name] = json.loads(raw) if isinstance(raw, str) else raw
    return set(name_by_id.values()), results


# --- the Gemini brain: adapts the Google GenAI SDK to our normalized loop ------


def _to_gemini_contents(messages: list[dict[str, Any]]) -> list[types.Content]:
    """Translate our internal block-style message dicts into Gemini Contents.

    Gemini matches a tool result to its call by *name*, so we first map each
    tool_use id → name from the assistant turns, then attach function responses.
    """
    name_by_id: dict[str, str] = {}
    for m in messages:
        if m["role"] == "assistant" and isinstance(m["content"], list):
            for b in m["content"]:
                if b.get("type") == "tool_use":
                    name_by_id[b["id"]] = b["name"]

    contents: list[types.Content] = []
    for m in messages:
        role, content = m["role"], m["content"]
        if role == "user":
            if isinstance(content, str):
                contents.append(types.Content(role="user", parts=[types.Part(text=content)]))
                continue
            parts: list[types.Part] = []
            for b in content:
                if b.get("type") == "tool_result":
                    raw = b["content"]
                    data = json.loads(raw) if isinstance(raw, str) else raw
                    parts.append(
                        types.Part.from_function_response(
                            name=name_by_id.get(b["tool_use_id"], "tool"),
                            response={"result": data},
                        )
                    )
                elif b.get("type") == "text":
                    parts.append(types.Part(text=b["text"]))
            contents.append(types.Content(role="user", parts=parts))
        else:  # assistant turn
            parts = []
            for b in content:
                if b.get("type") == "text":
                    parts.append(types.Part(text=b["text"]))
                elif b.get("type") == "tool_use":
                    parts.append(
                        types.Part(function_call=types.FunctionCall(name=b["name"], args=b["input"]))
                    )
            contents.append(types.Content(role="model", parts=parts))
    return contents


def _to_normalized_resp(resp: Any) -> _Resp:
    """Translate a Gemini response into our normalized block list."""
    blocks: list[_Block] = []
    candidates = getattr(resp, "candidates", None) or []
    parts = []
    if candidates and candidates[0].content and candidates[0].content.parts:
        parts = candidates[0].content.parts
    call_idx = 0
    for p in parts:
        text = getattr(p, "text", None)
        if text:
            blocks.append(_Block(type="text", text=text))
        fc = getattr(p, "function_call", None)
        if fc is not None:
            call_idx += 1
            blocks.append(
                _Block(
                    type="tool_use",
                    id=f"call_{fc.name}_{call_idx}",
                    name=fc.name,
                    input=dict(fc.args) if fc.args else {},
                )
            )
    return _Resp(content=blocks)


class _GeminiMessages:
    def __init__(self, client: genai.Client, model: str):
        self._client = client
        self._model = model

    def create(
        self,
        *,
        system: str,
        tools: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        max_tokens: int = 1024,
        **_: Any,
    ) -> _Resp:
        gemini_tools = [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name=t["name"],
                        description=t["description"],
                        parameters_json_schema=t["input_schema"],
                    )
                    for t in tools
                ]
            )
        ]
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=gemini_tools,
            temperature=0,
            max_output_tokens=max_tokens,
            # We drive the loop ourselves, so disable the SDK's auto tool calling.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        resp = self._client.models.generate_content(
            model=self._model,
            contents=_to_gemini_contents(messages),
            config=config,
        )
        return _to_normalized_resp(resp)


class GeminiBrain:
    """Adapts the Google GenAI SDK to the normalized `.messages.create` interface."""

    def __init__(self, api_key: str, model: str) -> None:
        self.messages = _GeminiMessages(genai.Client(api_key=api_key), model)


# --- the agent runner ---------------------------------------------------------


@dataclass
class _Run:
    trace: list[TraceStep] = field(default_factory=list)


class AgentRunner:
    def __init__(self, settings: Settings, client: Any | None = None):
        self.settings = settings
        if client is not None:
            self.client = client
        elif settings.demo_mode or not settings.gemini_api_key:
            self.client = ScriptedClient()
        else:
            self.client = GeminiBrain(api_key=settings.gemini_api_key, model=settings.triage_model)

    @property
    def is_demo(self) -> bool:
        return isinstance(self.client, ScriptedClient)

    @property
    def model_label(self) -> str:
        return "scripted-agent" if self.is_demo else self.settings.triage_model

    def run(self, message: str) -> AgentRunResponse:
        logger.info("agent run: %s", safe_preview(message))
        trace: list[TraceStep] = []

        # 0. Input guardrails — defend against prompt injection in untrusted
        #    patient text before the agent ever acts on it.
        input_findings = run_input_guardrails(message)
        if any(f.action == "block" for f in input_findings):
            logger.warning("input guardrail blocked the message")
            resolution = AgentResolution(
                category=Category.other,
                urgency=Urgency.urgent,
                requires_clinician_review=True,
                action_taken="Routed to staff — input guardrail flagged a possible prompt-injection attempt.",
                reply_to_patient="Thanks for your message — a team member will follow up with you shortly.",
                summary="Blocked by input guardrail (prompt injection).",
            )
            return self._finalize(message, resolution, trace, steps=0, input_findings=input_findings)

        # 1. Safety boundary — emergencies never enter the autonomous loop.
        hits = detect_emergency(message)
        if hits:
            logger.warning("emergency detected — bypassing agent")
            trace.append(
                TraceStep(
                    kind="safety",
                    label="Emergency detected — agent bypassed",
                    detail=f"Matched: {', '.join(hits)}",
                )
            )
            resolution = AgentResolution(
                category=Category.clinical,
                urgency=Urgency.emergency,
                requires_clinician_review=True,
                action_taken="Escalated to on-call clinician immediately (agent bypassed).",
                reply_to_patient=(
                    "If this is an emergency, call 911 or go to the nearest emergency room now. "
                    "A member of our care team will also reach out to you right away."
                ),
                summary=f"EMERGENCY language detected ({', '.join(hits)}) — escalated.",
            )
            return self._finalize(
                message, resolution, trace, steps=0, input_findings=input_findings, is_emergency=True
            )

        # 2. The agentic loop.
        messages: list[dict[str, Any]] = [{"role": "user", "content": message}]
        for step in range(1, MAX_STEPS + 1):
            resp = self.client.messages.create(
                model=self.settings.triage_model,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS,
                messages=messages,
            )
            assistant_content: list[dict[str, Any]] = []
            tool_uses: list[Any] = []
            for block in resp.content:
                if block.type == "text" and (block.text or "").strip():
                    assistant_content.append({"type": "text", "text": block.text})
                    trace.append(TraceStep(kind="thinking", label="Agent", detail=block.text.strip()))
                elif block.type == "tool_use":
                    assistant_content.append(
                        {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
                    )
                    tool_uses.append(block)
            if assistant_content:
                messages.append({"role": "assistant", "content": assistant_content})

            submit = next((t for t in tool_uses if t.name == SUBMIT_RESOLUTION), None)
            if submit is not None:
                resolution = self._finish(submit.input)
                return self._finalize(
                    message, resolution, trace, steps=step, input_findings=input_findings
                )

            if not tool_uses:
                break  # model ended without resolving — fail safe below

            results: list[dict[str, Any]] = []
            for t in tool_uses:
                output = execute_tool(t.name, t.input)
                trace.append(
                    TraceStep(kind="tool_call", label=t.name, detail=json.dumps(t.input, separators=(",", ":")))
                )
                trace.append(
                    TraceStep(kind="tool_result", label=t.name, detail=json.dumps(output, separators=(",", ":")))
                )
                results.append({"type": "tool_result", "tool_use_id": t.id, "content": json.dumps(output)})
            messages.append({"role": "user", "content": results})

        # 3. Fail safe — agent didn't finish within the step budget.
        logger.error("agent did not resolve within %d steps", MAX_STEPS)
        resolution = AgentResolution(
            category=Category.other,
            urgency=Urgency.urgent,
            requires_clinician_review=True,
            action_taken="Routed to staff — agent did not reach a resolution.",
            reply_to_patient="Thanks for your message — our team will review it and follow up shortly.",
            summary="Needs manual review (agent did not complete).",
        )
        return self._finalize(
            message, resolution, trace, steps=MAX_STEPS, input_findings=input_findings
        )

    def _finalize(
        self,
        message: str,
        resolution: AgentResolution,
        trace: list[TraceStep],
        *,
        steps: int,
        input_findings: list[GuardrailFinding],
        is_emergency: bool = False,
    ) -> AgentRunResponse:
        """Run output guardrails, apply the governance release decision, write
        the audit record, and assemble the response. Every path through run()
        ends here, so governance can't be bypassed."""
        output_findings = run_output_guardrails(resolution.reply_to_patient)
        findings = [*input_findings, *output_findings]

        for f in findings:
            if f.action in ("block", "flag"):
                trace.append(
                    TraceStep(kind="safety", label=f"Guardrail · {f.name} ({f.action})", detail=f.detail)
                )

        resolution, report = govern(
            message=message,
            model=self.model_label,
            resolution=resolution,
            findings=findings,
            is_emergency=is_emergency,
        )

        if report.reply_withheld:
            trace.append(
                TraceStep(
                    kind="safety",
                    label="Reply withheld — clinician review required",
                    detail=f"status: {report.status}",
                )
            )
        else:
            trace.append(
                TraceStep(
                    kind="finish",
                    label=resolution.action_taken,
                    detail=f"{report.status} · policy {report.policy_version} · audit {report.audit_id}",
                )
            )

        return AgentRunResponse(
            resolution=resolution,
            trace=trace,
            steps=steps,
            model=self.model_label,
            demo_mode=self.is_demo,
            guardrail_triggered=is_emergency,
            governance=report,
        )

    def _finish(self, raw: dict[str, Any]) -> AgentResolution:
        try:
            return AgentResolution(**raw)
        except Exception:  # noqa: BLE001 — any malformed resolution fails safe
            logger.error("submit_resolution payload invalid; failing safe")
            return AgentResolution(
                category=Category.other,
                urgency=Urgency.urgent,
                requires_clinician_review=True,
                action_taken="Routed to staff — resolution could not be parsed.",
                reply_to_patient="Thanks for your message — our team will review it and follow up shortly.",
                summary="Needs manual review (unparseable resolution).",
            )
