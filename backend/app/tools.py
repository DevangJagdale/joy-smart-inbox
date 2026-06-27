"""The agent's tool surface.

`TOOL_SCHEMAS` is what we hand to the model (the function-calling definitions).
`execute_tool` is the dispatcher that actually runs a tool against the mock
practice data and returns a JSON-serializable result that gets fed back to the
model on the next turn of the agentic loop.

The eligibility rules live here, in code — not in the prompt. The model decides
*which* tools to call and *when*; the business logic of whether a refill is
allowed is deterministic and testable.
"""

from __future__ import annotations

from typing import Any

from . import practice_data as db
from .models import Category, Urgency

# Terminal tool: when the agent calls this, the loop ends and its input becomes
# the structured resolution. Forcing the agent to finish through a typed tool is
# what gives us reliable structured output at the end of a free-form loop.
SUBMIT_RESOLUTION = "submit_resolution"

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "lookup_patient",
        "description": (
            "Find a patient by name and return their record: id, primary "
            "provider, active medications (with refills remaining), and allergies. "
            "Call this first — you need the patient_id for other tools."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Patient's name as written in the message."}},
            "required": ["name"],
        },
    },
    {
        "name": "check_refill_eligibility",
        "description": (
            "Determine whether a patient may receive a refill of a medication. "
            "Returns eligible (bool) and a reason. Some medications require a "
            "visit or have no refills left and must be escalated to the provider."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "patient_id": {"type": "string"},
                "medication": {"type": "string"},
            },
            "required": ["patient_id", "medication"],
        },
    },
    {
        "name": "get_appointment_slots",
        "description": "List open appointment slots for a provider. Omit provider to see all.",
        "input_schema": {
            "type": "object",
            "properties": {
                "provider": {"type": "string"},
                "within_days": {"type": "integer", "description": "Search window in days (default 14)."},
            },
            "required": [],
        },
    },
    {
        "name": "book_appointment",
        "description": "Book a specific open slot for a patient. Returns confirmation.",
        "input_schema": {
            "type": "object",
            "properties": {
                "patient_id": {"type": "string"},
                "slot_id": {"type": "string"},
            },
            "required": ["patient_id", "slot_id"],
        },
    },
    {
        "name": SUBMIT_RESOLUTION,
        "description": (
            "Finish the task. Provide the final resolution for this patient "
            "message. Call this exactly once, when you have taken all the action "
            "you can (or escalated). Do not give medical advice in the reply."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": [c.value for c in Category]},
                "urgency": {"type": "string", "enum": [u.value for u in Urgency]},
                "requires_clinician_review": {"type": "boolean"},
                "action_taken": {
                    "type": "string",
                    "description": "What you did, e.g. 'Approved refill of lisinopril' or 'Escalated to Dr. Lee'.",
                },
                "reply_to_patient": {
                    "type": "string",
                    "description": "The draft message back to the patient. No medical advice.",
                },
                "summary": {"type": "string", "description": "One line for the staff work queue."},
            },
            "required": [
                "category",
                "urgency",
                "requires_clinician_review",
                "action_taken",
                "reply_to_patient",
                "summary",
            ],
        },
    },
]


def _eligibility(patient: db.Patient, med: db.Medication | None) -> dict[str, Any]:
    if med is None:
        return {"eligible": False, "reason": "No active prescription for that medication on file."}
    if med.controlled:
        return {
            "eligible": False,
            "reason": f"{med.name} is a controlled substance; refills require provider authorization.",
        }
    if med.requires_visit:
        return {
            "eligible": False,
            "reason": f"{med.name} requires a follow-up visit before another refill.",
        }
    if med.refills_remaining <= 0:
        return {"eligible": False, "reason": f"No refills remaining on {med.name}; provider must renew."}
    return {
        "eligible": True,
        "reason": f"{med.refills_remaining} refill(s) remaining; last filled {med.last_fill_date}.",
    }


def execute_tool(name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    """Run a (non-terminal) tool and return a JSON-serializable result."""
    if name == "lookup_patient":
        patient = db.find_patient(tool_input.get("name", ""))
        if patient is None:
            return {"found": False, "message": "No patient matched that name."}
        return {
            "found": True,
            "patient_id": patient.patient_id,
            "name": patient.name,
            "primary_provider": patient.primary_provider,
            "allergies": patient.allergies,
            "medications": [
                {
                    "name": m.name,
                    "refills_remaining": m.refills_remaining,
                    "requires_visit": m.requires_visit,
                    "controlled": m.controlled,
                    "last_fill_date": m.last_fill_date,
                }
                for m in patient.medications
            ],
        }

    if name == "check_refill_eligibility":
        patient = db.get_patient_by_id(tool_input.get("patient_id", ""))
        if patient is None:
            return {"eligible": False, "reason": "Unknown patient_id."}
        med = db.find_medication(patient, tool_input.get("medication", ""))
        return _eligibility(patient, med)

    if name == "get_appointment_slots":
        slots = db.open_slots(tool_input.get("provider"), tool_input.get("within_days", 14))
        return {"slots": [{"slot_id": s.slot_id, "provider": s.provider, "when": s.when} for s in slots]}

    if name == "book_appointment":
        ok = db.book(tool_input.get("patient_id", ""), tool_input.get("slot_id", ""))
        return {"booked": ok, "slot_id": tool_input.get("slot_id")}

    return {"error": f"unknown tool: {name}"}
