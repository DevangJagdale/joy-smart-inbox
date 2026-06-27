"""The tools + mock practice data are deterministic — straightforward unit tests."""

from app.tools import execute_tool


def test_lookup_found():
    out = execute_tool("lookup_patient", {"name": "Maria Garcia"})
    assert out["found"] is True
    assert out["patient_id"] == "P001"
    assert any(m["name"] == "lisinopril" for m in out["medications"])


def test_lookup_not_found():
    out = execute_tool("lookup_patient", {"name": "Nobody Here"})
    assert out["found"] is False


def test_eligibility_approved_when_refills_and_no_visit():
    out = execute_tool("check_refill_eligibility", {"patient_id": "P001", "medication": "lisinopril"})
    assert out["eligible"] is True


def test_eligibility_blocked_when_visit_required():
    out = execute_tool("check_refill_eligibility", {"patient_id": "P001", "medication": "metformin"})
    assert out["eligible"] is False
    assert "visit" in out["reason"].lower()


def test_eligibility_blocked_for_controlled():
    out = execute_tool("check_refill_eligibility", {"patient_id": "P003", "medication": "alprazolam"})
    assert out["eligible"] is False
    assert "controlled" in out["reason"].lower()


def test_eligibility_no_prescription():
    out = execute_tool("check_refill_eligibility", {"patient_id": "P001", "medication": "oxycodone"})
    assert out["eligible"] is False


def test_slots_and_booking():
    slots = execute_tool("get_appointment_slots", {"provider": "Dr. Patel"})
    assert slots["slots"]
    first = slots["slots"][0]["slot_id"]
    booked = execute_tool("book_appointment", {"patient_id": "P002", "slot_id": first})
    assert booked["booked"] is True
