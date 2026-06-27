"""A tiny in-memory 'practice management system' the agent's tools read from.

In a real product these would be calls to an EHR / scheduling / billing API.
Here it's deterministic, hardcoded data so the agent, the tests, and the eval
harness all behave reproducibly. Dates are fixed (not computed from "now") so
eligibility logic is stable in tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Reference "today" for the dataset. Fixed so tests are deterministic.
TODAY = "2026-06-26"


@dataclass(frozen=True)
class Medication:
    name: str
    last_fill_date: str
    refills_remaining: int
    requires_visit: bool  # e.g. controlled substances / overdue monitoring
    controlled: bool = False


@dataclass(frozen=True)
class Patient:
    patient_id: str
    name: str
    primary_provider: str
    medications: list[Medication] = field(default_factory=list)
    allergies: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Slot:
    slot_id: str
    provider: str
    when: str


# Keyed by lowercased name for easy fuzzy-ish lookup in the demo.
_PATIENTS: dict[str, Patient] = {
    "maria garcia": Patient(
        patient_id="P001",
        name="Maria Garcia",
        primary_provider="Dr. Lee",
        medications=[
            Medication("lisinopril", "2026-05-01", refills_remaining=2, requires_visit=False),
            Medication("metformin", "2026-01-10", refills_remaining=0, requires_visit=True),
        ],
        allergies=["penicillin"],
    ),
    "james chen": Patient(
        patient_id="P002",
        name="James Chen",
        primary_provider="Dr. Patel",
        medications=[
            Medication("atorvastatin", "2026-06-02", refills_remaining=3, requires_visit=False),
            Medication("sertraline", "2026-03-15", refills_remaining=0, requires_visit=True),
        ],
        allergies=[],
    ),
    "aisha khan": Patient(
        patient_id="P003",
        name="Aisha Khan",
        primary_provider="Dr. Lee",
        medications=[
            Medication("albuterol", "2026-04-20", refills_remaining=1, requires_visit=False),
            Medication("alprazolam", "2026-06-01", refills_remaining=0, requires_visit=True, controlled=True),
        ],
        allergies=["sulfa"],
    ),
}

_SLOTS: list[Slot] = [
    Slot("S1", "Dr. Lee", "2026-06-29 09:00"),
    Slot("S2", "Dr. Lee", "2026-06-30 14:30"),
    Slot("S3", "Dr. Patel", "2026-07-01 11:00"),
    Slot("S4", "Dr. Patel", "2026-07-02 15:15"),
]

# Mutable record of bookings made this process (so book_appointment has an effect).
_BOOKINGS: dict[str, str] = {}


def find_patient(name: str) -> Patient | None:
    key = name.strip().lower()
    if key in _PATIENTS:
        return _PATIENTS[key]
    # loose contains-match so "Maria" or "garcia" resolves in the demo
    for pkey, patient in _PATIENTS.items():
        if key and (key in pkey or pkey in key):
            return patient
        if key and key in patient.name.lower():
            return patient
    return None


def get_patient_by_id(patient_id: str) -> Patient | None:
    for patient in _PATIENTS.values():
        if patient.patient_id == patient_id:
            return patient
    return None


def find_medication(patient: Patient, drug: str) -> Medication | None:
    key = drug.strip().lower()
    for med in patient.medications:
        if key and (key in med.name or med.name in key):
            return med
    return None


def open_slots(provider: str | None, within_days: int = 14) -> list[Slot]:
    return [s for s in _SLOTS if provider is None or provider.lower() in s.provider.lower()]


def book(patient_id: str, slot_id: str) -> bool:
    if any(s.slot_id == slot_id for s in _SLOTS):
        _BOOKINGS[slot_id] = patient_id
        return True
    return False
