"""PHI redaction is deterministic, so it gets ordinary, strict unit tests."""

from app.phi import redact, safe_preview


def test_redacts_email():
    assert redact("reach me at jane.doe@example.com") == "reach me at [EMAIL]"


def test_redacts_phone_formats():
    for raw in ["(555) 123-4567", "555-123-4567", "+1 555 123 4567"]:
        assert "[PHONE]" in redact(raw)


def test_redacts_ssn_and_mrn_and_dob():
    assert "[SSN]" in redact("ssn 123-45-6789")
    assert "[MRN]" in redact("MRN: 998877")
    assert "[DOB]" in redact("dob 03/14/1985")


def test_safe_preview_truncates():
    preview = safe_preview("a" * 200, limit=10)
    assert preview == "a" * 10 + "…"


def test_clean_text_is_untouched():
    assert redact("I need to reschedule my appointment") == "I need to reschedule my appointment"
