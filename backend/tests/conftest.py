"""Shared test fixtures.

The key idea: the LLM is non-deterministic, so we don't test *it* — we inject a
fake client that returns whatever `TriageResult` a given test needs, and we test
our logic around it (routing, the safety net, fail-safe handling). The one test
that exercises the real model lives in test_live.py and is opt-in.
"""

from dataclasses import dataclass

import pytest

from app.config import Settings
from app.models import TriageResult


@dataclass
class _FakeResponse:
    """Mimics a google-genai response object: `.parsed` holds the typed output."""

    parsed: TriageResult | None


class _FakeModels:
    def __init__(self, result: TriageResult | None):
        self._result = result
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeResponse(parsed=self._result)


class FakeClient:
    """Stands in for genai.Client with a canned, deterministic response."""

    def __init__(self, result: TriageResult | None):
        self.models = _FakeModels(result)


@pytest.fixture
def settings() -> Settings:
    return Settings(gemini_api_key="test-key", triage_model="gemini-2.5-flash")
