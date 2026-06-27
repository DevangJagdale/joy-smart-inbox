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
class _FakeParsed:
    parsed_output: TriageResult | None
    stop_reason: str = "end_turn"


class FakeMessages:
    def __init__(self, result: TriageResult | None):
        self._result = result
        self.calls: list[dict] = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeParsed(parsed_output=self._result)


class FakeClient:
    """Stands in for anthropic.Anthropic with a canned, deterministic response."""

    def __init__(self, result: TriageResult | None):
        self.messages = FakeMessages(result)


@pytest.fixture
def settings() -> Settings:
    return Settings(anthropic_api_key="test-key", triage_model="claude-haiku-4-5")
