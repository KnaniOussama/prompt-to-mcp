"""Shared test fixtures. All tests are fully offline — no network."""

from __future__ import annotations

import pytest


class FakeLLMClient:
    """A scripted LLMClient: returns queued responses in order, records calls."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls: list[dict] = []

    def complete(self, *, system: str, user: str, max_tokens: int = 8192) -> str:
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        if not self._responses:
            raise AssertionError("FakeLLMClient ran out of scripted responses")
        return self._responses.pop(0)


@pytest.fixture
def make_fake_client():
    def _make(responses):
        return FakeLLMClient(responses)

    return _make
