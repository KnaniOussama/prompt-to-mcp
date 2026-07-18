"""Shared test fixtures. All tests are fully offline, with no network."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _plain_cli_console():
    """Render the CLI to deterministic plaintext (no ANSI) during tests.

    Under click's CliRunner, rich sometimes decides its captured stream IS a
    terminal and emits colour/style escapes. That inserts a reset code inside
    phrases like ``\\x1b[1mNaive tool count:\\x1b[0m 6``, so a literal substring
    assertion on ``"Naive tool count: 6"`` flakes depending on the invoking
    terminal. Forcing a plain, fixed-width console makes CLI-rendering tests
    deterministic. Production behaviour is untouched (the real CLI still
    auto-detects colour and width).
    """
    from rich.console import Console

    import prompt_to_mcp.cli as cli

    original = cli.console
    cli.console = Console(width=200, force_terminal=False, no_color=True)
    try:
        yield
    finally:
        cli.console = original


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
