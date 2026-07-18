"""Runner tests: fake LLM + a handmade in-process FastMCP server, no network."""

from __future__ import annotations

import json

import pytest
from fastmcp import FastMCP

from mcp_distill.evalrun import (
    BuiltServer,
    HarnessError,
    neutral_tools,
    run_trial,
)
from mcp_distill.evalspec import Check, Scenario, Success
from mcp_distill.llm import ChatResponse, ToolCallRequest


# --- fakes ------------------------------------------------------------------


class FakeChatLLM:
    """Scripts a sequence of ChatResponse turns (or exceptions to raise)."""

    model = "fake-model"

    def __init__(self, responses, judge_reply='{"pass": true, "reason": "ok"}'):
        self._responses = list(responses)
        self._judge_reply = judge_reply
        self.chat_calls = 0

    def chat(self, *, system, turns, tools, max_tokens=4096):
        self.chat_calls += 1
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def complete(self, *, system, user, max_tokens=8192):
        return self._judge_reply


def tiny_server() -> FastMCP:
    mcp = FastMCP("tiny")

    @mcp.tool
    def get_language(repo: str) -> str:
        """Return the primary language of a repo."""
        return json.dumps({"repo": repo, "language": "Python"})

    return mcp


def _tool_call(name, args, intok=100, outtok=10):
    return ChatResponse(
        text=None,
        tool_calls=[ToolCallRequest(id="c1", name=name, arguments=args)],
        input_tokens=intok,
        output_tokens=outtok,
        stop_reason="tool_use",
    )


def _final(text, intok=50, outtok=20):
    return ChatResponse(
        text=text,
        tool_calls=[],
        input_tokens=intok,
        output_tokens=outtok,
        stop_reason="end_turn",
    )


def _built():
    return BuiltServer(label="distilled", mcp=tiny_server())


def _scenario(checks, mode="all", max_steps=5):
    return Scenario(
        id="lang",
        prompt="What language is used?",
        max_steps=max_steps,
        success=Success(mode=mode, checks=checks),
    )


# --- happy path -------------------------------------------------------------


def test_tool_then_final_answer(tmp_path):
    llm = FakeChatLLM(
        [
            _tool_call("get_language", {"repo": "python/cpython"}, intok=100, outtok=10),
            _final("The primary language is Python.", intok=120, outtok=8),
        ]
    )
    scenario = _scenario([Check(kind="contains", value="Python")])
    res = run_trial(
        _built(),
        llm,
        scenario,
        trial=0,
        max_output_tokens=256,
        tool_cap=None,
        transcript_dir=tmp_path / "transcripts",
    )
    assert res.outcome == "completed"
    assert res.success is True
    assert res.tool_calls == 1
    assert res.steps == 2
    assert res.input_tokens == 220
    assert res.output_tokens == 18
    assert res.hit_max_steps is False
    assert "Python" in res.final_answer

    # transcript: one tool event + one final-answer event
    tpath = tmp_path / "transcripts" / res.transcript_path
    events = [json.loads(line) for line in tpath.read_text(encoding="utf-8").splitlines()]
    assert events[0]["tool"] == "get_language"
    assert "python/cpython" in events[0]["args"]
    assert "Python" in events[0]["result"]
    assert "final_answer" in events[-1]


def test_failed_checks_still_completed(tmp_path):
    llm = FakeChatLLM([_final("It is written in Rust.")])
    scenario = _scenario([Check(kind="contains", value="Python")])
    res = run_trial(
        _built(), llm, scenario, trial=0, max_output_tokens=256,
        tool_cap=None, transcript_dir=tmp_path,
    )
    assert res.outcome == "completed"
    assert res.success is False


# --- max steps cutoff -------------------------------------------------------


def test_max_steps_cutoff(tmp_path):
    # The model keeps calling tools and never gives a final answer.
    llm = FakeChatLLM(
        [
            _tool_call("get_language", {"repo": "a"}),
            _tool_call("get_language", {"repo": "b"}),
        ]
    )
    scenario = _scenario([Check(kind="contains", value="Python")], max_steps=2)
    res = run_trial(
        _built(), llm, scenario, trial=0, max_output_tokens=256,
        tool_cap=None, transcript_dir=tmp_path,
    )
    assert res.outcome == "completed"
    assert res.hit_max_steps is True
    assert res.steps == 2
    assert res.tool_calls == 2
    assert res.final_answer == ""
    assert res.success is False


# --- provider error ---------------------------------------------------------


def test_provider_error_path(tmp_path):
    llm = FakeChatLLM([RuntimeError("context length exceeded: 374000 tokens")])
    scenario = _scenario([Check(kind="contains", value="Python")])
    res = run_trial(
        _built(), llm, scenario, trial=0, max_output_tokens=256,
        tool_cap=None, transcript_dir=tmp_path,
    )
    assert res.outcome == "provider_error"
    assert "context length exceeded" in res.error
    assert res.success is False
    assert res.tool_calls == 0


# --- harness error (judge blows up) ----------------------------------------


def test_harness_error_on_judge_failure(tmp_path):
    llm = FakeChatLLM([_final("Some answer.")])
    scenario = _scenario([Check(kind="judge", rubric="anything")])

    def exploding_judge(rubric, prompt, answer):
        raise ValueError("judge backend unavailable")

    res = run_trial(
        _built(), llm, scenario, trial=0, max_output_tokens=256,
        tool_cap=None, transcript_dir=tmp_path, judge=exploding_judge,
    )
    assert res.outcome == "harness_error"
    assert "judge" in res.error.lower()


# --- tool error is fed back, agent recovers (robustness) --------------------


def test_tool_error_is_recoverable(tmp_path):
    # First call a nonexistent tool (fastmcp returns is_error), then answer.
    llm = FakeChatLLM(
        [
            _tool_call("no_such_tool", {}),
            _final("Recovered: the language is Python."),
        ]
    )
    scenario = _scenario([Check(kind="contains", value="Python")])
    res = run_trial(
        _built(), llm, scenario, trial=0, max_output_tokens=256,
        tool_cap=None, transcript_dir=tmp_path,
    )
    # A bad tool call does NOT crash the trial; the agent recovers.
    assert res.outcome == "completed"
    assert res.success is True
    assert res.tool_calls == 1


# --- tool cap ---------------------------------------------------------------


def test_neutral_tools_shape():
    import asyncio
    from fastmcp import Client

    async def _list():
        async with Client(tiny_server()) as c:
            return await c.list_tools()

    tools = neutral_tools(asyncio.run(_list()))
    assert tools[0]["name"] == "get_language"
    assert tools[0]["input_schema"]["properties"]["repo"]["type"] == "string"
