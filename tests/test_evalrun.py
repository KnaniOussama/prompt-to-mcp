"""Runner tests: fake LLM + a handmade in-process FastMCP server, no network."""

from __future__ import annotations

import json

import pytest
from fastmcp import FastMCP

from prompt_to_mcp.evalrun import (
    BackoffPolicy,
    BuiltServer,
    HarnessError,
    ProviderError,
    chat_with_backoff,
    context_guard_message,
    is_rate_limit_error,
    neutral_tools,
    parse_retry_delay,
    run_trial,
)
from prompt_to_mcp.evalspec import Check, Scenario, Success
from prompt_to_mcp.llm import ChatResponse, ToolCallRequest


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


# --- 429 backoff logic (fake clock, no real waiting) ------------------------


class _StatusError(Exception):
    """Mimics an SDK error that carries an HTTP status code."""

    def __init__(self, message, status_code):
        super().__init__(message)
        self.status_code = status_code


class RateLimitError(Exception):
    """Name-based detection: any *RateLimit* exception class is a 429."""


class _ScriptedChatLLM:
    """chat() raises/returns a scripted sequence; records how it was called."""

    model = "fake"

    def __init__(self, sequence):
        self._seq = list(sequence)
        self.calls = 0

    def chat(self, *, system, turns, tools, max_tokens=4096):
        self.calls += 1
        item = self._seq.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _fake_sleep():
    slept = []
    return slept, (lambda s: slept.append(s))


def test_is_rate_limit_error_detection():
    assert is_rate_limit_error(RuntimeError("Error code: 429 - quota exceeded"))
    assert is_rate_limit_error(_StatusError("boom", 429))
    assert is_rate_limit_error(RateLimitError("slow down"))
    assert is_rate_limit_error(RuntimeError("RESOURCE_EXHAUSTED: check your plan"))
    # NON-429 provider errors must NOT be treated as rate limits.
    assert not is_rate_limit_error(RuntimeError("context length exceeded: 414000 tokens"))
    assert not is_rate_limit_error(_StatusError("bad request", 400))


def test_parse_retry_delay_shapes():
    assert parse_retry_delay(RuntimeError("... 'retryDelay': '31s' ...")) == 31.0
    assert parse_retry_delay(RuntimeError("retry_delay { seconds: 12 }")) == 12.0
    assert parse_retry_delay(RuntimeError("please try again in 7s")) == 7.0
    assert parse_retry_delay(RuntimeError("no delay mentioned here")) is None


def test_backoff_retries_then_succeeds():
    llm = _ScriptedChatLLM(
        [
            RuntimeError("Error code: 429"),
            RuntimeError("Error code: 429"),
            _final("done"),
        ]
    )
    slept, sleep = _fake_sleep()
    resp = chat_with_backoff(
        llm, system="s", turns=[], tools=[], max_tokens=64,
        policy=BackoffPolicy(delays=(15.0, 30.0, 60.0)), sleep=sleep,
    )
    assert resp.text == "done"
    assert llm.calls == 3
    # Two backoff waits, following the exponential schedule.
    assert slept == [15.0, 30.0]


def test_backoff_uses_suggested_delay_capped():
    llm = _ScriptedChatLLM(
        [
            RuntimeError("429: 'retryDelay': '9s'"),
            RuntimeError("429: 'retryDelay': '9999s'"),  # capped
            _final("ok"),
        ]
    )
    slept, sleep = _fake_sleep()
    chat_with_backoff(
        llm, system="s", turns=[], tools=[], max_tokens=64,
        policy=BackoffPolicy(cap=120.0), sleep=sleep,
    )
    assert slept == [9.0, 120.0]


def test_backoff_gives_up_after_max_attempts():
    llm = _ScriptedChatLLM([RuntimeError("Error code: 429")] * 5)
    slept, sleep = _fake_sleep()
    with pytest.raises(ProviderError) as ei:
        chat_with_backoff(
            llm, system="s", turns=[], tools=[], max_tokens=64,
            policy=BackoffPolicy(max_attempts=4, delays=(15.0, 30.0, 60.0)), sleep=sleep,
        )
    assert "gave up after 4 attempts" in str(ei.value)
    assert llm.calls == 4  # 1 initial + 3 retries
    assert slept == [15.0, 30.0, 60.0]


class _ScriptedCompleteLLM:
    """complete() raises/returns a scripted sequence."""

    model = "fake"

    def __init__(self, sequence):
        self._seq = list(sequence)
        self.calls = 0

    def complete(self, *, system, user, max_tokens=8192):
        self.calls += 1
        item = self._seq.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_complete_backoff_retries_then_succeeds():
    from prompt_to_mcp.evalrun import complete_with_backoff

    llm = _ScriptedCompleteLLM(
        [RuntimeError("Error code: 429"), '{"pass": true, "reason": "ok"}']
    )
    slept, sleep = _fake_sleep()
    out = complete_with_backoff(
        llm, system="s", user="u", max_tokens=64,
        policy=BackoffPolicy(delays=(15.0,)), sleep=sleep,
    )
    assert out.startswith("{")
    assert llm.calls == 2
    assert slept == [15.0]


def test_non_429_error_is_immediate_no_retry():
    llm = _ScriptedChatLLM([RuntimeError("context length exceeded: 414000 tokens")])
    slept, sleep = _fake_sleep()
    with pytest.raises(ProviderError) as ei:
        chat_with_backoff(
            llm, system="s", turns=[], tools=[], max_tokens=64, sleep=sleep,
        )
    assert "context length exceeded" in str(ei.value)
    assert llm.calls == 1  # no retry
    assert slept == []  # never waited


# --- pre-flight context guard ----------------------------------------------


def test_context_guard_fires_when_tools_exceed_context():
    # The naive GitHub case: tool defs far larger than the model window.
    msg = context_guard_message(414_263, 32_768)
    assert msg is not None
    # Message names BOTH the offending size and the limit, and says it won't run.
    assert "414,263" in msg
    assert "32,768" in msg
    assert "not run" in msg


def test_context_guard_does_not_fire_when_within_context():
    # The distilled GitHub case: ~1,758 tokens comfortably fits 32k.
    assert context_guard_message(1_758, 32_768) is None
    # Exactly at the limit is allowed (<= is fine).
    assert context_guard_message(32_768, 32_768) is None


def test_context_guard_disabled_when_no_context_given():
    # model_context=None means the guard is off; never fires, even for huge servers.
    assert context_guard_message(414_263, None) is None


def test_context_guard_records_provider_error_rows(tmp_path, monkeypatch):
    # End-to-end through run_eval: a distilled server that overflows the given
    # context is refused up front: every trial is a provider_error, and the LLM
    # is NEVER called (guard is pre-flight).
    from prompt_to_mcp import evalrun
    from prompt_to_mcp.evalrun import EvalConfig, run_eval

    built = BuiltServer(label="distilled", mcp=tiny_server())

    def fake_load_generated(server_dir):
        return object(), object(), (lambda: None)

    def fake_build_distilled(server_module):
        return built

    def fake_measure_tools(bs):
        bs.tool_count = 1
        bs.tool_def_tokens = 500_000  # pretend it's enormous

    class ExplodingLLM:
        model = "should-never-be-called"

        def chat(self, **kwargs):
            raise AssertionError("LLM must not be called when the guard fires")

        def complete(self, **kwargs):
            raise AssertionError("judge must not be called when the guard fires")

    monkeypatch.setattr(evalrun, "load_generated", fake_load_generated)
    monkeypatch.setattr(evalrun, "build_distilled", fake_build_distilled)
    monkeypatch.setattr(evalrun, "measure_tools", fake_measure_tools)
    monkeypatch.setattr(evalrun, "auth_from_api_client", lambda *a, **k: evalrun.AuthInfo())

    config = EvalConfig(
        spec={"servers": [{"url": "https://example.test"}]},
        server_dir=str(tmp_path / "server"),
        scenarios=[_scenario([Check(kind="contains", value="Python")])],
        trials=2,
        only="distilled",
        model_context=32_768,
    )
    payload = run_eval(config, ExplodingLLM(), tmp_path / "run")
    rows = payload["results"]
    assert len(rows) == 2  # one per trial
    assert all(r["outcome"] == "provider_error" for r in rows)
    assert all("silently truncate" in r["error"] for r in rows)


def test_neutral_tools_shape():
    import asyncio
    from fastmcp import Client

    async def _list():
        async with Client(tiny_server()) as c:
            return await c.list_tools()

    tools = neutral_tools(asyncio.run(_list()))
    assert tools[0]["name"] == "get_language"
    assert tools[0]["input_schema"]["properties"]["repo"]["type"] == "string"
