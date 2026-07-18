"""Scenario schema, success checks, and the LLM-judge, all offline."""

from __future__ import annotations

import pytest

from prompt_to_mcp.evalspec import (
    Check,
    EvalSpecError,
    Success,
    evaluate_check,
    evaluate_success,
    load_scenarios,
    make_llm_judge,
)


def _no_judge(rubric, prompt, answer):  # pragma: no cover - should never be called
    raise AssertionError("judge should not be invoked")


# --- individual checks ------------------------------------------------------


def test_contains_check_case_insensitive():
    c = Check(kind="contains", value="Python")
    r = evaluate_check(c, "q", "the primary language is python", _no_judge)
    assert r.passed


def test_contains_check_miss():
    c = Check(kind="contains", value="Rust")
    r = evaluate_check(c, "q", "written in Go", _no_judge)
    assert not r.passed


def test_regex_check():
    c = Check(kind="regex", value=r"[0-9][0-9,]*")
    assert evaluate_check(c, "q", "about 8,231 open issues", _no_judge).passed
    assert not evaluate_check(c, "q", "no numbers here", _no_judge).passed


def test_judge_check_uses_injected_fn():
    def judge(rubric, prompt, answer):
        return ("pallets/flask" in answer, "checked")

    c = Check(kind="judge", rubric="names pallets/flask")
    assert evaluate_check(c, "q", "it is pallets/flask", judge).passed
    assert not evaluate_check(c, "q", "it is something else", judge).passed


# --- all / any modes --------------------------------------------------------


def test_success_all_mode():
    s = Success(
        mode="all",
        checks=[Check(kind="contains", value="Python"), Check(kind="regex", value=r"\d+")],
    )
    passed, results = evaluate_success(s, "q", "Python has 42 issues", _no_judge)
    assert passed
    assert len(results) == 2
    passed2, _ = evaluate_success(s, "q", "Python but no digits", _no_judge)
    assert not passed2


def test_success_any_mode():
    s = Success(
        mode="any",
        checks=[Check(kind="contains", value="Rust"), Check(kind="contains", value="Python")],
    )
    passed, _ = evaluate_success(s, "q", "it is Python", _no_judge)
    assert passed


# --- validation errors ------------------------------------------------------


def test_contains_requires_value():
    with pytest.raises(ValueError, match="requires a non-empty `value`"):
        Check(kind="contains", value=None)


def test_judge_requires_rubric():
    with pytest.raises(ValueError, match="requires a non-empty `rubric`"):
        Check(kind="judge", rubric=None)


def test_regex_must_compile():
    with pytest.raises(ValueError, match="invalid regex"):
        Check(kind="regex", value="[unclosed")


# --- YAML loader ------------------------------------------------------------


def test_load_scenarios_ok(tmp_path):
    (tmp_path / "s.yaml").write_text(
        """
- id: a
  prompt: "hi"
  success:
    checks:
      - kind: contains
        value: "x"
- id: b
  prompt: "yo"
  max_steps: 3
  success:
    mode: any
    checks:
      - kind: judge
        rubric: "ok"
""",
        encoding="utf-8",
    )
    scenarios = load_scenarios(tmp_path / "s.yaml")
    assert [s.id for s in scenarios] == ["a", "b"]
    assert scenarios[0].max_steps == 10  # default
    assert scenarios[1].max_steps == 3


def test_load_scenarios_rejects_non_list(tmp_path):
    (tmp_path / "s.yaml").write_text("id: a\nprompt: hi\n", encoding="utf-8")
    with pytest.raises(EvalSpecError, match="must be a YAML list"):
        load_scenarios(tmp_path / "s.yaml")


def test_load_scenarios_rejects_duplicate_ids(tmp_path):
    (tmp_path / "s.yaml").write_text(
        """
- id: dup
  prompt: hi
  success:
    checks: [{kind: contains, value: x}]
- id: dup
  prompt: yo
  success:
    checks: [{kind: contains, value: y}]
""",
        encoding="utf-8",
    )
    with pytest.raises(EvalSpecError, match="Duplicate scenario id"):
        load_scenarios(tmp_path / "s.yaml")


def test_load_scenarios_reports_invalid_scenario(tmp_path):
    (tmp_path / "s.yaml").write_text(
        """
- id: bad
  prompt: hi
  success:
    checks:
      - kind: contains
""",
        encoding="utf-8",
    )
    with pytest.raises(EvalSpecError, match="is invalid"):
        load_scenarios(tmp_path / "s.yaml")


# --- llm judge verdict parsing ---------------------------------------------


class _FakeJudgeClient:
    def __init__(self, reply):
        self.reply = reply

    def complete(self, *, system, user, max_tokens=8192):
        return self.reply


def test_llm_judge_parses_strict_json():
    judge = make_llm_judge(_FakeJudgeClient('{"pass": true, "reason": "good"}'))
    passed, reason = judge("rubric", "prompt", "answer")
    assert passed and reason == "good"


def test_llm_judge_tolerates_prose_and_fences():
    judge = make_llm_judge(
        _FakeJudgeClient('Sure!\n```json\n{"pass": false, "reason": "nope"}\n```')
    )
    passed, reason = judge("rubric", "prompt", "answer")
    assert not passed and reason == "nope"
