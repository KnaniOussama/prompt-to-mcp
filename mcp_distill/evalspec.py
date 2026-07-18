"""Eval scenarios: an editable, Pydantic-validated YAML schema + success checks.

A scenario is a task prompt plus a success rubric. The rubric is a list of
`checks` combined with `all`/`any`. Three check kinds, cheapest sufficient wins:

- ``contains`` : case-insensitive substring on the agent's final answer.
- ``regex``    : regex search on the final answer.
- ``judge``    : an LLM-as-judge fallback (uses ``LLMClient.complete``) that
                 returns a strict JSON verdict — for facts a substring can't pin.

Success checks should key on facts that don't drift (names, languages), never
volatile live numbers; use ``judge`` or a permissive ``regex`` where data varies.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator


class EvalSpecError(RuntimeError):
    """Raised when a scenarios file cannot be parsed/validated."""


class Check(BaseModel):
    kind: Literal["contains", "regex", "judge"]
    value: str | None = None
    rubric: str | None = None

    @model_validator(mode="after")
    def _require_fields(self) -> "Check":
        if self.kind in ("contains", "regex"):
            if not self.value:
                raise ValueError(f"check kind '{self.kind}' requires a non-empty `value`.")
        else:  # judge
            if not self.rubric:
                raise ValueError("check kind 'judge' requires a non-empty `rubric`.")
        if self.kind == "regex":
            try:
                re.compile(self.value or "")
            except re.error as exc:
                raise ValueError(f"invalid regex `value`: {exc}") from exc
        return self


class Success(BaseModel):
    mode: Literal["all", "any"] = "all"
    checks: list[Check] = Field(min_length=1)


class Scenario(BaseModel):
    id: str
    prompt: str
    max_steps: int = 10
    success: Success

    @model_validator(mode="after")
    def _positive_steps(self) -> "Scenario":
        if self.max_steps < 1:
            raise ValueError(f"scenario '{self.id}': max_steps must be >= 1.")
        return self


# --- loading ----------------------------------------------------------------


def load_scenarios(path: str | Path) -> list[Scenario]:
    """Load and validate a scenarios YAML file (a top-level list of scenarios)."""
    raw = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(raw)
    if not isinstance(data, list):
        raise EvalSpecError(
            f"Scenarios file {path} must be a YAML list of scenarios, got {type(data).__name__}."
        )
    scenarios: list[Scenario] = []
    for i, item in enumerate(data):
        try:
            scenarios.append(Scenario.model_validate(item))
        except ValidationError as exc:
            raise EvalSpecError(f"Scenario #{i + 1} is invalid: {exc}") from exc
    if not scenarios:
        raise EvalSpecError(f"Scenarios file {path} contains no scenarios.")
    ids = [s.id for s in scenarios]
    dupes = sorted({sid for sid in ids if ids.count(sid) > 1})
    if dupes:
        raise EvalSpecError(f"Duplicate scenario id(s): {', '.join(dupes)}.")
    return scenarios


# --- success evaluation -----------------------------------------------------

# A judge callable: (rubric, prompt, answer) -> (passed, reason). Injected so
# checks stay offline in tests and provider-agnostic in production.
JudgeFn = Callable[[str, str, str], "tuple[bool, str]"]


class CheckResult(BaseModel):
    kind: str
    passed: bool
    detail: str = ""


def evaluate_check(check: Check, prompt: str, answer: str, judge: JudgeFn) -> CheckResult:
    text = answer or ""
    if check.kind == "contains":
        needle = check.value or ""
        passed = needle.lower() in text.lower()
        return CheckResult(kind="contains", passed=passed, detail=f"value={needle!r}")
    if check.kind == "regex":
        passed = re.search(check.value or "", text) is not None
        return CheckResult(kind="regex", passed=passed, detail=f"pattern={check.value!r}")
    # judge
    passed, reason = judge(check.rubric or "", prompt, text)
    return CheckResult(kind="judge", passed=passed, detail=reason)


def evaluate_success(
    success: Success, prompt: str, answer: str, judge: JudgeFn
) -> tuple[bool, list[CheckResult]]:
    """Return (overall_passed, per-check results) under `all`/`any` semantics."""
    results = [evaluate_check(c, prompt, answer, judge) for c in success.checks]
    flags = [r.passed for r in results]
    passed = all(flags) if success.mode == "all" else any(flags)
    return passed, results


# --- the LLM judge ----------------------------------------------------------

JUDGE_SYSTEM = (
    "You are a strict grader for an AI agent's answer to a task. You are given a "
    "RUBRIC describing what a correct answer must contain, the original TASK, and "
    "the agent's ANSWER. Decide whether the answer satisfies the rubric. Be "
    "lenient about wording and formatting but strict about the facts the rubric "
    'requires. Reply with ONLY a JSON object: {"pass": true|false, "reason": '
    '"<one short sentence>"}. No prose, no code fences.'
)


def _extract_verdict(raw: str) -> tuple[bool, str]:
    """Parse a judge reply into (pass, reason), tolerating prose/fences."""
    text = (raw or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        # Last-ditch: look for an explicit true/false token.
        low = (raw or "").lower()
        passed = "true" in low and "false" not in low
        return passed, "unparseable judge reply"
    return bool(obj.get("pass")), str(obj.get("reason", ""))


def make_llm_judge(client, *, max_tokens: int = 512) -> JudgeFn:
    """Build a JudgeFn backed by an LLMClient.complete call."""

    def _judge(rubric: str, prompt: str, answer: str) -> tuple[bool, str]:
        user = (
            f"RUBRIC:\n{rubric}\n\nTASK:\n{prompt}\n\nANSWER:\n{answer}\n\n"
            "Does the answer satisfy the rubric?"
        )
        raw = client.complete(system=JUDGE_SYSTEM, user=user, max_tokens=max_tokens)
        return _extract_verdict(raw)

    return _judge
