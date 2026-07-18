"""Eval runner: run task scenarios against BOTH servers with the same agent.

The experiment (DESIGN §4): identical agent model, harness, and scenarios — only
the tool surface differs.

- ``naive``     = ``FastMCP.from_openapi(spec)`` — one tool per operation.
- ``distilled`` = the generated server package (import its self-contained
  ``server.py``).

Both are driven through the SAME ``fastmcp.Client`` API (``list_tools`` /
``call_tool``). For each (server, scenario, trial) we run an agent loop and
collect: outcome, task success, tool calls, tokens, wall time, and an ordered
transcript.

Outcomes are honest about failure modes:

- ``completed``      — the agent produced a final answer; ``success`` says
  whether it passed the scenario's checks.
- ``provider_error`` — the LLM provider rejected a request (e.g. the naive
  GitHub server's ~374k tokens of tool definitions blow the context/TPM limit).
  This is a RESULT, recorded with the provider's error text — never a silent
  truncation of the tool list.
- ``harness_error``  — an exception inside the trial (tool execution blew up, or
  the judge failed). One bad trial never crashes the whole eval.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx
from fastmcp import Client, FastMCP

from mcp_distill.evalspec import Scenario, evaluate_success, make_llm_judge
from mcp_distill.llm import ChatResponse, ChatTurn

# Fixed, neutral system prompt — identical for both servers so the tool surface
# is the ONLY variable in the experiment.
AGENT_SYSTEM = (
    "You are an assistant with tools. Use the tools to find the information you "
    "need to answer the user's question. When you have enough information, stop "
    "calling tools and give a final, self-contained textual answer to the user."
)

# How much of each tool arg/result to keep in the transcript.
_TRUNC = 800


class ProviderError(RuntimeError):
    """The LLM provider rejected a chat request (context/TPM/rate/limit/etc)."""


class HarnessError(RuntimeError):
    """An unexpected failure inside a trial (tool exec, judge, orchestration)."""


# --- 429 / rate-limit resilience --------------------------------------------
#
# Free tiers (e.g. Gemini's) rate-limit aggressively: a burst of chat calls
# earns an HTTP 429 ("RESOURCE_EXHAUSTED" / quota). That is transient — the
# right response is to back off and retry, NOT to record a permanent
# ``provider_error``. A *non*-429 provider error (context too large, a 400) is
# permanent and must fail immediately: retrying a 414k-token request just burns
# time and quota. So we discriminate on the error, and only retry 429s.


@dataclass(frozen=True)
class BackoffPolicy:
    """Retry schedule for transient (429/quota) provider errors.

    ``max_attempts`` counts the FIRST try plus retries (4 = up to 3 backoff
    waits). ``delays`` is the exponential fallback used when the provider does
    not suggest its own retry delay; ``cap`` bounds any single wait (including a
    provider-suggested one) so a bogus "retry in 3600s" cannot stall a run.
    """

    max_attempts: int = 4
    delays: tuple[float, ...] = (15.0, 30.0, 60.0)
    cap: float = 120.0


def is_rate_limit_error(exc: BaseException) -> bool:
    """True if a provider exception looks like a 429 / quota / rate-limit.

    Checks SDK-exposed status codes first (openai/anthropic errors carry a
    ``status_code``), then falls back to string sniffing so gateway-wrapped
    errors (Gemini's OpenAI-compat surface) are still caught.
    """
    for attr in ("status_code", "code", "http_status"):
        val = getattr(exc, attr, None)
        if val in (429, "429"):
            return True
    if "ratelimit" in type(exc).__name__.lower():
        return True
    msg = str(exc).lower()
    if "429" in msg:
        return True
    return any(
        token in msg
        for token in ("rate limit", "rate-limit", "quota", "resource_exhausted", "resource exhausted")
    )


def parse_retry_delay(exc: BaseException) -> float | None:
    """Extract a provider-suggested retry delay (seconds), if the error names one.

    Handles the shapes seen in the wild: Gemini's ``'retryDelay': '31s'`` and
    ``retry_delay { seconds: 31 }``, plus generic "try again in Ns" / "retry
    after N" phrasings. Returns None when nothing parseable is present.
    """
    msg = str(exc)
    patterns = (
        r"retry_?delay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)\s*s",
        r"retry_?delay\s*\{\s*seconds:\s*(\d+)",
        r"try again in\s+(\d+(?:\.\d+)?)\s*s",
        r"retry after\s+(\d+(?:\.\d+)?)",
    )
    for pat in patterns:
        m = re.search(pat, msg, re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except ValueError:  # pragma: no cover - regex guarantees a number
                continue
    return None


def _backoff_delay(attempt: int, exc: BaseException, policy: BackoffPolicy) -> float:
    """Seconds to wait before retry ``attempt`` (1-based over the failed tries)."""
    suggested = parse_retry_delay(exc)
    if suggested is not None:
        return min(suggested, policy.cap)
    idx = min(attempt - 1, len(policy.delays) - 1)
    return min(policy.delays[idx], policy.cap)


def chat_with_backoff(
    llm: Any,
    *,
    system: str,
    turns: list[ChatTurn],
    tools: list[dict[str, Any]],
    max_tokens: int,
    policy: BackoffPolicy | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> ChatResponse:
    """Call ``llm.chat`` with retry-on-429 backoff.

    Transient 429/quota errors are retried per ``policy`` (with a fake ``sleep``
    this is fully unit-testable). Any non-429 provider error is raised as a
    permanent ``ProviderError`` on the first occurrence — no retry.
    """
    policy = policy or BackoffPolicy()
    attempt = 0
    while True:
        attempt += 1
        try:
            return llm.chat(system=system, turns=turns, tools=tools, max_tokens=max_tokens)
        except Exception as exc:  # noqa: BLE001 - classify then re-raise as ProviderError
            if not is_rate_limit_error(exc):
                raise ProviderError(f"{type(exc).__name__}: {exc}") from exc
            if attempt >= policy.max_attempts:
                raise ProviderError(
                    f"{type(exc).__name__}: {exc} "
                    f"(gave up after {attempt} attempts with 429 backoff)"
                ) from exc
            sleep(_backoff_delay(attempt, exc, policy))


def complete_with_backoff(
    llm: Any,
    *,
    system: str,
    user: str,
    max_tokens: int = 8192,
    policy: BackoffPolicy | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Like ``chat_with_backoff`` but for the single-shot ``complete`` call the
    LLM-as-judge uses. Without this, a free-tier 429 on the JUDGE call turns an
    otherwise-completed trial into a spurious ``harness_error``."""
    policy = policy or BackoffPolicy()
    attempt = 0
    while True:
        attempt += 1
        try:
            return llm.complete(system=system, user=user, max_tokens=max_tokens)
        except Exception as exc:  # noqa: BLE001
            if not is_rate_limit_error(exc):
                raise ProviderError(f"{type(exc).__name__}: {exc}") from exc
            if attempt >= policy.max_attempts:
                raise ProviderError(
                    f"{type(exc).__name__}: {exc} "
                    f"(gave up after {attempt} attempts with 429 backoff)"
                ) from exc
            sleep(_backoff_delay(attempt, exc, policy))


class _BackoffJudgeClient:
    """Wraps an LLM client so the judge's ``complete`` gets 429 backoff too.

    ``make_llm_judge`` only depends on ``.complete``; this adapter adds retry
    resilience without coupling ``evalspec`` to the backoff machinery here.
    """

    def __init__(
        self,
        inner: Any,
        *,
        policy: BackoffPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._inner = inner
        self._policy = policy
        self._sleep = sleep
        self.model = getattr(inner, "model", None)

    def complete(self, *, system: str, user: str, max_tokens: int = 8192) -> str:
        return complete_with_backoff(
            self._inner,
            system=system,
            user=user,
            max_tokens=max_tokens,
            policy=self._policy,
            sleep=self._sleep,
        )


# --- token estimator (chars/4, same convention as analyze.py) ---------------


def estimate_tokens(obj: Any) -> int:
    text = obj if isinstance(obj, str) else json.dumps(obj, default=str)
    return math.ceil(len(text) / 4)


# --- pre-flight context guard -----------------------------------------------
#
# Some providers (Ollama, notably) SILENTLY TRUNCATE a prompt that overflows the
# model's context window instead of raising — so a server whose tool definitions
# alone dwarf the context (the naive GitHub server is ~414k tokens) would produce
# a dishonest, garbage run rather than a clean rejection. When the caller tells us
# the model's context size, we refuse to run such a server and record every one of
# its trials as an honest ``provider_error`` instead.


def context_guard_message(tool_def_tokens: int, model_context: int | None) -> str | None:
    """Return a ``provider_error`` message if a server's tool definitions would
    overflow ``model_context`` (and thus be silently truncated), else None.

    ``model_context`` is None when the guard is disabled — then this always
    returns None and every server runs regardless of size.
    """
    if model_context is None:
        return None
    if tool_def_tokens <= model_context:
        return None
    return (
        f"tool definitions (~{tool_def_tokens:,} tok) exceed model context "
        f"({model_context:,} tok); provider would silently truncate — not run"
    )


# --- tool conversion --------------------------------------------------------


def neutral_tools(tools: list[Any]) -> list[dict[str, Any]]:
    """fastmcp Tool objects -> provider-neutral tool dicts."""
    out: list[dict[str, Any]] = []
    for t in tools:
        out.append(
            {
                "name": t.name,
                "description": t.description or "",
                "input_schema": getattr(t, "inputSchema", None) or {"type": "object", "properties": {}},
            }
        )
    return out


def _truncate(value: Any, limit: int = _TRUNC) -> Any:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    if len(text) > limit:
        return text[:limit] + f"...[+{len(text) - limit} chars]"
    return text


def _result_text(result: Any) -> str:
    """Flatten a CallToolResult into a single text blob for the model."""
    parts: list[str] = []
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(text)
    if parts:
        return "\n".join(parts)
    data = getattr(result, "data", None)
    if data is not None:
        return json.dumps(data, default=str)
    return ""


# --- server handles ---------------------------------------------------------


@dataclass
class BuiltServer:
    label: str  # "naive" | "distilled"
    mcp: FastMCP
    tool_count: int = 0
    tool_def_tokens: int = 0
    cleanup: list[Callable[[], None]] = field(default_factory=list)

    def close(self) -> None:
        for fn in self.cleanup:
            try:
                fn()
            except Exception:  # noqa: BLE001 - best-effort teardown
                pass


@dataclass
class AuthInfo:
    kind: str = "none"  # bearer | header | query | none
    name: str = ""
    env: str = ""
    base_url: str = ""


def load_generated(server_dir: str | Path) -> tuple[Any, Any, Callable[[], None]]:
    """Import the self-contained generated ``server.py`` + ``api_client``.

    Returns (server_module, api_client_module, restore_fn). The generated
    package imports its siblings as TOP-LEVEL modules (``import api_client``),
    so we insert its dir on sys.path and shadow any same-named modules, exactly
    like the CLI's build smoke-check. ``restore_fn`` undoes all of it.
    """
    abs_dir = str(Path(server_dir).resolve())
    module_names = ("server", "api_client", "filters")
    inserted = abs_dir not in sys.path
    if inserted:
        sys.path.insert(0, abs_dir)
    saved = {m: sys.modules.pop(m, None) for m in module_names}

    def restore() -> None:
        for m in module_names:
            sys.modules.pop(m, None)
            if saved[m] is not None:
                sys.modules[m] = saved[m]
        if inserted and abs_dir in sys.path:
            sys.path.remove(abs_dir)

    try:
        importlib.invalidate_caches()
        server = importlib.import_module("server")
        api_client = importlib.import_module("api_client")
    except Exception as exc:  # noqa: BLE001 - surface as a load error, restore first
        restore()
        raise HarnessError(f"could not import generated server from {abs_dir}: {exc}") from exc
    return server, api_client, restore


def auth_from_api_client(api_client: Any, spec: dict[str, Any]) -> AuthInfo:
    kind = str(getattr(api_client, "AUTH_KIND", "none") or "none")
    name = str(getattr(api_client, "AUTH_NAME", "") or "")
    env = str(getattr(api_client, "AUTH_ENV", "") or "")
    base_url = str(getattr(api_client, "BASE_URL", "") or "")
    if not base_url:
        base_url = _spec_base_url(spec) or ""
    return AuthInfo(kind=kind, name=name, env=env, base_url=base_url)


def _spec_base_url(spec: dict[str, Any]) -> str | None:
    for s in spec.get("servers") or []:
        if isinstance(s, dict) and s.get("url"):
            return s["url"]
    return None


def _auth_headers_params(auth: AuthInfo) -> tuple[dict[str, str], dict[str, str]]:
    """Build (headers, query_params) to inject the SAME token into the naive
    baseline's httpx client that the distilled server reads from its env var."""
    if auth.kind == "none" or not auth.env:
        return {}, {}
    token = os.environ.get(auth.env)
    if not token:
        return {}, {}
    if auth.kind == "bearer":
        return {auth.name or "Authorization": f"Bearer {token}"}, {}
    if auth.kind == "header":
        return {auth.name: token}, {}
    if auth.kind == "query":
        return {}, {auth.name: token}
    return {}, {}


def build_naive(spec: dict[str, Any], auth: AuthInfo) -> BuiltServer:
    base_url = auth.base_url or _spec_base_url(spec)
    headers, params = _auth_headers_params(auth)
    aclient = httpx.AsyncClient(
        base_url=base_url or "",
        headers=headers or None,
        params=params or None,
        timeout=30.0,
        follow_redirects=True,
    )
    mcp = FastMCP.from_openapi(spec, client=aclient, name="naive")
    built = BuiltServer(label="naive", mcp=mcp)

    def _close() -> None:
        try:
            asyncio.run(aclient.aclose())
        except Exception:  # noqa: BLE001
            pass

    built.cleanup.append(_close)
    return built


def build_distilled(server_module: Any) -> BuiltServer:
    return BuiltServer(label="distilled", mcp=server_module.mcp)


async def _measure_tools(built: BuiltServer) -> None:
    """Populate tool_count + tool_def_tokens from the server's real tool list."""
    async with Client(built.mcp) as client:
        tools = await client.list_tools()
    nt = neutral_tools(tools)
    built.tool_count = len(nt)
    built.tool_def_tokens = estimate_tokens(nt)


def measure_tools(built: BuiltServer) -> None:
    asyncio.run(_measure_tools(built))


# --- results ----------------------------------------------------------------


@dataclass
class TrialResult:
    scenario_id: str
    server: str
    trial: int
    outcome: str  # completed | provider_error | harness_error
    success: bool = False
    hit_max_steps: bool = False
    steps: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    wall_s: float = 0.0
    final_answer: str = ""
    checks: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""
    transcript_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- the agent loop ---------------------------------------------------------


async def _agent_loop(
    built: BuiltServer,
    llm: Any,
    scenario: Scenario,
    *,
    max_output_tokens: int,
    tool_cap: int | None,
    pace: float = 0.0,
    backoff: BackoffPolicy | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Drive one scenario to a final answer (or max_steps). Raises ProviderError
    if a chat call is rejected, HarnessError if a tool execution blows up.

    ``pace`` inserts a courtesy delay BETWEEN chat calls (never before the first)
    so free-tier providers survive a full run; 429s are retried via ``backoff``.
    """
    async with Client(built.mcp) as client:
        tools = await client.list_tools()
        tools_neutral = neutral_tools(tools)
        if tool_cap is not None and len(tools_neutral) > tool_cap:
            tools_neutral = tools_neutral[:tool_cap]

        turns: list[ChatTurn] = [ChatTurn(role="user", content=scenario.prompt)]
        transcript: list[dict[str, Any]] = []
        steps = tool_calls = in_tok = out_tok = 0
        final_answer: str | None = None
        hit_max = False

        for step in range(scenario.max_steps):
            steps += 1
            if pace > 0 and step > 0:
                sleep(pace)
            resp = chat_with_backoff(
                llm,
                system=AGENT_SYSTEM,
                turns=turns,
                tools=tools_neutral,
                max_tokens=max_output_tokens,
                policy=backoff,
                sleep=sleep,
            )

            in_tok += resp.input_tokens
            out_tok += resp.output_tokens

            if resp.tool_calls:
                turns.append(
                    ChatTurn(role="assistant", content=resp.text, tool_calls=resp.tool_calls)
                )
                for tc in resp.tool_calls:
                    tool_calls += 1
                    try:
                        result = await client.call_tool(
                            tc.name, tc.arguments or {}, raise_on_error=False
                        )
                        text = _result_text(result)
                    except Exception as exc:  # noqa: BLE001 - tool exec blew up
                        raise HarnessError(
                            f"tool {tc.name!r} raised: {type(exc).__name__}: {exc}"
                        ) from exc
                    transcript.append(
                        {
                            "step": step,
                            "tool": tc.name,
                            "args": _truncate(tc.arguments or {}),
                            "result": _truncate(text),
                        }
                    )
                    turns.append(
                        ChatTurn(role="tool", content=text, tool_call_id=tc.id)
                    )
            else:
                final_answer = resp.text or ""
                transcript.append({"step": step, "final_answer": _truncate(final_answer)})
                break
        else:
            hit_max = True

        return {
            "final_answer": final_answer if final_answer is not None else "",
            "steps": steps,
            "tool_calls": tool_calls,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "hit_max_steps": hit_max,
            "transcript": transcript,
        }


def run_trial(
    built: BuiltServer,
    llm: Any,
    scenario: Scenario,
    trial: int,
    *,
    max_output_tokens: int,
    tool_cap: int | None,
    transcript_dir: Path | None,
    judge: Any | None = None,
    pace: float = 0.0,
    backoff: BackoffPolicy | None = None,
) -> TrialResult:
    """Run ONE (server, scenario, trial) and return its metrics. Never raises."""
    judge = judge if judge is not None else make_llm_judge(_BackoffJudgeClient(llm, policy=backoff))
    t0 = time.perf_counter()
    try:
        data = asyncio.run(
            _agent_loop(
                built,
                llm,
                scenario,
                max_output_tokens=max_output_tokens,
                tool_cap=tool_cap,
                pace=pace,
                backoff=backoff,
            )
        )
    except ProviderError as exc:
        return TrialResult(
            scenario_id=scenario.id,
            server=built.label,
            trial=trial,
            outcome="provider_error",
            wall_s=round(time.perf_counter() - t0, 3),
            error=str(exc),
        )
    except HarnessError as exc:
        return TrialResult(
            scenario_id=scenario.id,
            server=built.label,
            trial=trial,
            outcome="harness_error",
            wall_s=round(time.perf_counter() - t0, 3),
            error=str(exc),
        )

    final_answer = data["final_answer"]
    transcript_path = ""
    if transcript_dir is not None:
        transcript_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{built.label}__{scenario.id}__t{trial}.jsonl"
        fpath = transcript_dir / fname
        with fpath.open("w", encoding="utf-8") as fh:
            for event in data["transcript"]:
                fh.write(json.dumps(event, default=str) + "\n")
        transcript_path = fname

    # Success evaluation — a judge/check exception is a harness_error, not a crash.
    # Space the (provider-backed) judge call from the last agent turn on paced runs.
    if pace > 0 and any(c.kind == "judge" for c in scenario.success.checks):
        time.sleep(pace)
    try:
        passed, check_results = evaluate_success(
            scenario.success, scenario.prompt, final_answer, judge
        )
        checks = [c.model_dump() for c in check_results]
    except Exception as exc:  # noqa: BLE001
        return TrialResult(
            scenario_id=scenario.id,
            server=built.label,
            trial=trial,
            outcome="harness_error",
            wall_s=round(time.perf_counter() - t0, 3),
            steps=data["steps"],
            tool_calls=data["tool_calls"],
            input_tokens=data["input_tokens"],
            output_tokens=data["output_tokens"],
            final_answer=final_answer,
            transcript_path=transcript_path,
            error=f"judge/check failed: {type(exc).__name__}: {exc}",
        )

    return TrialResult(
        scenario_id=scenario.id,
        server=built.label,
        trial=trial,
        outcome="completed",
        success=passed,
        hit_max_steps=data["hit_max_steps"],
        steps=data["steps"],
        tool_calls=data["tool_calls"],
        input_tokens=data["input_tokens"],
        output_tokens=data["output_tokens"],
        wall_s=round(time.perf_counter() - t0, 3),
        final_answer=final_answer,
        checks=checks,
        transcript_path=transcript_path,
    )


# --- orchestration ----------------------------------------------------------


@dataclass
class EvalConfig:
    spec: dict[str, Any]
    server_dir: str
    scenarios: list[Scenario]
    trials: int = 1
    only: str = "both"  # both | naive | distilled
    naive_max_tools: int | None = None
    max_output_tokens: int = 4096
    pace: float = 0.0  # courtesy delay (s) between chat calls — free-tier survival
    backoff: BackoffPolicy | None = None  # None → default 429 retry schedule
    model_context: int | None = None  # tokens; None → no pre-flight context guard


def run_eval(
    config: EvalConfig,
    llm: Any,
    run_dir: str | Path,
    *,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Build the requested servers, run every (server, scenario, trial), and
    return the raw results dict (also the payload for results.json)."""
    run_path = Path(run_dir)
    transcript_dir = run_path / "transcripts"
    progress = on_progress or (lambda _msg: None)

    want_naive = config.only in ("both", "naive")
    want_distilled = config.only in ("both", "distilled")

    restore: Callable[[], None] | None = None
    servers_meta: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    # Judge calls hit the provider too — give them the same 429 backoff so a
    # free-tier rate-limit on judging doesn't spuriously fail a completed trial.
    judge = make_llm_judge(_BackoffJudgeClient(llm, policy=config.backoff))

    try:
        auth = AuthInfo()
        # We import the generated package to (a) build the distilled server and
        # (b) read the auth config the naive baseline must mirror.
        server_module = None
        try:
            server_module, api_client, restore = load_generated(config.server_dir)
            auth = auth_from_api_client(api_client, config.spec)
        except HarnessError as exc:
            servers_meta["distilled"] = {
                "included": False,
                "load_error": str(exc),
                "tool_count": 0,
                "tool_def_tokens": 0,
            }
            if want_distilled and not want_naive:
                raise

        built: dict[str, BuiltServer] = {}
        if want_distilled and server_module is not None:
            d = build_distilled(server_module)
            measure_tools(d)
            built["distilled"] = d
            servers_meta["distilled"] = {
                "included": True,
                "load_error": None,
                "tool_count": d.tool_count,
                "tool_def_tokens": d.tool_def_tokens,
            }
        if want_naive:
            n = build_naive(config.spec, auth)
            measure_tools(n)
            built["naive"] = n
            servers_meta["naive"] = {
                "included": True,
                "load_error": None,
                "tool_count": n.tool_count,
                "tool_def_tokens": n.tool_def_tokens,
            }

        order = [lbl for lbl in ("naive", "distilled") if lbl in built]
        # Pre-flight context guard: a server whose tool definitions overflow the
        # model context is refused up front (all its trials become provider_error)
        # rather than run into a silent truncation.
        guarded: dict[str, str] = {}
        for label in order:
            msg = context_guard_message(built[label].tool_def_tokens, config.model_context)
            if msg is not None:
                guarded[label] = msg
        first_trial = True
        for scenario in config.scenarios:
            for label in order:
                bs = built[label]
                cap = config.naive_max_tools if label == "naive" else None
                for trial in range(config.trials):
                    if label in guarded:
                        progress(
                            f"{scenario.id} · {label} · trial {trial + 1}/{config.trials} "
                            "(skipped: context guard)"
                        )
                        results.append(
                            TrialResult(
                                scenario_id=scenario.id,
                                server=label,
                                trial=trial,
                                outcome="provider_error",
                                error=guarded[label],
                            ).to_dict()
                        )
                        continue
                    # Space consecutive trials too, so a run of short (1-call)
                    # trials doesn't burst past a free tier's per-minute limit.
                    if config.pace > 0 and not first_trial:
                        time.sleep(config.pace)
                    first_trial = False
                    progress(f"{scenario.id} · {label} · trial {trial + 1}/{config.trials}")
                    tr = run_trial(
                        bs,
                        llm,
                        scenario,
                        trial,
                        max_output_tokens=config.max_output_tokens,
                        tool_cap=cap,
                        transcript_dir=transcript_dir,
                        judge=judge,
                        pace=config.pace,
                        backoff=config.backoff,
                    )
                    results.append(tr.to_dict())

        for bs in built.values():
            bs.close()
    finally:
        if restore is not None:
            restore()

    payload = {
        "spec_base_url": _spec_base_url(config.spec),
        "server_dir": config.server_dir,
        "model": getattr(llm, "model", None),
        "trials": config.trials,
        "only": config.only,
        "naive_max_tools": config.naive_max_tools,
        "pace": config.pace,
        "servers": servers_meta,
        "results": results,
    }
    return payload
