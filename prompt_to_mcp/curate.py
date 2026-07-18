"""Curation pipeline: spec digest -> LLM curation -> validated ToolPlan.

Provider-agnostic: `plan_spec` takes an LLMClient by dependency injection so
tests can pass a scripted fake and the CLI wires the real one.
"""

from __future__ import annotations

import json
import re
import time
from importlib import resources
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from prompt_to_mcp.analyze import extract_security_schemes
from prompt_to_mcp.digest import DIGEST_CHAR_BUDGET, Digest, build_digest
from prompt_to_mcp.llm import DEFAULT_MAX_OUTPUT_TOKENS, LLMClient
from prompt_to_mcp.toolplan import (
    SpecSource,
    Tool,
    ToolList,
    ToolPlan,
    infer_auth,
    validate_against_spec,
)

MAX_ATTEMPTS = 3
ProgressFn = Callable[[str], None]

# Fidelity notes injected into the merge system prompt (%%CANDIDATE_FIDELITY%%),
# depending on whether the full candidate bodies fit the context budget.
FIDELITY_FULL = (
    "The candidates below are given in FULL — each with its params, response_filter, "
    "errors, and description as designed against the actual API. When you merge, REUSE "
    "these field-level details: carry params (including their `maps_to`), response_filter "
    "fields, and error guidance across into the merged tools. Consolidate and rename as "
    "needed, but do not discard or re-invent detail that a candidate already got right."
)
FIDELITY_CONDENSED = (
    "IMPORTANT: to fit the context, the candidates below are CONDENSED — you see only "
    "their name, intent, and endpoints, NOT their original params or response_filter. Your "
    "job here is primarily to SELECT, regroup, and rename candidates into the final set. Do "
    "NOT invent parameters, response fields, or error codes you have not actually seen; when "
    "you are unsure of a tool's params or response_filter, omit them rather than guessing."
)


class CurationError(RuntimeError):
    """Raised when the LLM never produced a valid plan. Carries the dump path."""

    def __init__(self, message: str, dump_path: Path | None = None):
        self.dump_path = dump_path
        super().__init__(message)


# --- prompt loading ---------------------------------------------------------


def _load_prompt(name: str) -> str:
    return (
        resources.files("prompt_to_mcp").joinpath("prompts", name).read_text(encoding="utf-8")
    )


def _intent_block(intent: str | None) -> str:
    """The `%%USER_INTENT%%` expansion for the system prompts.

    Empty when no intent is given (auto mode), so the prompt text is unchanged.
    When present, it tells the model to design the tool set for THIS description.
    """
    if not intent or not intent.strip():
        return ""
    return (
        "USER INTENT (highest priority)\n"
        "The user described the MCP server they want:\n"
        '"""\n'
        f"{intent.strip()}\n"
        '"""\n'
        "Design the tool set to serve THIS description. Prefer the described "
        "capabilities over general API coverage: cover what the description asks "
        "for well, and leave out endpoints unrelated to it. You must still respect "
        "the max-tools limit, the output JSON Schema, endpoint validity (every "
        "endpoint must appear verbatim in the digest), and correct read_only "
        "marking on mutating tools.\n"
    )


def _apply_intent(system: str, intent: str | None) -> str:
    """Replace the `%%USER_INTENT%%` marker line with the intent block (or drop it)."""
    return system.replace("%%USER_INTENT%%\n", _intent_block(intent))


def _strip_fences(text: str) -> str:
    """Defensively strip a leading/trailing markdown code fence."""
    stripped = text.strip()
    if stripped.startswith("```"):
        # Drop the first fence line and a trailing fence.
        lines = stripped.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


# --- overview + slug --------------------------------------------------------


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-_")
    return slug or "api"


def _api_overview(spec: dict[str, Any]) -> str:
    info = spec.get("info") or {}
    servers = [s.get("url", "") for s in (spec.get("servers") or []) if isinstance(s, dict)]
    schemes = extract_security_schemes(spec)
    lines = [
        f"Title: {info.get('title', '(untitled)')}",
        f"Version: {info.get('version', '(unknown)')}",
        f"Servers: {', '.join(servers) or '(none declared)'}",
    ]
    if schemes:
        lines.append(
            "Auth: " + ", ".join(f"{s.name} ({s.type or 'unknown'})" for s in schemes)
        )
    else:
        lines.append("Auth: (none declared)")
    desc = info.get("description")
    if desc:
        lines.append(f"Description: {desc[:400]}")
    return "\n".join(lines)


def _tool_list_schema_json() -> str:
    return json.dumps(ToolList.model_json_schema(), indent=2)


# --- the retrying LLM call --------------------------------------------------


def _looks_truncated(text: str) -> bool:
    """Unbalanced brackets strongly suggest the response was cut off mid-JSON."""
    return text.count("{") != text.count("}") or text.count("[") != text.count("]")


def _extract_json(text: str) -> dict[str, Any]:
    """Parse JSON, tolerating prose around it.

    Tries the whole (fence-stripped) text first, then the substring from the
    first '{' to the last '}', which recovers a valid object embedded in a
    prose preamble/postamble ("Here is the config: {...} hope this helps").
    Raises json.JSONDecodeError if neither parses.
    """
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    # Nothing brace-delimited to salvage; re-raise a decode error for the caller.
    return json.loads(text)


def _call_and_validate(
    client: LLMClient,
    *,
    system: str,
    user: str,
    validate: Callable[[dict[str, Any]], Any],
    dump_dir: Path,
    label: str,
    max_tokens: int,
) -> Any:
    """Call the LLM up to MAX_ATTEMPTS times, feeding validation errors back."""
    last_raw = ""
    feedback = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        message = user if not feedback else f"{user}\n\n{feedback}"
        last_raw = client.complete(system=system, user=message, max_tokens=max_tokens)
        text = _strip_fences(last_raw)
        try:
            data = _extract_json(text)
        except json.JSONDecodeError as exc:
            if _looks_truncated(text):
                feedback = (
                    "Your previous output appears to be TRUNCATED (its JSON brackets are "
                    "unbalanced) — you likely ran out of output budget. Re-emit the FULL "
                    "JSON, but make it more compact: shorten descriptions and drop any "
                    "unnecessary whitespace so the whole object fits."
                )
            else:
                feedback = (
                    f"Your previous output failed validation: it was not valid JSON ({exc}). "
                    "Fix and re-emit the full JSON."
                )
            continue
        try:
            return validate(data)
        except (ValidationError, ValueError) as exc:
            feedback = (
                f"Your previous output failed validation: {exc}. "
                "Fix and re-emit the full JSON."
            )
            continue

    dump_dir.mkdir(parents=True, exist_ok=True)
    dump_path = dump_dir / f"prompt-to-mcp-{label}-last-response-{int(time.time())}.txt"
    dump_path.write_text(last_raw, encoding="utf-8")
    raise CurationError(
        f"Curation step '{label}' failed after {MAX_ATTEMPTS} attempts. "
        f"Last raw response saved to {dump_path}.",
        dump_path=dump_path,
    )


def _make_toollist_validator(
    spec: dict[str, Any] | None,
) -> Callable[[dict[str, Any]], ToolList]:
    """Validate JSON -> ToolList; if a spec is given, also enforce endpoints exist."""

    def _validate(data: dict[str, Any]) -> ToolList:
        tool_list = ToolList.model_validate(data)
        if spec is not None:
            # Reuse the plan-level cross check by wrapping in a throwaway plan.
            plan = ToolPlan(api="tmp", tools=tool_list.tools)
            violations = validate_against_spec(plan, spec)
            if violations:
                raise ValueError("; ".join(violations))
        return tool_list

    return _validate


# --- the public entry point -------------------------------------------------


def plan_spec(
    spec: dict[str, Any],
    client: LLMClient,
    *,
    api_slug: str | None = None,
    source_url: str | None = None,
    max_tools: int = 12,
    include_clusters: list[str] | None = None,
    intent: str | None = None,
    char_budget: int = DIGEST_CHAR_BUDGET,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    on_progress: ProgressFn | None = None,
    dump_dir: str | Path | None = None,
) -> ToolPlan:
    """Curate `spec` into a validated ToolPlan using `client`.

    When `intent` is given (a natural-language description of the wanted server),
    it drives curation: the tool set is designed to serve that description. When
    it is None (auto mode), the whole API is curated with the prompts unchanged.
    """
    progress = on_progress or (lambda _msg: None)
    dumps = Path(dump_dir) if dump_dir else Path.cwd()

    info = spec.get("info") or {}
    title = info.get("title", "(untitled)")
    slug = api_slug or slugify(title)
    source = SpecSource(
        title=title, version=str(info.get("version", "(unknown)")), url=source_url
    )
    overview = _api_overview(spec)
    schema = _tool_list_schema_json()

    digest = build_digest(spec)
    if include_clusters:
        digest = digest.select(include_clusters)

    if digest.fits(char_budget):
        progress("Curating (single pass)…")
        tools = _curate_single(
            client, overview, schema, digest, max_tools, spec, dumps,
            max_output_tokens, intent,
        )
    else:
        tools = _curate_map_reduce(
            client, overview, schema, digest, max_tools, spec, dumps, progress,
            char_budget, max_output_tokens, intent,
        )

    auth = infer_auth(spec, slug)
    plan = ToolPlan(api=slug, source=source, auth=auth, tools=tools)
    # Defensive re-check; the validator already enforced this.
    from prompt_to_mcp.toolplan import assert_valid_against_spec

    assert_valid_against_spec(plan, spec)
    return plan


def _curate_single(
    client: LLMClient,
    overview: str,
    schema: str,
    digest: Digest,
    max_tools: int,
    spec: dict[str, Any],
    dumps: Path,
    max_output_tokens: int,
    intent: str | None = None,
) -> list[Tool]:
    system = _apply_intent(
        _load_prompt("curate_system.md").replace("%%MAX_TOOLS%%", str(max_tools)), intent
    )
    user = (
        _load_prompt("curate_user.md")
        .replace("%%SCHEMA%%", schema)
        .replace("%%OVERVIEW%%", overview)
        .replace("%%DIGEST%%", digest.render())
    )
    result: ToolList = _call_and_validate(
        client,
        system=system,
        user=user,
        validate=_make_toollist_validator(spec),
        dump_dir=dumps,
        label="curate",
        max_tokens=max_output_tokens,
    )
    return result.tools


def _curate_map_reduce(
    client: LLMClient,
    overview: str,
    schema: str,
    digest: Digest,
    max_tools: int,
    spec: dict[str, Any],
    dumps: Path,
    progress: ProgressFn,
    char_budget: int,
    max_output_tokens: int,
    intent: str | None = None,
) -> list[Tool]:
    chunks = digest.chunks(char_budget)
    propose_system = _apply_intent(_load_prompt("propose_system.md"), intent)
    propose_user_tmpl = _load_prompt("propose_user.md")

    candidates: list[Tool] = []
    for i, chunk in enumerate(chunks, start=1):
        progress(f"Curating (chunk {i}/{len(chunks)})…")
        user = (
            propose_user_tmpl.replace("%%SCHEMA%%", schema)
            .replace("%%OVERVIEW%%", overview)
            .replace("%%DIGEST%%", chunk.render())
        )
        # Per-chunk: validate schema, and enforce endpoints exist in the SPEC.
        result: ToolList = _call_and_validate(
            client,
            system=propose_system,
            user=user,
            validate=_make_toollist_validator(spec),
            dump_dir=dumps,
            label=f"propose-chunk{i}",
            max_tokens=max_output_tokens,
        )
        candidates.extend(result.tools)

    # Prefer full-fidelity candidates (params, response_filter, errors) so the
    # merge model reuses API detail instead of re-inventing it. Fall back to a
    # condensed listing only when the full bodies would blow the budget.
    full_candidates = _full_candidates(candidates)
    if len(full_candidates) <= char_budget:
        progress(f"Merging {len(candidates)} candidate tools…")
        candidates_text = full_candidates
        fidelity_note = FIDELITY_FULL
    else:
        progress(
            f"Merging {len(candidates)} candidate tools (condensed — reduced fidelity, "
            "params/response_filter not shown to the merge model)…"
        )
        candidates_text = _condense_candidates(candidates)
        fidelity_note = FIDELITY_CONDENSED

    merge_system = _apply_intent(
        _load_prompt("merge_system.md")
        .replace("%%MAX_TOOLS%%", str(max_tools))
        .replace("%%CANDIDATE_FIDELITY%%", fidelity_note),
        intent,
    )
    merge_user = (
        _load_prompt("merge_user.md")
        .replace("%%SCHEMA%%", schema)
        .replace("%%OVERVIEW%%", overview)
        .replace("%%CANDIDATES%%", candidates_text)
    )
    merged: ToolList = _call_and_validate(
        client,
        system=merge_system,
        user=merge_user,
        validate=_make_toollist_validator(spec),
        dump_dir=dumps,
        label="merge",
        max_tokens=max_output_tokens,
    )
    return merged.tools


def _full_candidates(tools: list[Tool]) -> str:
    """Full candidate Tool bodies (params, response_filter, errors, description).

    This is the preferred merge input: it lets the merge model reuse the API
    detail each candidate was designed against instead of hallucinating it.
    """
    payload = {"tools": [t.model_dump(mode="json") for t in tools]}
    return json.dumps(payload, indent=2, default=str)


def _condense_candidates(tools: list[Tool]) -> str:
    """Names / intents / endpoints only; last-resort form when full bodies won't fit."""
    payload = [
        {
            "name": t.name,
            "intent": t.intent,
            "endpoints": [f"{ep.method} {ep.path}" for ep in t.endpoints],
        }
        for t in tools
    ]
    return json.dumps(payload, indent=2)
