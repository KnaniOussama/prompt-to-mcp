"""Eval reporting: raw metrics -> results.json + a human-readable report.md.

The report leads with the context-cost story (tool-definition token sizes of the
two servers, the 374k-vs-4k headline), then a per-scenario before/after table,
then aggregates. Pure functions over the runner's payload dict so the rendering
is unit-testable from a canned results.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

SERVER_ORDER = ("naive", "distilled")


def _fmt_int(n: float | int) -> str:
    return f"{round(n):,}"


def _pct(part: int, whole: int) -> str:
    return "n/a" if whole == 0 else f"{100 * part / whole:.0f}%"


def _mean(values: list[float]) -> float:
    return mean(values) if values else 0.0


def context_cost_line(servers: dict[str, Any]) -> str:
    """One line comparing the tool-definition token cost of each server."""
    naive = servers.get("naive")
    dist = servers.get("distilled")
    if not (naive and dist and naive.get("included") and dist.get("included")):
        # Report whatever single side we have.
        parts = []
        for label in SERVER_ORDER:
            s = servers.get(label)
            if s and s.get("included"):
                parts.append(
                    f"{label} ~{_fmt_int(s['tool_def_tokens'])} tokens "
                    f"({s['tool_count']} tools)"
                )
        return "Tool-definition context cost: " + (" | ".join(parts) or "(no servers built)")
    n_tok = naive["tool_def_tokens"]
    d_tok = dist["tool_def_tokens"]
    ratio = f"{n_tok / d_tok:.0f}x smaller" if d_tok else "n/a"
    return (
        f"Tool-definition context cost: naive ~{_fmt_int(n_tok)} tokens "
        f"({naive['tool_count']} tools) vs distilled ~{_fmt_int(d_tok)} tokens "
        f"({dist['tool_count']} tools) — distilled is {ratio}."
    )


def _group(results: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in results:
        groups.setdefault((r["scenario_id"], r["server"]), []).append(r)
    return groups


def _outcome_summary(trials: list[dict[str, Any]]) -> str:
    outcomes = [t["outcome"] for t in trials]
    uniq = sorted(set(outcomes))
    if len(uniq) == 1:
        return uniq[0]
    return ", ".join(f"{o}×{outcomes.count(o)}" for o in uniq)


def render_report(payload: dict[str, Any]) -> str:
    results: list[dict[str, Any]] = payload.get("results", [])
    servers: dict[str, Any] = payload.get("servers", {})
    trials = payload.get("trials", 1)

    lines: list[str] = []
    lines.append("# prompt-to-mcp eval report")
    lines.append("")
    lines.append(f"- Model: `{payload.get('model')}`")
    lines.append(f"- Server dir: `{payload.get('server_dir')}`")
    lines.append(f"- Trials per (scenario × server): {trials}")
    if payload.get("naive_max_tools"):
        lines.append(
            f"- **naive baseline capped to {payload['naive_max_tools']} tools — "
            "concession** (its full tool list was not used; results are not a fair "
            "unconstrained baseline)"
        )
    lines.append("")
    lines.append("## Context cost")
    lines.append("")
    lines.append(context_cost_line(servers))
    for label in SERVER_ORDER:
        s = servers.get(label)
        if s and not s.get("included") and s.get("load_error"):
            lines.append("")
            lines.append(f"> {label} server not built: {s['load_error']}")
    lines.append("")

    # --- per-scenario table -------------------------------------------------
    lines.append("## Per-scenario results (mean over trials)")
    lines.append("")
    lines.append(
        "| Scenario | Server | Outcome | Success | Tool calls | Tokens (in/out) | Wall (s) |"
    )
    lines.append("|---|---|---|---|---|---|---|")

    groups = _group(results)
    scenario_ids: list[str] = []
    for r in results:
        if r["scenario_id"] not in scenario_ids:
            scenario_ids.append(r["scenario_id"])

    for sid in scenario_ids:
        for label in SERVER_ORDER:
            trials_list = groups.get((sid, label))
            if not trials_list:
                continue
            completed = [t for t in trials_list if t["outcome"] == "completed"]
            n_success = sum(1 for t in completed if t["success"])
            outcome = _outcome_summary(trials_list)
            success_cell = f"{n_success}/{len(trials_list)}"
            tool_calls = _mean([t["tool_calls"] for t in trials_list])
            in_tok = _mean([t["input_tokens"] for t in trials_list])
            out_tok = _mean([t["output_tokens"] for t in trials_list])
            wall = _mean([t["wall_s"] for t in trials_list])
            lines.append(
                f"| {sid} | {label} | {outcome} | {success_cell} | "
                f"{tool_calls:.1f} | {_fmt_int(in_tok)} / {_fmt_int(out_tok)} | {wall:.1f} |"
            )
    lines.append("")

    # --- aggregate ----------------------------------------------------------
    lines.append("## Aggregate")
    lines.append("")
    lines.append(
        "| Server | Trials | Completed | Success rate | "
        "Mean tokens / completed task | Total tokens |"
    )
    lines.append("|---|---|---|---|---|---|")
    for label in SERVER_ORDER:
        server_results = [r for r in results if r["server"] == label]
        if not server_results:
            continue
        completed = [r for r in server_results if r["outcome"] == "completed"]
        n_success = sum(1 for r in completed if r["success"])
        total_tokens = sum(r["input_tokens"] + r["output_tokens"] for r in server_results)
        mean_completed = _mean(
            [r["input_tokens"] + r["output_tokens"] for r in completed]
        )
        # Success rate is over ALL trials (a provider_error is a failed task).
        lines.append(
            f"| {label} | {len(server_results)} | {len(completed)} | "
            f"{_pct(n_success, len(server_results))} | "
            f"{_fmt_int(mean_completed)} | {_fmt_int(total_tokens)} |"
        )
    lines.append("")

    # Outcome breakdown (makes provider_error / harness_error visible).
    non_completed = [r for r in results if r["outcome"] != "completed"]
    if non_completed:
        lines.append("### Non-completed outcomes")
        lines.append("")
        for r in non_completed:
            err = (r.get("error") or "").replace("\n", " ")
            if len(err) > 300:
                err = err[:300] + "..."
            lines.append(f"- `{r['server']}` / `{r['scenario_id']}` (trial {r['trial']}): "
                         f"**{r['outcome']}** — {err}")
        lines.append("")

    return "\n".join(lines)


def write_run(payload: dict[str, Any], run_dir: str | Path) -> tuple[Path, Path]:
    """Write results.json + report.md into run_dir. Returns their paths."""
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    results_path = run_path / "results.json"
    report_path = run_path / "report.md"
    results_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    report_path.write_text(render_report(payload), encoding="utf-8")
    return results_path, report_path
