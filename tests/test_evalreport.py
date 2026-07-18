"""Report rendering from a canned payload: structural (golden-ish) assertions."""

from __future__ import annotations

import json

from prompt_to_mcp.evalreport import context_cost_line, render_report, write_run

PAYLOAD = {
    "spec_base_url": "https://api.github.com",
    "server_dir": "generated/github",
    "model": "gemini-3.5-flash",
    "trials": 1,
    "only": "both",
    "naive_max_tools": None,
    "servers": {
        "naive": {"included": True, "load_error": None, "tool_count": 1206, "tool_def_tokens": 374000},
        "distilled": {"included": True, "load_error": None, "tool_count": 9, "tool_def_tokens": 4000},
    },
    "results": [
        {
            "scenario_id": "repo-overview",
            "server": "naive",
            "trial": 0,
            "outcome": "provider_error",
            "success": False,
            "hit_max_steps": False,
            "steps": 0,
            "tool_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "wall_s": 1.2,
            "final_answer": "",
            "checks": [],
            "error": "BadRequestError: context length exceeded",
            "transcript_path": "",
        },
        {
            "scenario_id": "repo-overview",
            "server": "distilled",
            "trial": 0,
            "outcome": "completed",
            "success": True,
            "hit_max_steps": False,
            "steps": 2,
            "tool_calls": 1,
            "input_tokens": 1500,
            "output_tokens": 60,
            "wall_s": 3.4,
            "final_answer": "Python, ~8000 issues",
            "checks": [{"kind": "contains", "passed": True, "detail": ""}],
            "error": "",
            "transcript_path": "distilled__repo-overview__t0.jsonl",
        },
    ],
}


def test_context_cost_line_ratio():
    line = context_cost_line(PAYLOAD["servers"])
    assert "374,000" in line
    assert "4,000" in line
    assert "1206 tools" in line
    assert "9 tools" in line
    assert "smaller" in line  # ratio phrasing


def test_render_report_structure():
    md = render_report(PAYLOAD)
    assert "# prompt-to-mcp eval report" in md
    assert "gemini-3.5-flash" in md
    assert "## Context cost" in md
    assert "## Per-scenario results" in md
    assert "## Aggregate" in md
    # per-scenario rows for both servers
    assert "| repo-overview | naive | provider_error |" in md
    assert "| repo-overview | distilled | completed |" in md
    # provider_error surfaced in the non-completed breakdown
    assert "### Non-completed outcomes" in md
    assert "context length exceeded" in md


def test_render_report_capped_concession_labeled():
    payload = {**PAYLOAD, "naive_max_tools": 50}
    md = render_report(payload)
    assert "capped to 50 tools" in md
    assert "concession" in md.lower()


def test_write_run_creates_files(tmp_path):
    results_path, report_path = write_run(PAYLOAD, tmp_path / "run")
    assert results_path.exists() and report_path.exists()
    loaded = json.loads(results_path.read_text(encoding="utf-8"))
    assert loaded["model"] == "gemini-3.5-flash"
    assert "# prompt-to-mcp eval report" in report_path.read_text(encoding="utf-8")
