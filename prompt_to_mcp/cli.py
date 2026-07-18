"""prompt-to-mcp CLI. Rendering only; all parsing/analysis lives in ingest.py / analyze.py."""

from __future__ import annotations

import time
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from prompt_to_mcp.analyze import SpecReport, analyze_spec
from prompt_to_mcp.curate import CurationError, plan_spec
from prompt_to_mcp.emit import EmitError, EmitResult, emit_server
from prompt_to_mcp.evalreport import context_cost_line, write_run
from prompt_to_mcp.evalrun import EvalConfig, HarnessError, run_eval
from prompt_to_mcp.evalspec import EvalSpecError, load_scenarios
from prompt_to_mcp.ingest import RefResolutionError, SpecLoadError, load_spec
from prompt_to_mcp.llm import (
    ENV_API_KEY,
    ENV_API_PROTOCOL,
    ENV_BASE_URL,
    ENV_MODEL,
    FALLBACK_KEY_ENV,
    PRESETS,
    LLMConfigError,
    build_client,
    resolve_config,
    resolve_max_output_tokens,
)
from prompt_to_mcp.toolplan import (
    ToolPlan,
    ToolPlanError,
    assert_valid_against_spec,
    load_toolplan,
    save_toolplan,
)

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()


def _is_url(spec: str) -> bool:
    return spec.startswith("http://") or spec.startswith("https://")


def _load_spec_forgiving(spec: str) -> dict:
    """Load a spec, degrading gracefully if $ref resolution fails."""
    try:
        return load_spec(spec)
    except RefResolutionError as exc:
        console.print(
            f"[bold yellow]Warning:[/bold yellow] {exc}\n"
            "[yellow]Falling back to analysis without $ref resolution.[/yellow]"
        )
        return exc.raw_spec


@app.callback()
def main() -> None:
    """prompt-to-mcp: describe the MCP server you want, point at an OpenAPI spec,
    get a small curated FastMCP server plus an eval harness that measures it."""


def _render_report(report: SpecReport, spec: str) -> None:
    console.print(f"\n[bold]Naive conversion damage report[/bold] for [cyan]{spec}[/cyan]\n")

    if report.ref_resolution_failed:
        console.print(
            f"[bold yellow]Warning:[/bold yellow] {report.ref_resolution_error}\n"
        )

    overview = Table(title="API overview", show_header=False)
    overview.add_row("Title", report.title)
    overview.add_row("Version", report.version)
    overview.add_row("Servers", "\n".join(report.servers) or "(none declared)")
    console.print(overview)

    ops_table = Table(title="Operations")
    ops_table.add_column("Method")
    ops_table.add_column("Count", justify="right")
    for method, count in sorted(report.operations_by_method.items()):
        ops_table.add_row(method.upper(), str(count))
    ops_table.add_row("[bold]Total[/bold]", f"[bold]{report.operation_count}[/bold]")
    ops_table.add_row("Deprecated", str(report.deprecated_count))
    console.print(ops_table)

    naive_line = (
        f"[bold]Naive tool count:[/bold] {report.naive_tool_count} "
        "(one MCP tool per operation)"
    )
    if report.naive_tool_count_warning:
        naive_line += (
            "\n[bold red]Warning:[/bold red] more than 40 tools overwhelms an agent's "
            "tool-selection context — curation strongly recommended."
        )
    console.print(naive_line + "\n")

    cluster_title = "Tag clusters" if not report.used_path_fallback_clustering else (
        "Path-segment clusters (spec has no tags — fell back to first path segment)"
    )
    cluster_table = Table(title=cluster_title)
    cluster_table.add_column("Cluster")
    cluster_table.add_column("Operations", justify="right")
    for name, count in sorted(report.tag_clusters.items(), key=lambda kv: -kv[1]):
        cluster_table.add_row(name, str(count))
    console.print(cluster_table)

    auth_table = Table(title="Auth")
    auth_table.add_column("Scheme")
    auth_table.add_column("Type")
    if report.security_schemes:
        for scheme in report.security_schemes:
            auth_table.add_row(scheme.name, scheme.type or "(unknown)")
    else:
        auth_table.add_row("(none declared)", "")
    console.print(auth_table)

    console.print(
        f"\n[bold]Pagination heuristics:[/bold] {report.pagination_operation_count} "
        "operation(s) have a page/per_page/cursor/offset/limit parameter\n"
    )

    console.print(
        f"[bold]Estimated context cost of naive conversion:[/bold] "
        f"~{report.total_estimated_tokens:,} tokens across {report.operation_count} operations\n"
    )

    top_table = Table(title="Top 10 heaviest operations (estimated tokens)")
    top_table.add_column("Operation")
    top_table.add_column("Method")
    top_table.add_column("Path")
    top_table.add_column("Tokens", justify="right")
    for op_cost in report.top_token_operations:
        top_table.add_row(op_cost.name, op_cost.method.upper(), op_cost.path, str(op_cost.tokens))
    console.print(top_table)


@app.command()
def inspect(
    spec: str = typer.Argument(
        ..., help="Path to a local OpenAPI spec file, or an http(s) URL to one."
    ),
) -> None:
    """Parse SPEC and print a naive-conversion damage report."""
    try:
        parsed = load_spec(spec)
        report = analyze_spec(parsed)
    except RefResolutionError as exc:
        console.print(
            f"[bold yellow]Warning:[/bold yellow] {exc}\n"
            "[yellow]Falling back to analysis without $ref resolution.[/yellow]"
        )
        report = analyze_spec(
            exc.raw_spec,
            ref_resolution_failed=True,
            ref_resolution_error=str(exc),
        )
    except SpecLoadError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    _render_report(report, spec)


def _resolve_intent(
    *, description: str | None, intent_file: str | None, auto: bool
) -> str | None:
    """Resolve the curation intent from the CLI mode flags.

    Returns the description string in prompt-first mode, or None in --auto mode.
    Raises ValueError with a helpful message when the invocation is ambiguous or
    under-specified.
    """
    file_text: str | None = None
    if intent_file is not None:
        try:
            file_text = Path(intent_file).read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ValueError(f"could not read --intent-file {intent_file}: {exc}") from exc
        if not file_text:
            raise ValueError(f"--intent-file {intent_file} is empty.")

    if description is not None and file_text is not None:
        raise ValueError("Pass a DESCRIPTION argument or --intent-file, not both.")

    intent = description if description is not None else file_text

    if auto and intent is not None:
        raise ValueError(
            "Pass a description OR --auto, not both. --auto curates the whole API; "
            "a description curates the server you asked for."
        )
    if not auto and intent is None:
        raise ValueError(
            "Describe the MCP server you want as the DESCRIPTION argument, e.g.\n"
            '    prompt-to-mcp plan spec.json "a server for support agents to '
            'manage customers and refunds"\n'
            "or pass --auto to curate the whole API automatically."
        )
    return intent


@app.command()
def plan(
    spec: str = typer.Argument(
        ..., help="Path to a local OpenAPI spec file, or an http(s) URL to one."
    ),
    description: str | None = typer.Argument(
        None,
        help=(
            "Natural-language description of the MCP server you want. This drives "
            "curation: the tool set is designed to serve THIS description. Omit it "
            "and pass --auto to curate the whole API instead."
        ),
    ),
    auto: bool = typer.Option(
        False,
        "--auto",
        help="Automatically curate the whole API (no description needed).",
    ),
    intent_file: str | None = typer.Option(
        None,
        "--intent-file",
        help="Read the server description from a file (for long descriptions).",
    ),
    output: str = typer.Option(
        "toolplan.yaml", "-o", "--output", help="Where to write the ToolPlan YAML."
    ),
    provider: str | None = typer.Option(
        None,
        "--provider",
        help="Provider preset: anthropic, glm, kimi, openrouter, ollama. See `providers`.",
    ),
    model: str | None = typer.Option(None, "--model", help="Model id to use."),
    base_url: str | None = typer.Option(
        None, "--base-url", help="Custom API base URL (requires --api-protocol if no preset)."
    ),
    api_protocol: str | None = typer.Option(
        None, "--api-protocol", help="Wire protocol when using a custom base URL: anthropic|openai."
    ),
    max_tools: int = typer.Option(12, "--max-tools", help="Upper bound on curated tools."),
    max_output_tokens: int | None = typer.Option(
        None,
        "--max-output-tokens",
        help=(
            "Max output tokens per LLM call (default 32768; or "
            "P2M_MAX_OUTPUT_TOKENS). Reasoning models count their hidden "
            "thinking tokens against this budget, so keep it generous."
        ),
    ),
    include_clusters: str | None = typer.Option(
        None,
        "--include-clusters",
        help="Comma-separated cluster names to scope curation to (e.g. pets,store).",
    ),
) -> None:
    """Curate SPEC into an editable ToolPlan via an LLM pass.

    Describe the server you want as the DESCRIPTION argument (prompt-first mode),
    or pass --auto to curate the whole API automatically.
    """
    try:
        intent = _resolve_intent(description=description, intent_file=intent_file, auto=auto)
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    try:
        config = resolve_config(
            provider=provider, model=model, base_url=base_url, api_protocol=api_protocol
        )
        out_tokens = resolve_max_output_tokens(flag=max_output_tokens)
    except LLMConfigError as exc:
        console.print(f"[bold red]Config error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    try:
        parsed = _load_spec_forgiving(spec)
    except SpecLoadError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    client = build_client(config)
    clusters = [c.strip() for c in include_clusters.split(",") if c.strip()] if include_clusters else None
    source_url = spec if _is_url(spec) else None

    mode = "auto (whole API)" if intent is None else "prompt-first"
    where = (
        f"[dim]provider={config.provider or config.protocol} model={config.model}"
        + (f" base_url={config.base_url}" if config.base_url else "")
        + f" mode={mode}[/dim]"
    )
    console.print(f"Curating [cyan]{spec}[/cyan] {where}")
    if intent is not None:
        console.print(f"[dim]Description: {intent}[/dim]")

    try:
        with console.status("Curating…", spinner="dots") as status:
            plan_obj = plan_spec(
                parsed,
                client,
                source_url=source_url,
                max_tools=max_tools,
                include_clusters=clusters,
                intent=intent,
                max_output_tokens=out_tokens,
                on_progress=lambda msg: status.update(msg),
            )
    except ValueError as exc:  # e.g. unknown --include-clusters
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    except ToolPlanError as exc:
        console.print(f"[bold red]Validation error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    except CurationError as exc:
        console.print(f"[bold red]Curation failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    save_toolplan(plan_obj, output)
    _render_plan_summary(plan_obj, output)


def _render_plan_summary(plan_obj: ToolPlan, output: str) -> None:
    table = Table(title=f"ToolPlan for {plan_obj.api} ({len(plan_obj.tools)} tools)")
    table.add_column("Tool")
    table.add_column("Intent")
    table.add_column("Endpoints", justify="right")
    table.add_column("Read-only", justify="center")
    for tool in plan_obj.tools:
        table.add_row(
            tool.name,
            tool.intent,
            str(len(tool.endpoints)),
            "yes" if tool.read_only else "[bold red]no[/bold red]",
        )
    console.print(table)
    console.print(f"\n[green]Wrote[/green] {output}")
    console.print(
        f"[dim]Edit {output} freely, then run "
        f"`prompt-to-mcp build {output} --spec <spec> -o <dir>`.[/dim]"
    )


def _smoke_check(out_dir: str, expected: list[str]) -> list[str]:
    """Import the generated server in-process and return its registered tools.

    Raises RuntimeError if the code does not import or the registered tools do
    not match the plan exactly.
    """
    import asyncio
    import importlib
    import sys
    from pathlib import Path

    abs_dir = str(Path(out_dir).resolve())
    module_names = ("server", "api_client", "filters")
    inserted = abs_dir not in sys.path
    if inserted:
        sys.path.insert(0, abs_dir)
    saved = {m: sys.modules.pop(m, None) for m in module_names}
    try:
        importlib.invalidate_caches()
        server = importlib.import_module("server")
        tools = asyncio.run(server.mcp.list_tools())
        registered = sorted(t.name for t in tools)
    except Exception as exc:  # noqa: BLE001 - surfaced to the user as a build failure
        raise RuntimeError(f"generated server failed to import: {exc}") from exc
    finally:
        for m in module_names:
            sys.modules.pop(m, None)
            if saved[m] is not None:
                sys.modules[m] = saved[m]
        if inserted and abs_dir in sys.path:
            sys.path.remove(abs_dir)

    if registered != sorted(expected):
        raise RuntimeError(
            f"registered tools {registered} do not match the plan's tools "
            f"{sorted(expected)}."
        )
    return registered


@app.command()
def build(
    toolplan: str = typer.Argument(..., help="Path to a ToolPlan YAML (from `plan`)."),
    spec: str = typer.Option(
        ..., "--spec", help="The OpenAPI spec the plan was built against (param routing needs it)."
    ),
    output: str = typer.Option(..., "-o", "--output", help="Output directory for the server package."),
    base_url: str | None = typer.Option(
        None, "--base-url", help="Override the spec's first server URL (baked as a constant)."
    ),
) -> None:
    """Generate a runnable FastMCP server package from TOOLPLAN (deterministic)."""
    try:
        plan_obj = load_toolplan(toolplan)
    except (ToolPlanError, ValueError) as exc:
        console.print(f"[bold red]Invalid ToolPlan:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    try:
        parsed = _load_spec_forgiving(spec)
    except SpecLoadError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    try:
        assert_valid_against_spec(plan_obj, parsed)
    except ToolPlanError as exc:
        console.print(f"[bold red]Plan is inconsistent with the spec:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    try:
        result: EmitResult = emit_server(plan_obj, parsed, output, base_url=base_url)
    except EmitError as exc:
        console.print(f"[bold red]Codegen error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    _render_build_summary(result)

    for warning in result.warnings:
        console.print(f"[yellow]codegen warning:[/yellow] {warning}")

    console.print("\n[dim]Smoke check: importing the generated server…[/dim]")
    try:
        registered = _smoke_check(output, result.tool_names)
    except RuntimeError as exc:
        console.print(f"[bold red]Smoke check failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Smoke check passed[/green] — FastMCP registered "
        f"{len(registered)} tool(s): {', '.join(registered)}"
    )


def _render_build_summary(result: EmitResult) -> None:
    console.print(
        f"\n[green]Generated[/green] {len(result.tool_names)} tool(s) into "
        f"[cyan]{result.out_dir}[/cyan] (base URL: {result.base_url})"
    )
    table = Table(title="Files written")
    table.add_column("File")
    for f in result.files:
        table.add_row(f.name)
    console.print(table)


@app.command(name="eval")
def eval_cmd(
    spec: str = typer.Argument(
        ..., help="Path to the OpenAPI spec (local file or http(s) URL) the servers target."
    ),
    server_dir: str = typer.Option(
        ..., "--server-dir", help="Directory of the generated (distilled) server package."
    ),
    scenarios: str = typer.Option(
        "scenarios/github.yaml", "--scenarios", help="Scenarios YAML file."
    ),
    output: str | None = typer.Option(
        None, "-o", "--output", help="Run directory (default: eval_runs/<timestamp>)."
    ),
    trials: int = typer.Option(1, "--trials", help="Trials per (scenario × server)."),
    only: str = typer.Option(
        "both", "--only", help="Which server(s) to run: naive | distilled | both."
    ),
    naive_max_tools: int | None = typer.Option(
        None,
        "--naive-max-tools",
        help=(
            "OPT-IN concession: cap the naive baseline to N tools. Off by default. "
            "When used it is clearly labeled in the report — NOT a fair unconstrained baseline."
        ),
    ),
    provider: str | None = typer.Option(
        None, "--provider", help="Provider preset: anthropic, glm, kimi, openrouter, ollama."
    ),
    model: str | None = typer.Option(None, "--model", help="Agent model id."),
    base_url: str | None = typer.Option(
        None, "--base-url", help="Custom API base URL (requires --api-protocol if no preset)."
    ),
    api_protocol: str | None = typer.Option(
        None, "--api-protocol", help="Wire protocol for a custom base URL: anthropic|openai."
    ),
    max_output_tokens: int | None = typer.Option(
        None, "--max-output-tokens", help="Max output tokens per agent turn (default 4096)."
    ),
    model_context: int | None = typer.Option(
        None,
        "--model-context",
        help=(
            "Model context window in tokens. When set, any server whose tool "
            "definitions exceed it is refused up front — all its trials are "
            "recorded as provider_error rather than run into a silent truncation. "
            "Default: no check."
        ),
    ),
    pace: float = typer.Option(
        0.0,
        "--pace",
        help=(
            "Courtesy delay (seconds) inserted between chat calls to survive "
            "free-tier rate limits. Default 0. 429/quota errors are always "
            "retried with backoff regardless of this setting."
        ),
    ),
) -> None:
    """Run scenarios against the naive baseline and the distilled server, and emit a report.

    Exit code is 0 even when scenarios fail: the report IS the product. A
    non-zero exit means the harness itself could not run.
    """
    if only not in ("both", "naive", "distilled"):
        console.print("[bold red]Error:[/bold red] --only must be naive, distilled, or both.")
        raise typer.Exit(code=2)

    try:
        config_llm = resolve_config(
            provider=provider, model=model, base_url=base_url, api_protocol=api_protocol
        )
        out_tokens = resolve_max_output_tokens(flag=max_output_tokens) if max_output_tokens else 4096
    except LLMConfigError as exc:
        console.print(f"[bold red]Config error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    try:
        scenario_list = load_scenarios(scenarios)
    except EvalSpecError as exc:
        console.print(f"[bold red]Bad scenarios file:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    try:
        parsed = _load_spec_forgiving(spec)
    except SpecLoadError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    run_name = output or f"eval_runs/{time.strftime('%Y%m%d-%H%M%S')}"
    client = build_client(config_llm)

    where = (
        f"[dim]model={config_llm.model}"
        + (f" base_url={config_llm.base_url}" if config_llm.base_url else "")
        + "[/dim]"
    )
    console.print(
        f"Evaluating [cyan]{spec}[/cyan] · {len(scenario_list)} scenario(s) · "
        f"only={only} · trials={trials} {where}"
    )
    if naive_max_tools:
        console.print(
            f"[yellow]Concession:[/yellow] naive baseline capped to {naive_max_tools} tools "
            "(labeled in the report)."
        )

    eval_config = EvalConfig(
        spec=parsed,
        server_dir=server_dir,
        scenarios=scenario_list,
        trials=trials,
        only=only,
        naive_max_tools=naive_max_tools,
        max_output_tokens=out_tokens,
        pace=pace,
        model_context=model_context,
    )

    total = len(scenario_list) * trials * (2 if only == "both" else 1)
    try:
        with console.status("Running eval…", spinner="dots") as status:
            done = {"n": 0}

            def _progress(msg: str) -> None:
                done["n"] += 1
                status.update(f"[{done['n']}/{total}] {msg}")

            payload = run_eval(eval_config, client, run_name, on_progress=_progress)
    except HarnessError as exc:
        console.print(f"[bold red]Harness error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    results_path, report_path = write_run(payload, run_name)

    console.print(f"\n{context_cost_line(payload['servers'])}")
    _render_eval_summary(payload)
    console.print(f"\n[green]Wrote[/green] {report_path}")
    console.print(f"[green]Wrote[/green] {results_path}")


def _render_eval_summary(payload: dict) -> None:
    table = Table(title="Eval summary (per server)")
    table.add_column("Server")
    table.add_column("Trials", justify="right")
    table.add_column("Completed", justify="right")
    table.add_column("Success", justify="right")
    table.add_column("Total tokens", justify="right")
    for label in ("naive", "distilled"):
        rows = [r for r in payload["results"] if r["server"] == label]
        if not rows:
            continue
        completed = [r for r in rows if r["outcome"] == "completed"]
        n_success = sum(1 for r in completed if r["success"])
        total_tokens = sum(r["input_tokens"] + r["output_tokens"] for r in rows)
        table.add_row(
            label,
            str(len(rows)),
            str(len(completed)),
            f"{n_success}/{len(rows)}",
            f"{total_tokens:,}",
        )
    console.print(table)


@app.command()
def providers() -> None:
    """List provider presets and the environment variables that are picked up."""
    table = Table(title="Provider presets (--provider)")
    table.add_column("Preset")
    table.add_column("Protocol")
    table.add_column("Base URL")
    table.add_column("Default model")
    for name, preset in PRESETS.items():
        table.add_row(
            name,
            preset.protocol,
            preset.base_url or "(SDK default)",
            preset.default_model or "[dim](none — set --model)[/dim]",
        )
    console.print(table)

    env_table = Table(title="Environment variables (also read from a .env in the CWD)")
    env_table.add_column("Variable")
    env_table.add_column("Purpose")
    env_table.add_row(ENV_API_KEY, f"API key (fallbacks: {', '.join(FALLBACK_KEY_ENV)})")
    env_table.add_row(ENV_MODEL, "Model id")
    env_table.add_row(ENV_BASE_URL, "Custom base URL")
    env_table.add_row(ENV_API_PROTOCOL, "Wire protocol: anthropic | openai")
    console.print(env_table)

    console.print(
        "\n[dim]Precedence: CLI flags > environment variables > .env file > preset defaults.[/dim]"
    )


if __name__ == "__main__":
    app()
