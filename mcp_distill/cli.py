"""mcp-distill CLI. Rendering only — all parsing/analysis lives in ingest.py / analyze.py."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from mcp_distill.analyze import SpecReport, analyze_spec
from mcp_distill.curate import CurationError, plan_spec
from mcp_distill.ingest import RefResolutionError, SpecLoadError, load_spec
from mcp_distill.llm import (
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
from mcp_distill.toolplan import ToolPlan, ToolPlanError, save_toolplan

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
    """mcp-distill: turn any OpenAPI spec into a curated MCP server."""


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


@app.command()
def plan(
    spec: str = typer.Argument(
        ..., help="Path to a local OpenAPI spec file, or an http(s) URL to one."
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
            "MCP_DISTILL_MAX_OUTPUT_TOKENS). Reasoning models count their hidden "
            "thinking tokens against this budget, so keep it generous."
        ),
    ),
    include_clusters: str | None = typer.Option(
        None,
        "--include-clusters",
        help="Comma-separated cluster names to scope curation to (e.g. pets,store).",
    ),
) -> None:
    """Curate SPEC into an editable ToolPlan via an LLM pass."""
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

    where = (
        f"[dim]provider={config.provider or config.protocol} model={config.model}"
        + (f" base_url={config.base_url}" if config.base_url else "")
        + "[/dim]"
    )
    console.print(f"Curating [cyan]{spec}[/cyan] {where}")

    try:
        with console.status("Curating…", spinner="dots") as status:
            plan_obj = plan_spec(
                parsed,
                client,
                source_url=source_url,
                max_tools=max_tools,
                include_clusters=clusters,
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
        f"[dim]Edit {output} freely, then run `mcp-distill build` (coming in M2).[/dim]"
    )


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
