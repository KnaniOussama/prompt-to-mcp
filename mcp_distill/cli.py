"""mcp-distill CLI. Rendering only — all parsing/analysis lives in ingest.py / analyze.py."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from mcp_distill.analyze import SpecReport, analyze_spec
from mcp_distill.ingest import RefResolutionError, SpecLoadError, load_spec

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()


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


if __name__ == "__main__":
    app()
