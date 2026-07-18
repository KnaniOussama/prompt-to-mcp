# mcp-distill

Naive OpenAPI→MCP conversion (one tool per endpoint) drowns agents in choices and
bloats context with raw JSON. **mcp-distill** turns any OpenAPI spec into a
curated MCP server — a handful of workflow-level tools instead of hundreds of
endpoint clones — and proves the curation is worth it with a built-in eval
harness that measures naive vs. distilled head-to-head. Naive 1:1 conversion is
the baseline every curated server has to beat.

## Install

```bash
uv sync
```

## Usage

```bash
uv run mcp-distill inspect <spec>
```

Where `<spec>` is a local file path or an `http(s)` URL to an OpenAPI 3.0/3.1
document (JSON or YAML). This prints a "naive conversion damage report":
operation counts, tag clusters, auth schemes, pagination heuristics, and the
estimated context-token cost of converting the spec 1:1.

More commands (`plan`, `build`, `eval`) land in later milestones — see
`DESIGN.md`.
