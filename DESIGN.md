# prompt-to-mcp — Design Document

> Working name: `prompt-to-mcp`. Turn any OpenAPI spec into a **curated** MCP server —
> few workflow-level tools instead of hundreds of endpoint clones — and **prove** it's
> better with a built-in eval harness.

## 1. Problem

Naive OpenAPI→MCP conversion (FastMCP `from_openapi()`, openapi-mcp-generator, etc.)
produces one tool per endpoint. For real APIs (GitHub: 600+ operations) this drowns
the agent in choices, bloats context with raw JSON, and fails tasks. Every existing
tool leaves curation as manual work. Nobody measures the result.

**prompt-to-mcp** = the curation pass + the measurement, as a compiler.

## 2. Product surface (CLI)

```
prompt-to-mcp inspect <spec>                       # parse spec, print damage report for naive conversion
prompt-to-mcp plan <spec> "<description>" -o toolplan.yaml  # curate for THIS description -> editable ToolPlan
prompt-to-mcp plan <spec> --auto -o toolplan.yaml  # curate the whole API automatically
prompt-to-mcp build toolplan.yaml -o server/       # deterministic codegen -> FastMCP server package
prompt-to-mcp eval <spec> --server-dir server/     # run scenarios vs naive + distilled, emit report
```

The primary mode is prompt-first: the user describes the MCP server they want in
natural language, and curation designs the tool set to serve that description.
`--auto` curates the whole API instead (the original default). Either way, the
same design principle holds: **every LLM output is an editable artifact, never a
black box.** The user can hand-edit `toolplan.yaml` and rebuild without re-running
the LLM.

## 3. Pipeline architecture

```
spec.yaml
   │
   ▼
[1 INGEST]      parse + deref $refs, normalize (reuse existing OpenAPI tooling)
   │
   ▼
[2 ANALYZE]     deterministic, no LLM:
   │            - endpoint inventory, tag/path clusters, CRUD detection
   │            - auth schemes, pagination patterns
   │            - response schema size estimates (token cost per endpoint)
   │            → produces a compact "spec digest" (fits in one LLM context)
   ▼
[3 CURATE]      LLM pass:
   │            digest → proposed workflows → ToolPlan YAML
   │            (N high-level tools, agent-quality descriptions,
   │             endpoint composition, response field filters)
   ▼
[4 EMIT]        deterministic codegen (Jinja2 templates):
   │            ToolPlan → runnable FastMCP Python server
   │            - auth passthrough (env vars), pagination helpers
   │            - response filtering (explicit field allowlists)
   ▼
[5 EVAL]        scenario suite vs BOTH servers:
                - baseline = FastMCP.from_openapi(spec)  (the "before")
                - distilled = emitted server              (the "after")
                → report.md with the numbers
```

### Why the ToolPlan IR is central
- **Editable**: human reviews/tweaks before codegen.
- **Diff-friendly**: re-running `plan` shows what the LLM changed.
- **Cacheable**: `build` is deterministic and free; only `plan` and `eval` cost tokens.
- **Portable**: later we can emit TypeScript from the same IR (v2).

### ToolPlan schema (sketch)

```yaml
api: github
version: 1
tools:
  - name: search_and_summarize_issues
    intent: "Find issues matching criteria across repos and return key fields"
    description: >   # written FOR the agent, not for humans
      Search GitHub issues. Use when the user asks about issues, bugs, or PRs
      matching criteria. Returns at most 20 results with number, title, state,
      assignee, updated_at.
    endpoints:
      - GET /search/issues
    params:
      query: {type: string, required: true, maps_to: q}
      limit: {type: integer, default: 20, maps_to: per_page}
    response_filter:
      fields: [items[].number, items[].title, items[].state,
               items[].assignee.login, items[].updated_at]
    errors:
      403: "Rate limited — tell the user to wait, do not retry."
```

## 4. Eval harness design

A clean experiment: same agent model, same harness, same scenarios; only the
tool surface differs.

**Scenario** (also editable YAML):
```yaml
- id: find-stale-issues
  prompt: "Find open issues in <org/repo> not updated in 30 days and list their assignees."
  success:
    kind: assertion            # programmatic check preferred
    check: "response mentions issues X, Y and assignees A, B"   # or an API-state assertion for write tasks
  max_steps: 10
```

**Judging hierarchy** (cheapest sufficient wins):
1. Programmatic assertion (API state check / expected values present) — preferred
2. LLM-as-judge with rubric — fallback for open-ended tasks

**Metrics per server, per scenario (N trials):**
- Task success rate
- Tool calls used (incl. wrong-tool selections)
- Tokens (input/output) — the context-bloat story
- Wall time

**Cost controls:** HTTP record/replay (VCR-style cassettes) so re-runs and CI are
free; small N (3–5 trials); agent runs on a mid-tier model (curation should help
mid-tier models most).

**Safety:** read-only scenario tier by default; write scenarios only against
sandbox targets (dedicated GitHub org, Stripe test mode).

## 5. Tech stack

- Python ≥3.12, `uv` for packaging
- FastMCP (runtime + naive baseline), Typer (CLI), Pydantic (ToolPlan schema), Jinja2 (codegen)
- Anthropic and OpenAI-compatible SDKs for curation pass + eval agent loop
- pytest; cassettes for HTTP replay

## 6. Milestones

| # | Deliverable | Definition of done |
|---|-------------|--------------------|
| M0 | Scaffold + `inspect` | `prompt-to-mcp inspect github.yaml` prints op count, clusters, naive tool count, est. schema tokens |
| M1 | `plan` | Produces valid, human-readable ToolPlan for GitHub spec; schema validated |
| M2 | `build` | Emitted server runs, tools callable from Claude Code against real API |
| M3 | `eval` | Baseline vs distilled report with all four metrics on ≥5 scenarios |
| M4 | Demo + README | GitHub headline numbers, Stripe second example, quickstart |

## 7. Risks & mitigations

- **Huge specs blow the curation context** → the ANALYZE digest is the mitigation; curate per-cluster if still too big, then a merge pass.
- **Eval cost** → cassettes, small N, mid-tier agent model.
- **Codegen correctness** → emitted code is boring templated Python; unit tests per template; `build` includes a smoke-run.
- **Gram (Speakeasy) overlap** → they're commercial + manual-curation UI; we're OSS + LLM-assisted + measured. Keep the eval as the moat.
- **GitHub eval flakiness** (rate limits, live data) → cassettes for CI; live mode only for headline numbers.
