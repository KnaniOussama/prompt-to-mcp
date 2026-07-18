# mcp-distill

Turn any OpenAPI spec into a **curated** MCP server — a handful of workflow-level
tools instead of one clone per endpoint — and **prove** the curation is worth it
with a built-in eval harness that runs the naive and distilled servers
head-to-head through the same agent.

GitHub's REST API, measured by this repo:

| | Naive 1:1 conversion | Curated (mcp-distill) |
|---|---|---|
| Tools | **1,206** (one per operation) | **9** workflow tools |
| Tool-definition context | **~414,263 tokens** | **~1,758 tokens** (236× smaller) |
| Fits a 32k-context model? | **No** | Yes |

The naive conversion doesn't just score worse — **it does not fit.** 414k tokens of
tool definitions overflow any mainstream context window. Strict providers reject the
request; lenient ones (Ollama) *silently truncate* it and answer from a mangled tool
list. mcp-distill's harness detects both: a `provider_error` outcome taxonomy for the
rejections, and a pre-flight context guard for the silent-truncation case.

### Head-to-head eval (same model, same scenarios, only the tool surface differs)

Agent model: `qwen2.5:7b` (local, via Ollama). 5 read-only GitHub scenarios.

| Scenario | naive | distilled |
|---|---|---|
| repo-overview | `provider_error` (guard) | 3/3 pass |
| repo-metadata | `provider_error` (guard) | 3/3 pass |
| search-repo | `provider_error` (guard) | 1/3 pass |
| list-branches | `provider_error` (guard) | 3/3 pass |
| repo-language | `provider_error` (guard) | 3/3 pass |
| **Aggregate** | **0/5 — every trial refused** | **13/15 completed & correct (87%)** |

- **naive**: refused up front by the `--model-context 32768` guard — its 414k-token
  tool list would be silently truncated by Ollama, so every trial is recorded as an
  honest `provider_error` rather than run into garbage.
- **distilled**: all trials completed; the successes/failures are the small local
  model's real answers against live GitHub, reported as-is (no retry-shopping).

Total eval compute: ~76 s across the 15 distilled trials (the naive guard check is
instant). Full artifacts: [`eval_runs/headline/`](eval_runs/headline/).

---

## The problem

Naive OpenAPI→MCP conversion (`FastMCP.from_openapi()`, `openapi-mcp-generator`, and
friends) emits **one tool per endpoint**. For a real API that means hundreds or
thousands of near-identical tools. It drowns the agent's tool-selection step, bloats
every request with raw endpoint JSON, and — as shown above — can exceed the model's
context before the agent reads a single word of the task. FastMCP's own author
[recommends against shipping `from_openapi()` output to production](https://gofastmcp.com/servers/openapi)
for exactly this reason. Every existing generator leaves curation as manual work, and
none measures the result.

## The approach

A four-stage pipeline, each stage a plain CLI command:

```
inspect  →  plan  →  build  →  eval
```

- **`inspect`** — deterministic. Parse the spec, print a "naive-conversion damage
  report": operation count, tag clusters, auth, pagination, estimated context cost.
- **`plan`** — the one LLM pass. Emits an **editable `ToolPlan` YAML**: N high-level
  tools with agent-quality descriptions, endpoint composition, and response field
  allowlists.
- **`build`** — deterministic Jinja2 codegen. `ToolPlan` → a runnable, self-contained
  FastMCP server package. No LLM, no tokens, free and repeatable.
- **`eval`** — run task scenarios against both servers with one agent model; emit
  `report.md` + `results.json`.

**The core design decision is the ToolPlan IR.** The LLM *proposes* the curation; a
human can read, diff, and hand-edit the YAML; `build` then turns it into code
deterministically. Every LLM output is an editable artifact, never a black box — and
because `build` is free, you iterate on the plan without re-spending tokens.

## Quickstart

```bash
git clone <this-repo> && cd mcp-distill
uv sync
```

### Point it at any model

The LLM layer is provider-pluggable: Anthropic-native, or anything speaking the
OpenAI chat-completions protocol. Presets (`--provider`):

| Preset | Protocol | Base URL |
|---|---|---|
| `anthropic` | anthropic | (SDK default) |
| `glm` | anthropic | `https://api.z.ai/api/anthropic` |
| `kimi` | anthropic | `https://api.moonshot.ai/anthropic` |
| `openrouter` | openai | `https://openrouter.ai/api/v1` |
| `ollama` | openai | `http://localhost:11434/v1` |

Or point at any custom gateway with `--base-url <url> --api-protocol openai|anthropic`.
Config precedence: **CLI flags > env vars > `.env` in CWD > preset defaults**. Set the
key with `MCP_DISTILL_API_KEY` (or an `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` fallback);
local Ollama needs no key. Run `mcp-distill providers` to see it all.

### The four commands — on the bundled petstore, then GitHub

The petstore spec ships in the repo (`tests/fixtures/petstore.yaml`), so this runs
end to end out of the box. `inspect`/`plan`/`build` also accept an `http(s)` URL in
place of a local path.

```bash
# 1. See the damage a naive conversion would do
mcp-distill inspect tests/fixtures/petstore.yaml

# 2. Curate it (one LLM pass) into an editable ToolPlan
mcp-distill plan tests/fixtures/petstore.yaml -o petstore.toolplan.yaml \
    --provider anthropic --model claude-sonnet-5
#    ^ edit petstore.toolplan.yaml by hand if you like

# 3. Build a runnable FastMCP server (deterministic, free)
mcp-distill build petstore.toolplan.yaml --spec tests/fixtures/petstore.yaml \
    -o generated/petstore
```

For the GitHub headline you need its OpenAPI description, which is ~13 MB and **not
checked in** — fetch it first, then run the eval:

```bash
mkdir -p specs && curl -L -o specs/api.github.com.json \
  https://raw.githubusercontent.com/github/rest-api-description/main/descriptions/api.github.com/api.github.com.json

# 4. Measure naive vs distilled (the curated GitHub server is committed at generated/github)
mcp-distill eval specs/api.github.com.json --server-dir generated/github \
    --scenarios scenarios/github.yaml -o eval_runs/mine \
    --provider ollama --model qwen2.5:7b --model-context 32768
```

GitHub's spec is 1,206 operations: the naive baseline fails to fit while the distilled
9-tool server sails through.

## Eval methodology

A clean experiment: **identical agent model, harness, and scenarios — only the tool
surface differs.** For each `(server, scenario, trial)` the harness runs an agent loop
and records the outcome, task success, tool-call count, token usage, and wall time.

Outcome taxonomy (honest about *how* a run fails, not just *that* it did):

- **`completed`** — the agent produced a final answer; `success` says whether it
  passed the scenario's checks.
- **`provider_error`** — the provider rejected the request (context/TPM/quota), **or**
  the pre-flight `--model-context` guard refused the server because its tool
  definitions would be silently truncated. A result, recorded with its reason — never
  a silent truncation passed off as a real run.
- **`harness_error`** — an exception inside one trial (tool exec or judge). One bad
  trial never crashes the whole eval.

Success is judged cheapest-sufficient-first: substring / regex checks on facts that
don't drift, with an **LLM-as-judge** rubric fallback for open-ended answers.

**Reproduce the headline run** (needs Ollama with `qwen2.5:7b`, and
`GITHUB_V3_REST_API_TOKEN` exported for the distilled server's live calls):

```bash
# distilled: 3 trials, live GitHub
PYTHONUTF8=1 mcp-distill eval specs/api.github.com.json --server-dir generated/github \
    --scenarios scenarios/github.yaml -o eval_runs/headline --only distilled --trials 3 \
    --provider ollama --model qwen2.5:7b --model-context 32768

# naive: the guard fires -> provider_error rows
PYTHONUTF8=1 mcp-distill eval specs/api.github.com.json --server-dir generated/github \
    --scenarios scenarios/github.yaml --only naive --trials 1 \
    --provider ollama --model qwen2.5:7b --model-context 32768
```

The distilled and naive runs above land in separate directories; the committed
[`eval_runs/headline/`](eval_runs/headline/) merges both into one before/after report.

**Honest limitations.** The context figure uses a `chars/4` token estimator (order-of-
magnitude, not a tokenizer). Success uses an LLM-as-judge fallback for open-ended
checks, which can misjudge. N = 3 trials is small. A single, small (7B) local agent
model is one point on the curve — curation should help every model, but the absolute
success numbers are this model's. Scenarios are read-only GitHub tasks; write paths are
generated but not eval'd here.

## Provider pluggability, proven end to end

The two ends of this project ran on **two different models from two vendors**, with no
code changes — just flags:

- **Curation** (`plan`) was generated by a free-tier cloud model (Google Gemini).
- **The eval** ran on a **local 7B** (`qwen2.5:7b`) via Ollama.

"Bring any model" is literal. Getting there surfaced two real provider quirks, each
handled in [`mcp_distill/llm.py`](mcp_distill/llm.py):

- **Gemini 3 thought signatures.** On multi-turn tool use, Gemini attaches an opaque
  `thought_signature` to each function call and *rejects the next turn* if it isn't
  echoed back verbatim. The neutral `ToolCallRequest.extra` field carries this opaque
  passthrough through the agent loop and re-emits it on the following request.
- **Reasoning tokens inside the output budget.** Some gateways count a model's hidden
  *thinking* tokens against `max_tokens`, so a modest cap can leave no room for the
  visible answer. The output budget is configurable (default 32k for `plan`) with a
  truncation-aware retry, so reasoning models don't get cut off mid-JSON.

## Repo map

| Path | What |
|---|---|
| `mcp_distill/ingest.py`, `analyze.py` | Spec loading + the deterministic damage report |
| `mcp_distill/curate.py`, `toolplan.py` | The LLM curation pass and the ToolPlan schema |
| `mcp_distill/emit.py`, `templates/` | Deterministic ToolPlan → FastMCP codegen |
| `mcp_distill/evalrun.py`, `evalspec.py`, `evalreport.py` | The eval harness |
| `mcp_distill/llm.py` | Provider-pluggable LLM layer (both protocols) |
| `mcp_distill/cli.py` | The `inspect / plan / build / eval` CLI |
| `scenarios/` | Editable eval scenarios (YAML) |
| `generated/github/` | The curated GitHub server (9 tools) |
| `eval_runs/headline/` | The head-to-head run behind the numbers above |

## Milestones

- **M0** — scaffold + `inspect` (damage report).
- **M1** — `plan`: provider-pluggable LLM curation → editable ToolPlan.
- **M2** — `build`: deterministic ToolPlan → FastMCP codegen; dispatch, auth inference,
  response filtering.
- **M3** — `eval`: scenarios, agent loop, both-protocol chat-with-tools, report.
- **M4** — hardening (429 backoff, `--pace`, pre-flight context guard), packaging, and
  the GitHub headline run + this README.

## License

MIT — see [`LICENSE`](LICENSE).
