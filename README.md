# mcp-distill

Compile a large OpenAPI spec into a small, curated MCP server, then measure it
against the naive one-tool-per-endpoint conversion with the same agent.

```
GitHub REST API      1,206 operations   →   9 curated tools
Tool-definition cost  ~414,263 tokens   →   ~1,758 tokens   (236× smaller)
```

## Why context is the headline

Every request an agent makes carries the full tool list. Drawn to scale against a
32k-token model window:

```
naive      1,206 tools │ ████████████████████████████████████████  414,263 tok   12.6× over ✗
32k window   (ceiling) │ ███                                         32,768 tok
distilled      9 tools │ ▏                                            1,758 tok   18.6× under ✓
```

The naive tool list alone is about 13 times larger than the entire window. It cannot
fit before the agent reads a single word of the task. Providers differ in how they
fail, and the harness records both honestly:

| Provider behavior on an oversized tool list | What the harness does |
|---|---|
| Strict (Anthropic, OpenAI): reject the request | records `provider_error` with the provider's message |
| Lenient (Ollama): silently truncate the list and run anyway | a pre-flight `--model-context` guard refuses the run, so a mangled tool list is never passed off as a result |

## The head-to-head run

Same agent (`qwen2.5:7b`, local via Ollama), same 5 read-only GitHub scenarios, same
harness. The only variable is the tool surface. Distilled ran live against
api.github.com; naive was refused by the context guard.

| | naive (1,206 tools) | distilled (9 tools) |
|---|---|---|
| Trials run | 0 of 5 (does not fit a 32k model) | 15 of 15 |
| Correct answers | 0 | 13 of 15 (87%) |
| Tokens per completed task | n/a | ~4,900 |
| Total agent compute | 0 s | ~76 s |

```mermaid
xychart-beta
    title "Distilled server: trials passed per scenario (3 trials each)"
    x-axis ["repo-overview", "repo-metadata", "list-branches", "repo-language", "search-repo"]
    y-axis "trials passed" 0 --> 3
    bar [3, 3, 3, 3, 1]
```

The weak scenario is also the expensive one. `search-repo` passed 1 of 3 trials and
consumed about 2.7 times the input tokens of any other task. A small model that cannot
decide between similar options flails, and flailing costs tokens:

```mermaid
xychart-beta
    title "Mean input tokens per task, by scenario"
    x-axis ["repo-overview", "repo-metadata", "list-branches", "repo-language", "search-repo"]
    y-axis "input tokens" 0 --> 10000
    bar [3582, 4062, 3448, 3401, 9569]
```

Full artifacts: [`eval_runs/headline/`](eval_runs/headline/).

### What the numbers show, and what they don't

The context result is decisive. 414k tokens of tool definitions do not fit a 32k
model, no matter how capable the agent is. On small-context models, curation is what
makes the API usable at all.

The 87% shows the pipeline works end to end: an LLM-designed tool surface, compiled to
code, drove live API calls well enough for a 7B model to answer correctly. It is not
yet proof that curation beats a naive server that *fits*. That comparison (cap the
naive baseline with `--naive-max-tools` on a large-context model, add a no-tools
control) is supported by the harness and is the next experiment worth running. See
[Methodology and limitations](#methodology-and-limitations).

## How it works

Four commands. One of them costs tokens.

```mermaid
flowchart LR
    S["OpenAPI spec<br/>(1,206 ops)"] --> I["inspect<br/><i>damage report</i>"]
    I --> P["plan<br/><i>1 LLM pass</i>"]
    P --> Y[["ToolPlan YAML<br/>editable, diffable"]]
    Y --> B["build<br/><i>deterministic codegen</i>"]
    B --> M["FastMCP server<br/>(9 tools)"]
    M --> E["eval<br/><i>naive vs distilled</i>"]
    style Y fill:#fde68a,stroke:#b45309,color:#000
    style P fill:#bfdbfe,stroke:#1e40af,color:#000
```

| Command | Cost | What it does |
|---|---|---|
| `inspect` | free | Parse the spec, print the naive-conversion damage report. |
| `plan` | 1 LLM pass | Propose N workflow tools as an editable ToolPlan YAML. |
| `build` | free | Compile the ToolPlan into a runnable FastMCP package. |
| `eval` | LLM per trial | Run scenarios against both servers, emit a report. |

The ToolPlan YAML is the design decision the rest hangs on. The model proposes the
curation; a human reviews and hand-edits the YAML; `build` turns it into code with no
model in the loop. Nothing the LLM produces is a black box, and iterating on a plan is
free because only `plan` and `eval` spend tokens.

```yaml
# one of the 9 GitHub tools, as it appears in the editable plan
- name: get_repository_overview
  intent: Repo metadata, branches, and language stats in one call.
  read_only: true
  endpoints: [GET /repos/{owner}/{repo}, GET .../branches, GET .../languages]
  dispatch: { mode: aggregate }
  response_filter:
    fields: [full_name, description, language, stargazers_count, open_issues_count, ...]
```

## Compared to the alternatives

| | `FastMCP.from_openapi` | openapi-mcp-generator | Speakeasy Gram | mcp-distill |
|---|---|---|---|---|
| Conversion | 1:1 at runtime | 1:1 codegen (TS) | hosted platform | curated codegen (Python) |
| Curation | manual RouteMap rules | manual pruning | manual, in a UI | LLM proposes, human edits YAML |
| Measures the result | no | no | no | built-in eval harness |
| Open source | yes | yes | no | yes |

FastMCP's own author [recommends against shipping `from_openapi()` output to
production](https://jlowin.dev/blog/stop-converting-rest-apis-to-mcp). Every generator
in this table leaves curation as manual work; none of them measures whether the result
is usable by an agent. Those two gaps are what mcp-distill fills.

## Quickstart

```bash
git clone <this-repo> && cd mcp-distill && uv sync
```

The petstore spec ships in the repo, so this runs end to end out of the box.
`inspect`, `plan`, and `build` also accept an `http(s)` URL in place of a file path.

```bash
# 1. what a naive conversion would cost you
mcp-distill inspect tests/fixtures/petstore.yaml

# 2. curate it (the one paid step) into an editable ToolPlan
mcp-distill plan tests/fixtures/petstore.yaml -o petstore.toolplan.yaml \
    --provider anthropic --model claude-sonnet-5
#    then open petstore.toolplan.yaml and edit anything you disagree with

# 3. compile the plan into a server (free, deterministic)
mcp-distill build petstore.toolplan.yaml --spec tests/fixtures/petstore.yaml \
    -o generated/petstore
```

To reproduce the GitHub numbers you need its OpenAPI description (~13 MB, not checked
in), a running Ollama, and a GitHub token:

```bash
mkdir -p specs && curl -L -o specs/api.github.com.json \
  https://raw.githubusercontent.com/github/rest-api-description/main/descriptions/api.github.com/api.github.com.json

# distilled: 3 trials, live GitHub (needs GITHUB_V3_REST_API_TOKEN exported)
PYTHONUTF8=1 mcp-distill eval specs/api.github.com.json --server-dir generated/github \
    --scenarios scenarios/github.yaml -o eval_runs/headline --only distilled --trials 3 \
    --provider ollama --model qwen2.5:7b --model-context 32768

# naive: the guard fires and records 5 provider_error rows
PYTHONUTF8=1 mcp-distill eval specs/api.github.com.json --server-dir generated/github \
    --scenarios scenarios/github.yaml --only naive --trials 1 \
    --provider ollama --model qwen2.5:7b --model-context 32768
```

## Any model, any provider

The LLM layer speaks Anthropic-native or the OpenAI chat protocol. The two ends of
this project ran on different vendors with zero code changes: curation on a free-tier
Gemini, the eval on a local 7B via Ollama.

| Preset (`--provider`) | Protocol | Base URL |
|---|---|---|
| `anthropic` | anthropic | SDK default |
| `glm` | anthropic | `api.z.ai/api/anthropic` |
| `kimi` | anthropic | `api.moonshot.ai/anthropic` |
| `openrouter` | openai | `openrouter.ai/api/v1` |
| `ollama` | openai | `localhost:11434/v1` |

Custom gateways work with `--base-url <url> --api-protocol openai|anthropic`.
Precedence is CLI flags, then env vars, then `.env`, then preset defaults. Run
`mcp-distill providers` for the full picture.

Running on real providers surfaced two quirks, both handled in
[`mcp_distill/llm.py`](mcp_distill/llm.py):

- Gemini 3 attaches an opaque `thought_signature` to each tool call and rejects the
  next turn unless it is echoed back verbatim. The neutral `ToolCallRequest.extra`
  field carries it through the agent loop.
- Some gateways count a model's hidden reasoning tokens against `max_tokens`, so a
  modest cap starves the visible answer. The output budget is configurable (32k
  default) with a truncation-aware retry.

## Methodology and limitations

For each `(server, scenario, trial)` the harness runs an agent loop and records the
outcome, task success, tool-call count, token usage, and wall time. Outcomes are
typed so a failed run can never masquerade as a real one:

- `completed`: the agent answered; `success` says whether it passed the checks.
- `provider_error`: the provider rejected the request, or the `--model-context` guard
  refused an oversized tool surface before running it.
- `harness_error`: an exception inside one trial. It never crashes the whole run.

Success is checked cheapest-first: substring and regex checks on facts that don't
drift, with an LLM-as-judge rubric as fallback for open-ended answers.

Known limits:

| Limitation | Effect |
|---|---|
| `chars/4` token estimator | context figures are order-of-magnitude, not a tokenizer |
| N = 3 trials, 1 small local model | success rates are noisy and model-specific |
| No no-tools control | some scenarios are partly answerable from model memory |
| Naive never run *fitted* | the win leans on the context ceiling, not proven tool quality |
| Read-only scenarios only | generated write paths exist but aren't eval'd here |
| LLM-as-judge fallback | can misjudge open-ended answers |

## Repo map

| Path | What |
|---|---|
| `mcp_distill/ingest.py`, `analyze.py` | Spec loading and the deterministic damage report |
| `mcp_distill/curate.py`, `toolplan.py` | The LLM curation pass and the ToolPlan schema |
| `mcp_distill/emit.py`, `templates/` | ToolPlan to FastMCP codegen (Jinja2) |
| `mcp_distill/evalrun.py`, `evalspec.py`, `evalreport.py` | The eval harness |
| `mcp_distill/llm.py` | Provider-pluggable LLM layer (both protocols) |
| `mcp_distill/cli.py` | The `inspect / plan / build / eval` CLI |
| `scenarios/`, `generated/github/`, `eval_runs/headline/` | Scenarios, the curated server, the run behind the numbers |

## License

MIT. See [`LICENSE`](LICENSE).
