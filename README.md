# mcp-distill

Turn a large OpenAPI spec into a **small, curated** MCP server, and measure the
difference against the naive one-tool-per-endpoint conversion using the same agent.

```
GitHub REST API      1,206 operations   →   9 curated tools
Tool-definition cost  ~414,263 tokens    →   ~1,758 tokens   (236× smaller)
```

The naive conversion's tool list alone is **~13× larger than a 32k-token context
window**. It cannot fit before the agent reads a single word of the task. The curated
server fits with ~18× headroom.

---

## The number that matters: context

Every request an agent makes carries the full tool list. Here is what each server puts
on the wire before any work happens, drawn to scale against a 32k model window:

```
naive      1,206 tools │ ████████████████████████████████████████  414,263 tok   12.6× OVER ✗
32k window  (ceiling)  │ ███                                         32,768 tok
distilled      9 tools │ ▏                                            1,758 tok   18.6× under ✓
```

This gap is arithmetic, not a benchmark artifact. It decides the outcome before the
model runs:

| Provider behavior on an oversized tool list | What mcp-distill does |
|---|---|
| **Strict** (Anthropic, OpenAI): reject the request | records a `provider_error` with the provider's text |
| **Lenient** (Ollama): *silently truncate* and answer from a mangled list | a pre-flight `--model-context` guard refuses it first, so you never get a dishonest run |

## The head-to-head run

Same agent (`qwen2.5:7b`, local via Ollama), same 5 read-only GitHub scenarios, same
harness. The only variable is the tool surface. Distilled ran live against GitHub;
naive was refused by the context guard.

| Scenario | distilled (3 trials) | naive |
|---|---|---|
| repo-overview  | `███` 3/3 | refused |
| repo-metadata  | `███` 3/3 | refused |
| list-branches  | `███` 3/3 | refused |
| repo-language  | `███` 3/3 | refused |
| search-repo    | `█░░` 1/3 | refused |
| **Total** | **13/15 (87%)** | **0/5 — never ran** |

Distilled task cost: ~4,900 tokens per completed task, ~76 s total agent compute across
all 15 trials. Full artifacts: [`eval_runs/headline/`](eval_runs/headline/).

### What this does and does not show

Being straight about the evidence, because the framing matters:

- **Decisive:** the context result. 414k tokens do not fit a 32k model. No amount of
  agent skill changes that. Curation is the only thing that makes the API usable at all
  on a small-context model.
- **Suggestive, not conclusive:** the 87% task-success figure. It is one 7B model, 3
  trials, and 5 tasks. Two of those tasks (`repo-language`, `search-repo`) are partly
  answerable from the model's own memory, so "distilled passed" is not proof the tools
  did the work. The `search-repo` 1/3 shows how noisy a small model gets.
- **Not yet tested:** a fair fight on a model that fits *both* surfaces (e.g. capping
  the naive baseline with `--naive-max-tools` so it competes rather than gets refused).
  That is the experiment that would isolate curation quality from the context ceiling.
  The harness supports it; this run does not use it. See
  [Limitations](#methodology-and-limitations).

The honest one-line summary: mcp-distill proves the **context problem** cleanly and
demonstrates a **plausible task benefit**.

---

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
| `plan` | 1 LLM call | Propose N workflow tools → **editable ToolPlan YAML**. |
| `build` | free | Compile the ToolPlan into a runnable FastMCP package. |
| `eval` | LLM per trial | Run scenarios against both servers, emit a report. |

**The ToolPlan YAML is the design decision.** The model proposes the curation; a human
reviews, diffs, and hand-edits it; `build` turns it into code with no model in the loop.
No black boxes, and iteration is free because only `plan` and `eval` spend tokens.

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

## Quickstart

```bash
git clone <this-repo> && cd mcp-distill && uv sync
```

The petstore spec ships in the repo, so this runs end to end out of the box.
`inspect`, `plan`, and `build` also accept an `http(s)` URL in place of a file path.

```bash
# 1 — what a naive conversion would cost you
mcp-distill inspect tests/fixtures/petstore.yaml

# 2 — curate it (the one paid step) into an editable ToolPlan
mcp-distill plan tests/fixtures/petstore.yaml -o petstore.toolplan.yaml \
    --provider anthropic --model claude-sonnet-5
#   → open petstore.toolplan.yaml and edit it if you disagree with the model

# 3 — compile the plan into a server (free, deterministic)
mcp-distill build petstore.toolplan.yaml --spec tests/fixtures/petstore.yaml \
    -o generated/petstore
```

To reproduce the GitHub headline you need its OpenAPI description (~13 MB, not checked
in) and a running Ollama:

```bash
mkdir -p specs && curl -L -o specs/api.github.com.json \
  https://raw.githubusercontent.com/github/rest-api-description/main/descriptions/api.github.com/api.github.com.json

# distilled: 3 trials, live GitHub (needs GITHUB_V3_REST_API_TOKEN exported)
PYTHONUTF8=1 mcp-distill eval specs/api.github.com.json --server-dir generated/github \
    --scenarios scenarios/github.yaml -o eval_runs/headline --only distilled --trials 3 \
    --provider ollama --model qwen2.5:7b --model-context 32768

# naive: the guard fires → 5 provider_error rows
PYTHONUTF8=1 mcp-distill eval specs/api.github.com.json --server-dir generated/github \
    --scenarios scenarios/github.yaml --only naive --trials 1 \
    --provider ollama --model qwen2.5:7b --model-context 32768
```

## Any model, any provider

The LLM layer speaks Anthropic-native or the OpenAI chat protocol, so the two ends of
this project ran on **two vendors with zero code changes**: curation on a free-tier
**Gemini**, the eval on a **local 7B** via Ollama.

| Preset (`--provider`) | Protocol | Base URL |
|---|---|---|
| `anthropic` | anthropic | SDK default |
| `glm` | anthropic | `api.z.ai/api/anthropic` |
| `kimi` | anthropic | `api.moonshot.ai/anthropic` |
| `openrouter` | openai | `openrouter.ai/api/v1` |
| `ollama` | openai | `localhost:11434/v1` |

Custom gateway: `--base-url <url> --api-protocol openai|anthropic`. Precedence is CLI
flags → env vars → `.env` → preset. Run `mcp-distill providers` for the full list.

Two provider quirks this shook out, both handled in
[`mcp_distill/llm.py`](mcp_distill/llm.py):

- **Gemini thought signatures.** On multi-turn tool use Gemini attaches an opaque
  `thought_signature` to each call and rejects the next turn unless it is echoed back
  verbatim. `ToolCallRequest.extra` carries that passthrough through the agent loop.
- **Reasoning tokens count against `max_tokens`.** Some gateways bill hidden thinking
  tokens to the output budget, so a small cap starves the visible answer. The budget is
  configurable (32k default) with a truncation-aware retry.

## Methodology and limitations

For each `(server, scenario, trial)` the harness runs an agent loop and records the
outcome, task success, tool-call count, token usage, and wall time. Outcomes are typed:

- `completed` — the agent answered; `success` says whether it passed the checks.
- `provider_error` — the provider rejected the request, **or** the `--model-context`
  guard refused an oversized tool surface before running it.
- `harness_error` — an exception inside one trial. It never crashes the whole run.

Success is checked cheapest-first: substring / regex on non-drifting facts, with an
LLM-as-judge rubric fallback for open-ended answers.

**Known limits** (so the numbers aren't oversold):

| Limitation | Effect |
|---|---|
| `chars/4` token estimator | context figures are order-of-magnitude, not a tokenizer |
| N = 3 trials, 1 small local model | success rates are noisy and model-specific |
| No no-tools control | some scenarios are answerable from model memory |
| Naive never run *fitted* | the win leans on the context ceiling, not proven tool quality |
| Read-only scenarios only | generated write paths exist but aren't eval'd here |
| LLM-as-judge fallback | can misjudge open-ended answers |

## Repo map

| Path | What |
|---|---|
| `mcp_distill/ingest.py`, `analyze.py` | Spec loading + the deterministic damage report |
| `mcp_distill/curate.py`, `toolplan.py` | LLM curation pass + the ToolPlan schema |
| `mcp_distill/emit.py`, `templates/` | ToolPlan → FastMCP codegen (Jinja2) |
| `mcp_distill/evalrun.py`, `evalspec.py`, `evalreport.py` | The eval harness |
| `mcp_distill/llm.py` | Provider-pluggable LLM layer (both protocols) |
| `mcp_distill/cli.py` | The `inspect / plan / build / eval` CLI |
| `scenarios/`, `generated/github/`, `eval_runs/headline/` | Scenarios, the curated server, the run |

## Milestones

`M0` scaffold + `inspect` · `M1` `plan` (pluggable curation → ToolPlan) ·
`M2` `build` (dispatch, auth inference, response filtering) ·
`M3` `eval` (agent loop, both-protocol tool calls, report) ·
`M4` hardening (429 backoff, `--pace`, context guard), packaging, GitHub headline.

## License

MIT — see [`LICENSE`](LICENSE).
