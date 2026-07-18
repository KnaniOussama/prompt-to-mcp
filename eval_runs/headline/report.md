# prompt-to-mcp eval report

- Model: `qwen2.5:7b`
- Server dir: `generated/github`
- Trials per (scenario × server): distilled 3, naive 1

## Context cost

Tool-definition context cost: naive ~414,263 tokens (1206 tools) vs distilled ~1,758 tokens (9 tools) — distilled is 236x smaller.

## Per-scenario results (mean over trials)

| Scenario | Server | Outcome | Success | Tool calls | Tokens (in/out) | Wall (s) |
|---|---|---|---|---|---|---|
| repo-overview | naive | provider_error | 0/1 | 0.0 | 0 / 0 | 0.0 |
| repo-overview | distilled | completed | 3/3 | 1.7 | 3,582 / 87 | 4.6 |
| repo-metadata | naive | provider_error | 0/1 | 0.0 | 0 / 0 | 0.0 |
| repo-metadata | distilled | completed | 3/3 | 1.3 | 4,062 / 115 | 5.0 |
| search-repo | naive | provider_error | 0/1 | 0.0 | 0 / 0 | 0.0 |
| search-repo | distilled | completed | 1/3 | 5.0 | 9,569 / 260 | 9.2 |
| list-branches | naive | provider_error | 0/1 | 0.0 | 0 / 0 | 0.0 |
| list-branches | distilled | completed | 3/3 | 1.0 | 3,448 / 64 | 3.7 |
| repo-language | naive | provider_error | 0/1 | 0.0 | 0 / 0 | 0.0 |
| repo-language | distilled | completed | 3/3 | 1.0 | 3,401 / 45 | 3.0 |

## Aggregate

| Server | Trials | Completed | Success rate | Mean tokens / completed task | Total tokens |
|---|---|---|---|---|---|
| naive | 5 | 0 | 0% | 0 | 0 |
| distilled | 15 | 15 | 87% | 4,927 | 73,899 |

### Non-completed outcomes

- `naive` / `repo-overview` (trial 0): **provider_error** — tool definitions (~414,263 tok) exceed model context (32,768 tok); provider would silently truncate — not run
- `naive` / `repo-metadata` (trial 0): **provider_error** — tool definitions (~414,263 tok) exceed model context (32,768 tok); provider would silently truncate — not run
- `naive` / `search-repo` (trial 0): **provider_error** — tool definitions (~414,263 tok) exceed model context (32,768 tok); provider would silently truncate — not run
- `naive` / `list-branches` (trial 0): **provider_error** — tool definitions (~414,263 tok) exceed model context (32,768 tok); provider would silently truncate — not run
- `naive` / `repo-language` (trial 0): **provider_error** — tool definitions (~414,263 tok) exceed model context (32,768 tok); provider would silently truncate — not run
