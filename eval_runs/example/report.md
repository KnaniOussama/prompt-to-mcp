# mcp-distill eval report

- Model: `gemini-3.5-flash`
- Server dir: `generated/github (no-auth build; unauthenticated read-only live proof)`
- Trials per (scenario × server): 1

## Context cost

Tool-definition context cost: distilled ~1,758 tokens (9 tools)

## Per-scenario results (mean over trials)

| Scenario | Server | Outcome | Success | Tool calls | Tokens (in/out) | Wall (s) |
|---|---|---|---|---|---|---|
| repo-metadata | distilled | completed | 1/1 | 1.0 | 4,034 / 104 | 6.1 |
| repo-language | distilled | provider_error | 0/1 | 0.0 | 0 / 0 | 1.8 |

## Aggregate

| Server | Trials | Completed | Success rate | Mean tokens / completed task | Total tokens |
|---|---|---|---|---|---|
| distilled | 2 | 1 | 50% | 4,138 | 4,138 |

### Non-completed outcomes

- `distilled` / `repo-language` (trial 0): **provider_error** — RateLimitError: Error code: 429 - [{'error': {'code': 429, 'message': 'You exceeded your current quota, please check your plan and billing details. For more information on this error, head to: https://ai.google.dev/gemini-api/docs/rate-limits. To monitor your current usage, head to: https://ai.dev/r...
