# prompt-to-mcp eval report

- Model: `qwen2.5:7b`
- Server dir: `generated/stripe`
- Trials per (scenario × server): 3

## Context cost

Tool-definition context cost: distilled ~1,793 tokens (11 tools)

## Per-scenario results (mean over trials)

| Scenario | Server | Outcome | Success | Tool calls | Tokens (in/out) | Wall (s) |
|---|---|---|---|---|---|---|
| account-balance | distilled | completed | 3/3 | 1.0 | 3,490 / 31 | 7.0 |
| list-products | distilled | completed | 3/3 | 1.0 | 3,395 / 31 | 2.5 |
| list-customers | distilled | completed | 3/3 | 3.3 | 7,974 / 92 | 5.4 |
| list-invoices | distilled | completed | 3/3 | 1.0 | 3,397 / 37 | 2.6 |
| create-customer | distilled | completed | 0/3 | 5.7 | 11,384 / 499 | 21.3 |

## Aggregate

| Server | Trials | Completed | Success rate | Mean tokens / completed task | Total tokens |
|---|---|---|---|---|---|
| distilled | 15 | 15 | 80% | 6,066 | 90,991 |
