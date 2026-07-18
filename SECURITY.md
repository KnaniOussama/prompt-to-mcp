# Security

## Reporting a vulnerability

Email kodiake33@gmail.com with a description and reproduction steps. You can expect an
acknowledgement within a week. Please do not disclose vulnerabilities in public issues
before they are fixed.

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x | yes |

## What to know before running it

- prompt-to-mcp never stores credentials. API keys are read from the environment or a
  local `.env` file, which is gitignored and must stay that way.
- Generated servers read their API token from an environment variable at runtime. The
  token is never written to generated code or to disk.
- `plan` sends a digest of your OpenAPI spec to whatever LLM provider you configure.
  Do not point it at a spec you are not allowed to share with that provider. Local
  models via Ollama keep everything on your machine.
- `eval` makes live HTTP calls to the target API with your credentials. Use read-only
  scenarios and sandbox accounts, and check a run's transcripts before sharing them.
- A ToolPlan is reviewable on purpose. Read it before `build`, and treat the generated
  server like any generated code: review it before running it with real credentials.
