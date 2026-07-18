# Example eval run (live)

A real `mcp-distill eval` run, produced live against the **public GitHub API**
(unauthenticated, read-only) with **gemini-3.5-flash** as the agent model.

- `report.md` — the human-readable before/after report.
- `results.json` — all raw per-trial metrics.
- `transcripts/` — ordered tool-call transcripts (JSONL) per trial.

## What it shows

- **`repo-metadata` → completed + success.** The agent made one `get_repository_overview`
  tool call against the distilled server, received the real (field-filtered) GitHub
  response, and answered correctly. See the transcript for the live API data.
- **`repo-language` → provider_error (HTTP 429).** The Gemini free-tier quota was
  exhausted mid-run. This is recorded honestly as a `provider_error` (a *result*,
  distinct from a task failure) rather than crashing the eval.

## Notes

- Only the **distilled** server was run live here. The naive baseline carries
  ~414k tokens of tool definitions (1,206 tools) and is rejected by the model for
  context overflow — it is evaluated separately; running it live is pointless spend.
- The server was built from the standard GitHub ToolPlan with `auth: none` so the
  proof could run without a GitHub token (public read endpoints work unauthenticated).
  No secrets are present in these files.
