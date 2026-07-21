# Contributing 

Thanks for your interest in prompt-to-mcp. Small, focused pull requests are the easiest
to review and merge.

## Setup

```bash
git clone <repo-url> && cd prompt-to-mcp
uv sync
uv run pytest
```

The test suite runs offline. No API keys or network access are needed for development.

## Ground rules

- `build` is deterministic: the same ToolPlan and spec must produce byte-identical
  output. A test enforces this. If your change breaks it, that is a bug in the change.
- Changes to the ToolPlan schema need three things together: the Pydantic model, the
  prompt that tells the model what to emit (the JSON Schema in the prompt is generated
  from the model, so this is mostly automatic), and tests for the new validation.
- New provider presets go in the `PRESETS` table in `prompt_to_mcp/llm.py`, with a
  config-resolution test. Anything speaking the Anthropic or OpenAI protocol should
  work without code changes; a preset is just a convenience.
- New eval scenarios go in `scenarios/`. Prefer success checks on facts that do not
  drift (names, languages) over volatile numbers, and keep scenarios read-only unless
  they target a sandbox.
- Run the full suite before opening a PR. All tests green, no exceptions.

## Reporting bugs

Open an issue with the command you ran, the spec you ran it against (or a minimal
slice that reproduces the problem), and the full output. For eval bugs, attach the
run's `results.json`.

## Security issues

See [SECURITY.md](SECURITY.md). Please do not report vulnerabilities in public issues.
