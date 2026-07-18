import json

from typer.testing import CliRunner

import prompt_to_mcp.cli as cli_mod
from prompt_to_mcp.cli import app
from prompt_to_mcp.toolplan import load_toolplan
from tests.test_curate import VALID_TOOLS

runner = CliRunner()

FIXTURE = "tests/fixtures/petstore.yaml"


def test_plan_end_to_end(tmp_path, monkeypatch, make_fake_client):
    out = tmp_path / "toolplan.yaml"
    fake = make_fake_client([json.dumps(VALID_TOOLS)])

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(cli_mod, "build_client", lambda config: fake)

    result = runner.invoke(
        app, ["plan", FIXTURE, "-o", str(out), "--provider", "anthropic"]
    )
    assert result.exit_code == 0, result.output
    assert out.exists()

    plan = load_toolplan(out)
    assert plan.api == "petstore"
    assert [t.name for t in plan.tools] == ["find_pets", "create_pet", "store_status"]

    # Summary table + hint printed.
    assert "find_pets" in result.output
    assert "build" in result.output


def test_plan_max_output_tokens_flag_reaches_call(tmp_path, monkeypatch, make_fake_client):
    out = tmp_path / "toolplan.yaml"
    fake = make_fake_client([json.dumps(VALID_TOOLS)])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(cli_mod, "build_client", lambda config: fake)

    result = runner.invoke(
        app,
        ["plan", FIXTURE, "-o", str(out), "--provider", "anthropic",
         "--max-output-tokens", "4096"],
    )
    assert result.exit_code == 0, result.output
    assert fake.calls[0]["max_tokens"] == 4096


def test_plan_max_output_tokens_from_env(tmp_path, monkeypatch, make_fake_client):
    out = tmp_path / "toolplan.yaml"
    fake = make_fake_client([json.dumps(VALID_TOOLS)])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("P2M_MAX_OUTPUT_TOKENS", "5000")
    monkeypatch.setattr(cli_mod, "build_client", lambda config: fake)

    result = runner.invoke(
        app, ["plan", FIXTURE, "-o", str(out), "--provider", "anthropic"]
    )
    assert result.exit_code == 0, result.output
    assert fake.calls[0]["max_tokens"] == 5000


def test_plan_max_output_tokens_from_legacy_env(tmp_path, monkeypatch, make_fake_client):
    """The old MCP_DISTILL_* name is still honored as a silent fallback."""
    out = tmp_path / "toolplan.yaml"
    fake = make_fake_client([json.dumps(VALID_TOOLS)])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("P2M_MAX_OUTPUT_TOKENS", raising=False)
    monkeypatch.setenv("MCP_DISTILL_MAX_OUTPUT_TOKENS", "5000")
    monkeypatch.setattr(cli_mod, "build_client", lambda config: fake)

    result = runner.invoke(
        app, ["plan", FIXTURE, "-o", str(out), "--provider", "anthropic"]
    )
    assert result.exit_code == 0, result.output
    assert fake.calls[0]["max_tokens"] == 5000


def test_plan_missing_key_errors(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("P2M_API_KEY", raising=False)
    monkeypatch.delenv("MCP_DISTILL_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    # Ensure any repo-root .env is not picked up by running from tmp_path.
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["plan", FIXTURE, "--provider", "anthropic"])
    assert result.exit_code == 1
    assert "Config error" in result.output


def test_providers_listing():
    result = runner.invoke(app, ["providers"])
    assert result.exit_code == 0
    for preset in ("anthropic", "glm", "kimi", "openrouter", "ollama"):
        assert preset in result.output
    assert "P2M_API_KEY" in result.output
    assert "P2M_MODEL" in result.output
