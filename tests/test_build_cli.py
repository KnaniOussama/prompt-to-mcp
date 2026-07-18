"""Part D/F: `prompt-to-mcp build` end-to-end via CliRunner."""

from __future__ import annotations

from typer.testing import CliRunner

from prompt_to_mcp.cli import app
from prompt_to_mcp.ingest import load_spec
from prompt_to_mcp.toolplan import Tool, ToolPlan, infer_auth, save_toolplan

runner = CliRunner()

FIXTURE = "tests/fixtures/petstore.yaml"


def _write_plan(path):
    spec = load_spec(FIXTURE)
    plan = ToolPlan(
        api="petstore",
        source={"title": "Petstore", "version": "1.0.0"},
        auth=infer_auth(spec, "petstore"),
        tools=[
            Tool(
                name="list_pets",
                intent="List pets",
                description="List pets.",
                endpoints=[{"method": "GET", "path": "/pets"}],
                params={"tag": {"type": "string", "required": False}},
                response_filter={"fields": ["id", "name"]},
            ),
            Tool(
                name="get_pet_profile",
                intent="Pet + orders",
                description="Pet and orders.",
                endpoints=[
                    {"method": "GET", "path": "/pets/{petId}"},
                    {"method": "GET", "path": "/pets/{petId}/orders"},
                ],
                dispatch={"mode": "aggregate"},
                params={"pet_id": {"type": "string", "required": True, "maps_to": "petId"}},
            ),
        ],
    )
    save_toolplan(plan, path)


def test_build_end_to_end(tmp_path):
    plan_path = tmp_path / "toolplan.yaml"
    out_dir = tmp_path / "server"
    _write_plan(plan_path)

    result = runner.invoke(
        app, ["build", str(plan_path), "--spec", FIXTURE, "-o", str(out_dir)]
    )
    assert result.exit_code == 0, result.output
    for name in ("server.py", "api_client.py", "filters.py", "README.md"):
        assert (out_dir / name).exists()
    # Smoke check output lists the registered tools.
    assert "Smoke check passed" in result.output
    assert "list_pets" in result.output
    assert "get_pet_profile" in result.output


def test_build_base_url_override(tmp_path):
    plan_path = tmp_path / "toolplan.yaml"
    out_dir = tmp_path / "server"
    _write_plan(plan_path)

    result = runner.invoke(
        app,
        ["build", str(plan_path), "--spec", FIXTURE, "-o", str(out_dir),
         "--base-url", "https://custom.example"],
    )
    assert result.exit_code == 0, result.output
    assert "https://custom.example" in (out_dir / "api_client.py").read_text(encoding="utf-8")


def test_build_rejects_v1_multi_endpoint_plan(tmp_path):
    plan_path = tmp_path / "v1.yaml"
    plan_path.write_text(
        "api: petstore\nversion: 1\ntools:\n"
        "- name: find_pets\n  intent: x\n  description: x\n"
        "  endpoints:\n"
        "  - {method: GET, path: /pets}\n"
        '  - {method: GET, path: "/pets/{petId}"}\n',
        encoding="utf-8",
    )
    result = runner.invoke(
        app, ["build", str(plan_path), "--spec", FIXTURE, "-o", str(tmp_path / "s")]
    )
    assert result.exit_code == 1
    assert "dispatch" in result.output.lower()
