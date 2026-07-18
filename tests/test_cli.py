from typer.testing import CliRunner

from prompt_to_mcp.cli import app

runner = CliRunner()

FIXTURE = "tests/fixtures/petstore.yaml"


def test_inspect_command_renders_report():
    result = runner.invoke(app, ["inspect", FIXTURE])
    assert result.exit_code == 0
    output = result.stdout

    assert "Petstore" in output
    assert "1.0.0" in output
    assert "Naive tool count: 6" in output
    assert "pets" in output
    assert "store" in output
    assert "apiKeyAuth" in output
    assert "petstoreAuth" in output
    assert "Pagination heuristics: 2" in output


def test_inspect_missing_file_reports_error():
    result = runner.invoke(app, ["inspect", "tests/fixtures/does-not-exist.yaml"])
    assert result.exit_code == 1
    assert "Error" in result.stdout
