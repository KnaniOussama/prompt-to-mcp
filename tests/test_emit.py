"""Part C/F: deterministic codegen + generated-server behaviour."""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from pathlib import Path

import httpx
import pytest

from mcp_distill.emit import EmitError, emit_server
from mcp_distill.ingest import load_spec
from mcp_distill.toolplan import Tool, ToolPlan, infer_auth

FIXTURE = "tests/fixtures/petstore.yaml"

# A handcrafted v2 mini-plan exercising all three dispatch modes.
GH_SEARCH = Tool(
    name="search_github",
    intent="Search GitHub",
    description="Search repos or code.",
    endpoints=[
        {"method": "GET", "path": "/pets"},
        {"method": "GET", "path": "/store/inventory"},
    ],
    dispatch={
        "mode": "select",
        "selector": "kind",
        "routes": {
            "pets": {"method": "GET", "path": "/pets"},
            "inventory": {"method": "GET", "path": "/store/inventory"},
        },
    },
    params={
        "kind": {"type": "string", "required": True},
        "tag": {"type": "string", "required": False},
    },
    response_filter={"fields": ["id", "name"]},
    errors={403: "rate limited"},
)


def _mini_plan(spec):
    return ToolPlan(
        api="petstore",
        source={"title": "Petstore", "version": "1.0.0"},
        auth=infer_auth(spec, "petstore"),
        tools=[
            Tool(
                name="list_pets",
                intent="List pets",
                description="List pets.",
                endpoints=[{"method": "GET", "path": "/pets"}],
                params={
                    "tag": {"type": "string", "required": False},
                    "limit": {"type": "integer", "required": False, "default": 20},
                },
                response_filter={"fields": ["id", "name", "tag"]},
                errors={400: "bad request"},
            ),
            Tool(
                name="create_pet",
                intent="Create pet",
                description="Creates a pet.",
                endpoints=[{"method": "POST", "path": "/pets"}],
                params={
                    "name": {"type": "string", "required": True},
                    "tag": {"type": "string", "required": False},
                },
                read_only=False,
            ),
            Tool(
                name="get_pet_profile",
                intent="Pet + orders",
                description="Pet and its orders.",
                endpoints=[
                    {"method": "GET", "path": "/pets/{petId}"},
                    {"method": "GET", "path": "/pets/{petId}/orders"},
                ],
                dispatch={"mode": "aggregate"},
                params={"pet_id": {"type": "string", "required": True, "maps_to": "petId"}},
                response_filter={"fields": ["id", "name", "quantity"]},
            ),
            GH_SEARCH,
        ],
    )


def _import_server(out_dir: Path):
    """Import the generated server package in isolation; return the module."""
    abs_dir = str(out_dir.resolve())
    for m in ("server", "api_client", "filters"):
        sys.modules.pop(m, None)
    sys.path.insert(0, abs_dir)
    importlib.invalidate_caches()
    return importlib.import_module("server")


def _cleanup_server(out_dir: Path):
    abs_dir = str(out_dir.resolve())
    for m in ("server", "api_client", "filters"):
        sys.modules.pop(m, None)
    if abs_dir in sys.path:
        sys.path.remove(abs_dir)


# --- generation & smoke -----------------------------------------------------


def test_generates_expected_files(tmp_path):
    spec = load_spec(FIXTURE)
    result = emit_server(_mini_plan(spec), spec, tmp_path)
    names = {p.name for p in result.files}
    assert names == {"server.py", "api_client.py", "filters.py", "README.md"}
    assert result.base_url == "https://petstore.example.com/v1"


def test_generated_server_imports_and_registers_tools(tmp_path):
    spec = load_spec(FIXTURE)
    plan = _mini_plan(spec)
    emit_server(plan, spec, tmp_path)
    try:
        server = _import_server(tmp_path)
        tools = asyncio.run(server.mcp.list_tools())
        assert sorted(t.name for t in tools) == sorted(t.name for t in plan.tools)
    finally:
        _cleanup_server(tmp_path)


def test_param_routing_path_query_body(tmp_path):
    spec = load_spec(FIXTURE)
    emit_server(_mini_plan(spec), spec, tmp_path)
    meta = json.loads(
        (tmp_path / "server.py").read_text(encoding="utf-8").split('r"""', 1)[1].split('"""', 1)[0]
    )
    # list_pets GET /pets: tag/limit are query params.
    assert meta["list_pets"]["endpoint"]["query_params"] == ["tag", "limit"]
    # create_pet POST /pets: name/tag are body props.
    assert set(meta["create_pet"]["endpoint"]["body_params"]) == {"name", "tag"}
    # get_pet_profile aggregate: petId is a path param on both routes.
    agg = dict((k, v) for k, v in meta["get_pet_profile"]["aggregate"])
    assert agg["pets"]["path_params"] == ["petId"]
    assert agg["orders"]["path_params"] == ["petId"]


def test_maps_to_rename_in_metadata(tmp_path):
    spec = load_spec(FIXTURE)
    emit_server(_mini_plan(spec), spec, tmp_path)
    src = (tmp_path / "server.py").read_text(encoding="utf-8")
    # signature uses the python name, metadata maps it to the wire name.
    assert "def get_pet_profile(pet_id: str) -> str:" in src
    assert '"pet_id": "petId"' in src


def test_determinism_byte_identical(tmp_path):
    spec = load_spec(FIXTURE)
    plan = _mini_plan(spec)
    a = tmp_path / "a"
    b = tmp_path / "b"
    emit_server(plan, spec, a)
    emit_server(plan, spec, b)
    for name in ("server.py", "api_client.py", "filters.py", "README.md"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_no_base_url_errors(tmp_path):
    spec = {"paths": {}, "info": {"title": "x"}}
    plan = ToolPlan(
        api="x",
        tools=[Tool(name="t", intent="i", description="d",
                    endpoints=[{"method": "GET", "path": "/a"}])],
    )
    with pytest.raises(EmitError, match="No base URL"):
        emit_server(plan, spec, tmp_path)


def test_base_url_override(tmp_path):
    spec = load_spec(FIXTURE)
    result = emit_server(_mini_plan(spec), spec, tmp_path, base_url="https://override.test")
    assert result.base_url == "https://override.test"
    assert 'BASE_URL = ' in (tmp_path / "api_client.py").read_text(encoding="utf-8")
    assert "https://override.test" in (tmp_path / "api_client.py").read_text(encoding="utf-8")


def test_unknown_param_warning(tmp_path):
    spec = load_spec(FIXTURE)
    plan = ToolPlan(
        api="petstore",
        source={"title": "Petstore", "version": "1.0.0"},
        auth=infer_auth(spec, "petstore"),
        tools=[
            Tool(
                name="list_pets",
                intent="x",
                description="x",
                endpoints=[{"method": "GET", "path": "/pets"}],
                params={"bogus": {"type": "string", "required": False}},
            )
        ],
    )
    result = emit_server(plan, spec, tmp_path)
    assert any("bogus" in w for w in result.warnings)


# --- runtime behaviour (mocked httpx) ---------------------------------------


def _mock_server(tmp_path, handler):
    spec = load_spec(FIXTURE)
    emit_server(_mini_plan(spec), spec, tmp_path)
    server = _import_server(tmp_path)
    transport = httpx.MockTransport(handler)
    server.api_client._client = httpx.Client(transport=transport, base_url=server.api_client.BASE_URL)
    return server


def test_single_dispatch_filters_response(tmp_path, monkeypatch):
    monkeypatch.setenv("PETSTORE_API_KEY", "tok")

    def handler(request):
        assert request.url.path.endswith("/pets")
        return httpx.Response(200, json=[{"id": "1", "name": "Rex", "tag": "dog", "junk": 99}])

    try:
        server = _mock_server(tmp_path, handler)
        out = json.loads(server.list_pets())
        assert out == [{"id": "1", "name": "Rex", "tag": "dog"}]  # junk filtered out
    finally:
        _cleanup_server(tmp_path)


def test_select_dispatch_routes_on_selector(tmp_path, monkeypatch):
    monkeypatch.setenv("PETSTORE_API_KEY", "tok")
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        return httpx.Response(200, json={"id": "9", "name": "z"})

    try:
        server = _mock_server(tmp_path, handler)
        server.search_github(kind="inventory")
        assert seen["path"].endswith("/store/inventory")
        server.search_github(kind="pets")
        assert seen["path"].endswith("/pets")
    finally:
        _cleanup_server(tmp_path)


def test_select_unknown_selector_no_request(tmp_path, monkeypatch):
    monkeypatch.setenv("PETSTORE_API_KEY", "tok")
    called = {"n": 0}

    def handler(request):
        called["n"] += 1
        return httpx.Response(200, json={})

    try:
        server = _mock_server(tmp_path, handler)
        out = server.search_github(kind="nonsense")
        assert "unknown kind" in out.lower()
        assert "pets" in out and "inventory" in out  # valid values listed
        assert called["n"] == 0  # no request made
    finally:
        _cleanup_server(tmp_path)


def test_aggregate_merges_named_by_last_segment(tmp_path, monkeypatch):
    monkeypatch.setenv("PETSTORE_API_KEY", "tok")

    def handler(request):
        if request.url.path.endswith("/orders"):
            return httpx.Response(200, json=[{"id": "o1", "quantity": 3, "junk": 1}])
        return httpx.Response(200, json={"id": "p1", "name": "Rex", "junk": 2})

    try:
        server = _mock_server(tmp_path, handler)
        out = json.loads(server.get_pet_profile(pet_id="p1"))
        assert out["pets"] == {"id": "p1", "name": "Rex"}
        assert out["orders"] == [{"id": "o1", "quantity": 3}]
        assert "_errors" not in out
    finally:
        _cleanup_server(tmp_path)


def test_aggregate_partial_failure_keeps_others(tmp_path, monkeypatch):
    monkeypatch.setenv("PETSTORE_API_KEY", "tok")

    def handler(request):
        if request.url.path.endswith("/orders"):
            return httpx.Response(500, json={"message": "boom"})
        return httpx.Response(200, json={"id": "p1", "name": "Rex"})

    try:
        server = _mock_server(tmp_path, handler)
        out = json.loads(server.get_pet_profile(pet_id="p1"))
        assert out["pets"] == {"id": "p1", "name": "Rex"}
        assert "_errors" in out
        assert "orders" in out["_errors"]
        assert "500" in out["_errors"]["orders"]
    finally:
        _cleanup_server(tmp_path)


def test_error_uses_plan_guidance(tmp_path, monkeypatch):
    monkeypatch.setenv("PETSTORE_API_KEY", "tok")

    def handler(request):
        return httpx.Response(400, json={"message": "nope"})

    try:
        server = _mock_server(tmp_path, handler)
        out = server.list_pets()
        assert "400" in out
        assert "bad request" in out  # plan's errors[400] guidance
    finally:
        _cleanup_server(tmp_path)


def test_missing_auth_env_raises_named(tmp_path, monkeypatch):
    monkeypatch.delenv("PETSTORE_API_KEY", raising=False)

    def handler(request):
        return httpx.Response(200, json=[])

    try:
        server = _mock_server(tmp_path, handler)
        with pytest.raises(server.api_client.MissingAuthError, match="PETSTORE_API_KEY"):
            server.list_pets()
        # require_auth_env() is the startup fail-fast path.
        with pytest.raises(server.api_client.MissingAuthError, match="PETSTORE_API_KEY"):
            server.api_client.require_auth_env()
    finally:
        _cleanup_server(tmp_path)
