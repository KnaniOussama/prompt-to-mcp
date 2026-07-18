"""Deterministic codegen: a validated ToolPlan -> a runnable FastMCP server.

`emit_server(plan, spec, out_dir)` writes a self-contained package (server.py,
api_client.py, filters.py, README.md). Same inputs -> byte-identical output; no
LLM calls. Param routing (path/query/body) is resolved HERE, at generation
time, from the spec operations, which is why `build` needs the spec.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import jinja2

from prompt_to_mcp.analyze import Operation, iter_operations
from prompt_to_mcp.toolplan import Auth, Endpoint, Tool, ToolPlan

TYPE_MAP = {
    "string": "str",
    "integer": "int",
    "number": "float",
    "boolean": "bool",
    "array": "list",
    "object": "dict",
}

_PATH_VAR_RE = re.compile(r"{([^}]+)}")


class EmitError(RuntimeError):
    """Raised when a plan cannot be turned into a server (e.g. no base URL)."""


@dataclass
class EmitResult:
    out_dir: Path
    files: list[Path]
    tool_names: list[str]
    base_url: str
    warnings: list[str] = field(default_factory=list)


# --- helpers ----------------------------------------------------------------


def _pytype(t: str) -> str:
    return TYPE_MAP.get(t, "str")


def _wire(pyname: str, param) -> str:
    return param.maps_to or pyname


def _op_index(spec: dict[str, Any]) -> dict[tuple[str, str], Operation]:
    return {(op.method.upper(), op.path): op for op in iter_operations(spec)}


def _body_prop_names(op: Operation | None) -> set[str]:
    if op is None or not op.request_body:
        return set()
    content = (op.request_body or {}).get("content") or {}
    for media in content.values():
        if not isinstance(media, dict):
            continue
        schema = media.get("schema") or {}
        props = schema.get("properties")
        if isinstance(props, dict):
            return set(props)
    return set()


def _declared_locations(op: Operation | None, path: str) -> dict[str, str]:
    """wire-name -> 'path'|'query'|'header' for the op's declared parameters."""
    loc: dict[str, str] = {}
    if op is not None:
        for p in op.parameters:
            name = p.get("name")
            where = p.get("in")
            if not name:
                continue
            if where == "path":
                loc[name] = "path"
            elif where == "query":
                loc[name] = "query"
            elif where == "header":
                loc[name] = "header"
    for var in _PATH_VAR_RE.findall(path):
        loc.setdefault(var, "path")
    return loc


def _agg_key(path: str, op: Operation | None) -> str:
    segments = [
        s for s in path.split("/") if s and not (s.startswith("{") and s.endswith("}"))
    ]
    if segments:
        raw = segments[-1]
    elif op is not None and op.operation_id:
        raw = op.operation_id
    else:
        raw = "result"
    key = re.sub(r"[^a-zA-Z0-9_]", "_", raw).strip("_")
    return key or "result"


# --- per-tool compilation ---------------------------------------------------


def _endpoint_meta(
    endpoint: Endpoint,
    op_index: dict[tuple[str, str], Operation],
    wire_names: list[str],
    tool_known: set[str],
    truly_unknown: set[str],
) -> dict[str, Any]:
    method = endpoint.method.upper()
    path = endpoint.path
    op = op_index.get((method, path))
    loc = _declared_locations(op, path)
    body_props = _body_prop_names(op)

    path_params: list[str] = []
    query_params: list[str] = []
    header_params: list[str] = []
    body_params: list[str] = []

    for wire in wire_names:
        if wire in loc:
            where = loc[wire]
            (path_params if where == "path" else query_params if where == "query" else header_params).append(wire)
        elif wire in body_props:
            body_params.append(wire)
        elif wire in tool_known and wire not in truly_unknown:
            # Known to another endpoint of this tool but not this one: don't send.
            continue
        else:
            # Truly unknown to the whole spec surface: fall back by method.
            if method in ("GET", "DELETE"):
                query_params.append(wire)
            else:
                body_params.append(wire)

    return {
        "method": method,
        "path": path,
        "path_params": path_params,
        "query_params": query_params,
        "header_params": header_params,
        "body_params": body_params,
    }


def _compile_tool(
    tool: Tool, op_index: dict[tuple[str, str], Operation]
) -> tuple[dict[str, Any], list[str]]:
    """Return (metadata, warnings) for one tool."""
    warnings: list[str] = []
    dispatch = tool.dispatch
    mode = dispatch.mode if dispatch is not None else "single"
    selector = dispatch.selector if (dispatch and dispatch.mode == "select") else None

    # Params sent to the API (wire-renamed), excluding the synthetic selector.
    sent_params = {py: p for py, p in tool.params.items() if py != selector}
    wire_names = [_wire(py, p) for py, p in sent_params.items()]

    # What the spec declares across ALL of the tool's endpoints.
    tool_known: set[str] = set()
    for ep in tool.endpoints:
        op = op_index.get((ep.method.upper(), ep.path))
        tool_known |= set(_declared_locations(op, ep.path))
        tool_known |= _body_prop_names(op)
    truly_unknown = {w for w in wire_names if w not in tool_known}
    if truly_unknown:
        warnings.append(
            f"tool '{tool.name}': parameter(s) {sorted(truly_unknown)} are not declared "
            "by any endpoint in the spec — routed to query (GET/DELETE) or body (otherwise)."
        )

    meta: dict[str, Any] = {
        "mode": mode,
        "params": {py: _wire(py, p) for py, p in tool.params.items()},
        "fields": list(tool.response_filter.fields) if tool.response_filter else None,
        "errors": {str(code): msg for code, msg in sorted(tool.errors.items())},
    }
    if selector is not None:
        meta["selector"] = selector

    if mode == "single":
        meta["endpoint"] = _endpoint_meta(
            tool.endpoints[0], op_index, wire_names, tool_known, truly_unknown
        )
    elif mode == "select":
        routes: dict[str, Any] = {}
        for value, ep in (dispatch.routes or {}).items():
            routes[value] = _endpoint_meta(
                ep, op_index, wire_names, tool_known, truly_unknown
            )
        meta["routes"] = routes
    else:  # aggregate
        used: set[str] = set()
        agg: list[list[Any]] = []
        for ep in tool.endpoints:
            op = op_index.get((ep.method.upper(), ep.path))
            key = _agg_key(ep.path, op)
            base = key
            i = 2
            while key in used:
                key = f"{base}_{i}"
                i += 1
            used.add(key)
            agg.append(
                [key, _endpoint_meta(ep, op_index, wire_names, tool_known, truly_unknown)]
            )
        meta["aggregate"] = agg

    return meta, warnings


# --- function source rendering ----------------------------------------------


def _sanitize_docstring(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')


def _tool_function_source(tool: Tool) -> str:
    # Signature: required params first (no default), then optional ones.
    required: list[str] = []
    optional: list[str] = []
    for pyname, p in tool.params.items():
        pytype = _pytype(p.type)
        if p.required:
            required.append(f"{pyname}: {pytype}")
        elif p.default is not None:
            optional.append(f"{pyname}: {pytype} = {p.default!r}")
        else:
            optional.append(f"{pyname}: {pytype} | None = None")
    sig = ", ".join(required + optional)

    # Docstring.
    desc_lines = tool.description.splitlines() or [""]
    doc_lines = [_sanitize_docstring(ln) for ln in desc_lines]
    if tool.errors:
        doc_lines.append("")
        doc_lines.append("Errors:")
        for code, msg in sorted(tool.errors.items()):
            doc_lines.append(f"  {code}: {_sanitize_docstring(msg)}")
    doc_body = "\n".join(("    " + ln).rstrip() for ln in doc_lines)

    args_items = ", ".join(f'"{py}": {py}' for py in tool.params)
    call_line = f'    return _run("{tool.name}", {{{args_items}}})'

    return (
        "@mcp.tool\n"
        f"def {tool.name}({sig}) -> str:\n"
        f'    """\n{doc_body}\n    """\n'
        f"{call_line}"
    )


# --- rendering / writing ----------------------------------------------------


def _template(name: str) -> jinja2.Template:
    text = resources.files("prompt_to_mcp").joinpath("templates", name).read_text(
        encoding="utf-8"
    )
    env = jinja2.Environment(
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
        trim_blocks=False,
        lstrip_blocks=False,
    )
    return env.from_string(text)


def _resolve_base_url(spec: dict[str, Any], base_url: str | None) -> str:
    if base_url:
        return base_url
    servers = spec.get("servers") or []
    for s in servers:
        if isinstance(s, dict) and s.get("url"):
            return s["url"]
    raise EmitError(
        "No base URL: the spec declares no servers[].url and --base-url was not given. "
        "Re-run `build` with --base-url https://api.example.com"
    )


def _auth_or_default(plan: ToolPlan) -> Auth:
    if plan.auth is not None:
        return plan.auth
    return Auth(kind="none")


def emit_server(
    plan: ToolPlan,
    spec: dict[str, Any],
    out_dir: str | Path,
    *,
    base_url: str | None = None,
) -> EmitResult:
    """Generate a self-contained FastMCP server package from `plan`."""
    import json as _json

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    resolved_base_url = _resolve_base_url(spec, base_url)
    auth = _auth_or_default(plan)
    op_index = _op_index(spec)

    tools_meta: dict[str, Any] = {}
    warnings: list[str] = []
    tool_functions: list[str] = []
    for tool in plan.tools:
        meta, tool_warnings = _compile_tool(tool, op_index)
        tools_meta[tool.name] = meta
        warnings.extend(tool_warnings)
        tool_functions.append(_tool_function_source(tool))

    tools_meta_json = _json.dumps(tools_meta, indent=2, ensure_ascii=False, sort_keys=False)

    server_src = _template("server.py.j2").render(
        server_name_repr=repr(f"{plan.api}-mcp"),
        tools_meta_json=tools_meta_json,
        tool_functions=tool_functions,
    )
    api_client_src = _template("api_client.py.j2").render(
        base_url_repr=repr(resolved_base_url),
        auth_kind_repr=repr(auth.kind),
        auth_name_repr=repr(auth.name or ""),
        auth_env_repr=repr(auth.env or ""),
    )
    filters_src = resources.files("prompt_to_mcp").joinpath(
        "templates", "filters.py.j2"
    ).read_text(encoding="utf-8")
    readme_src = _template("README.md.j2").render(
        title=plan.source.title,
        tool_count=len(plan.tools),
        base_url_repr=repr(resolved_base_url),
        auth_kind=auth.kind,
        auth_name=auth.name or "",
        auth_env=auth.env or "",
        tools=[
            {
                "name": t.name,
                "intent": t.intent,
                "read_only": t.read_only,
                "mode": (t.dispatch.mode if t.dispatch else "single"),
            }
            for t in plan.tools
        ],
    )

    files: list[Path] = []
    for fname, content in (
        ("server.py", server_src),
        ("api_client.py", api_client_src),
        ("filters.py", filters_src),
        ("README.md", readme_src),
    ):
        p = out / fname
        p.write_text(content, encoding="utf-8", newline="\n")
        files.append(p)

    return EmitResult(
        out_dir=out,
        files=files,
        tool_names=[t.name for t in plan.tools],
        base_url=resolved_base_url,
        warnings=warnings,
    )
