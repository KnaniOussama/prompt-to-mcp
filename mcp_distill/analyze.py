"""Deterministic, no-LLM analysis of a dereferenced OpenAPI spec.

Pure functions operating on plain dicts, returning a Pydantic `SpecReport`.
Kept CLI-independent so `plan` and `eval` (later milestones) can reuse it.
"""

from __future__ import annotations

import json
import math
from typing import Any, NamedTuple

from pydantic import BaseModel, Field

HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

PAGINATION_PARAM_NAMES = {"page", "per_page", "cursor", "offset", "limit"}

NAIVE_TOOL_COUNT_WARNING_THRESHOLD = 40


class Operation(NamedTuple):
    """A single (path, method) operation with its metadata already merged."""

    path: str
    method: str
    operation_id: str | None
    summary: str | None
    description: str | None
    tags: list[str]
    deprecated: bool
    parameters: list[dict[str, Any]]
    request_body: dict[str, Any] | None

    @property
    def display_name(self) -> str:
        return self.operation_id or f"{self.method.upper()} {self.path}"


class OperationTokenCost(BaseModel):
    """Estimated naive-conversion context cost for a single operation."""

    name: str
    method: str
    path: str
    chars: int
    tokens: int


class SecurityScheme(BaseModel):
    name: str
    type: str | None = None


class SpecReport(BaseModel):
    """Deterministic analysis of an OpenAPI spec: the naive-conversion damage report."""

    title: str = "(untitled)"
    version: str = "(unknown)"
    servers: list[str] = Field(default_factory=list)

    operation_count: int = 0
    operations_by_method: dict[str, int] = Field(default_factory=dict)
    deprecated_count: int = 0

    naive_tool_count: int = 0

    tag_clusters: dict[str, int] = Field(default_factory=dict)
    used_path_fallback_clustering: bool = False

    security_schemes: list[SecurityScheme] = Field(default_factory=list)

    pagination_operation_count: int = 0

    total_estimated_tokens: int = 0
    top_token_operations: list[OperationTokenCost] = Field(default_factory=list)

    ref_resolution_failed: bool = False
    ref_resolution_error: str | None = None

    @property
    def naive_tool_count_warning(self) -> bool:
        return self.naive_tool_count > NAIVE_TOOL_COUNT_WARNING_THRESHOLD


def iter_operations(spec: dict[str, Any]) -> list[Operation]:
    """Flatten a spec's `paths` into a list of Operation records.

    Path-item-level `parameters` are merged with operation-level ones (with
    the operation-level entry winning on (name, in) collisions), matching
    OpenAPI's own inheritance semantics.
    """
    operations: list[Operation] = []
    paths = spec.get("paths") or {}
    for path, path_item in paths.items():
        if not isinstance(path_item, dict):
            continue
        shared_params: list[dict[str, Any]] = [
            p for p in path_item.get("parameters", []) if isinstance(p, dict)
        ]
        for method in HTTP_METHODS:
            op = path_item.get(method)
            if not isinstance(op, dict):
                continue

            op_params = [p for p in op.get("parameters", []) if isinstance(p, dict)]
            merged: dict[tuple[str, str], dict[str, Any]] = {}
            for p in shared_params + op_params:
                key = (p.get("name", ""), p.get("in", ""))
                merged[key] = p

            operations.append(
                Operation(
                    path=path,
                    method=method,
                    operation_id=op.get("operationId"),
                    summary=op.get("summary"),
                    description=op.get("description"),
                    tags=list(op.get("tags") or []),
                    deprecated=bool(op.get("deprecated", False)),
                    parameters=list(merged.values()),
                    request_body=op.get("requestBody"),
                )
            )
    return operations


def count_operations(operations: list[Operation]) -> tuple[int, dict[str, int], int]:
    """Return (total, by_method, deprecated_count)."""
    by_method: dict[str, int] = {}
    deprecated = 0
    for op in operations:
        by_method[op.method] = by_method.get(op.method, 0) + 1
        if op.deprecated:
            deprecated += 1
    return len(operations), by_method, deprecated


def cluster_by_tag(operations: list[Operation]) -> dict[str, int]:
    """Cluster operations by their first tag; untagged ops go in '(untagged)'."""
    clusters: dict[str, int] = {}
    for op in operations:
        if op.tags:
            key = op.tags[0]
        else:
            key = "(untagged)"
        clusters[key] = clusters.get(key, 0) + 1
    return clusters


def cluster_by_path_segment(operations: list[Operation]) -> dict[str, int]:
    """Fallback clustering by the first non-empty path segment, e.g. /pets/{id} -> 'pets'."""
    clusters: dict[str, int] = {}
    for op in operations:
        segments = [s for s in op.path.split("/") if s]
        key = segments[0] if segments else "/"
        clusters[key] = clusters.get(key, 0) + 1
    return clusters


def has_any_tags(operations: list[Operation]) -> bool:
    return any(op.tags for op in operations)


def cluster_operations(operations: list[Operation]) -> tuple[dict[str, int], bool]:
    """Tag clustering, falling back to path-segment clustering if the spec has no tags at all.

    Returns (clusters, used_fallback).
    """
    if has_any_tags(operations):
        return cluster_by_tag(operations), False
    return cluster_by_path_segment(operations), True


def extract_security_schemes(spec: dict[str, Any]) -> list[SecurityScheme]:
    schemes = (spec.get("components") or {}).get("securitySchemes") or {}
    result = []
    for name, definition in schemes.items():
        scheme_type = definition.get("type") if isinstance(definition, dict) else None
        result.append(SecurityScheme(name=name, type=scheme_type))
    return result


def _param_names(op: Operation) -> set[str]:
    return {p.get("name") for p in op.parameters if p.get("name")}


def count_pagination_operations(operations: list[Operation]) -> int:
    """Count operations that have at least one param named page/per_page/cursor/offset/limit."""
    count = 0
    for op in operations:
        if _param_names(op) & PAGINATION_PARAM_NAMES:
            count += 1
    return count


def _operation_token_payload(op: Operation) -> dict[str, Any]:
    """The payload whose serialized size approximates the naive tool's context cost."""
    params_schema = [
        {
            "name": p.get("name"),
            "in": p.get("in"),
            "required": p.get("required", False),
            "schema": p.get("schema"),
        }
        for p in op.parameters
    ]
    return {
        "name": op.display_name,
        "description": op.description or op.summary or "",
        "parameters": params_schema,
        "requestBody": op.request_body,
    }


def estimate_operation_tokens(op: Operation) -> OperationTokenCost:
    """Estimate the naive-conversion context cost of a single operation.

    Serializes name + description + input parameters/requestBody schema to
    JSON and estimates tokens as ceil(chars / 4).
    """
    payload = _operation_token_payload(op)
    serialized = json.dumps(payload, default=str, sort_keys=True)
    chars = len(serialized)
    tokens = math.ceil(chars / 4)
    return OperationTokenCost(
        name=op.display_name,
        method=op.method,
        path=op.path,
        chars=chars,
        tokens=tokens,
    )


def estimate_total_tokens(
    operations: list[Operation], top_n: int = 10
) -> tuple[int, list[OperationTokenCost]]:
    """Return (total_tokens, top_n heaviest operations by token estimate)."""
    costs = [estimate_operation_tokens(op) for op in operations]
    total = sum(c.tokens for c in costs)
    top = sorted(costs, key=lambda c: c.tokens, reverse=True)[:top_n]
    return total, top


def analyze_spec(
    spec: dict[str, Any],
    *,
    ref_resolution_failed: bool = False,
    ref_resolution_error: str | None = None,
) -> SpecReport:
    """Run the full deterministic analysis pipeline over a (dereferenced) spec."""
    info = spec.get("info") or {}
    servers = [s.get("url", "") for s in (spec.get("servers") or []) if isinstance(s, dict)]

    operations = iter_operations(spec)
    total, by_method, deprecated = count_operations(operations)
    clusters, used_fallback = cluster_operations(operations)
    security_schemes = extract_security_schemes(spec)
    pagination_count = count_pagination_operations(operations)
    total_tokens, top_ops = estimate_total_tokens(operations)

    return SpecReport(
        title=info.get("title", "(untitled)"),
        version=info.get("version", "(unknown)"),
        servers=servers,
        operation_count=total,
        operations_by_method=by_method,
        deprecated_count=deprecated,
        naive_tool_count=total,
        tag_clusters=clusters,
        used_path_fallback_clustering=used_fallback,
        security_schemes=security_schemes,
        pagination_operation_count=pagination_count,
        total_estimated_tokens=total_tokens,
        top_token_operations=top_ops,
        ref_resolution_failed=ref_resolution_failed,
        ref_resolution_error=ref_resolution_error,
    )
