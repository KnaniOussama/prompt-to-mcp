"""Compact, LLM-facing representation of a spec's operations.

Built from analyze.iter_operations() + clustering. Small enough to fit the
curation context; when it isn't, it chunks by whole clusters for a map-reduce
curation pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from prompt_to_mcp.analyze import (
    Operation,
    cluster_by_path_segment,
    has_any_tags,
    iter_operations,
)

# ~60k tokens at the chars/4 estimator.
DIGEST_CHAR_BUDGET = 240_000

SUMMARY_TRUNCATE = 100

PAGINATION_PARAM_NAMES = {"page", "per_page", "cursor", "offset", "limit"}


def _truncate(text: str, limit: int = SUMMARY_TRUNCATE) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _param_names(op: Operation) -> list[str]:
    return [p.get("name") for p in op.parameters if p.get("name")]


def _is_paginated(op: Operation) -> bool:
    return bool({n for n in _param_names(op)} & PAGINATION_PARAM_NAMES)


def render_operation_line(op: Operation) -> str:
    """`METHOD path opId — summary [params: a,b] [paginated] [deprecated]`."""
    parts = [f"{op.method.upper()} {op.path}"]
    if op.operation_id:
        parts.append(op.operation_id)
    summary = op.summary or op.description or ""
    if summary:
        parts.append(f"— {_truncate(summary)}")
    names = _param_names(op)
    if names:
        parts.append(f"[params: {','.join(names)}]")
    if _is_paginated(op):
        parts.append("[paginated]")
    if op.deprecated:
        parts.append("[deprecated]")
    return " ".join(parts)


@dataclass
class ClusterDigest:
    name: str
    operations: list[Operation]

    def render(self) -> str:
        header = f"## {self.name} ({len(self.operations)} operations)"
        lines = [render_operation_line(op) for op in self.operations]
        return "\n".join([header, *lines])

    @property
    def char_size(self) -> int:
        return len(self.render())


@dataclass
class Digest:
    clusters: list[ClusterDigest]
    used_path_fallback: bool

    def render(self) -> str:
        return "\n\n".join(c.render() for c in self.clusters)

    @property
    def cluster_names(self) -> list[str]:
        return [c.name for c in self.clusters]

    @property
    def estimated_chars(self) -> int:
        return len(self.render())

    @property
    def estimated_tokens(self) -> int:
        return math.ceil(self.estimated_chars / 4)

    def select(self, names: list[str]) -> Digest:
        """Scope the digest to a chosen subset of clusters (--include-clusters)."""
        wanted = list(names)
        by_name = {c.name: c for c in self.clusters}
        missing = [n for n in wanted if n not in by_name]
        if missing:
            known = ", ".join(self.cluster_names)
            raise ValueError(
                f"unknown cluster(s): {', '.join(missing)}. Available: {known}"
            )
        return Digest([by_name[n] for n in wanted], self.used_path_fallback)

    def chunks(self, budget: int = DIGEST_CHAR_BUDGET) -> list[Digest]:
        """Greedy packing of WHOLE clusters up to `budget` chars.

        A single oversized cluster becomes its own chunk (clusters are never
        split). Used to drive the map-reduce curation path.
        """
        result: list[Digest] = []
        current: list[ClusterDigest] = []
        current_size = 0
        for c in self.clusters:
            size = c.char_size
            if current and current_size + size > budget:
                result.append(Digest(current, self.used_path_fallback))
                current = []
                current_size = 0
            current.append(c)
            current_size += size
        if current:
            result.append(Digest(current, self.used_path_fallback))
        return result

    def fits(self, budget: int = DIGEST_CHAR_BUDGET) -> bool:
        return self.estimated_chars <= budget


def _group_operations(operations: list[Operation]) -> tuple[list[ClusterDigest], bool]:
    """Group operations into clusters by first tag, or by first path segment.

    Mirrors analyze.cluster_operations' tag-vs-path-fallback decision, but
    keeps the operations themselves (not just counts). Insertion order is
    preserved so the digest is stable.
    """
    if has_any_tags(operations):
        used_fallback = False
        keyer = lambda op: (op.tags[0] if op.tags else "(untagged)")  # noqa: E731
    else:
        used_fallback = True
        keyer = lambda op: (  # noqa: E731
            [s for s in op.path.split("/") if s] or ["/"]
        )[0]

    grouped: dict[str, list[Operation]] = {}
    for op in operations:
        grouped.setdefault(keyer(op), []).append(op)
    clusters = [ClusterDigest(name, ops) for name, ops in grouped.items()]
    return clusters, used_fallback


def build_digest(spec: dict[str, Any]) -> Digest:
    operations = iter_operations(spec)
    clusters, used_fallback = _group_operations(operations)
    return Digest(clusters, used_fallback)


__all__ = [
    "DIGEST_CHAR_BUDGET",
    "ClusterDigest",
    "Digest",
    "build_digest",
    "render_operation_line",
    "cluster_by_path_segment",
]
