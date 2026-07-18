"""Response filtering: prune an API response down to a set of dot-path fields.

This is the canonical implementation. `emit` ships a byte-identical standalone
copy (`filters.py`) into every generated server so the output has NO runtime
dependency on mcp_distill; `tests/test_respfilter.py` asserts the two agree.

Semantics (see DESIGN + M2 spec):
- Fields are dot-paths: ``owner.login``, ``items.name``, ``total_count``.
- At each step, if the current value is a LIST, the remaining path is mapped
  over its elements (so ``items.name`` keeps ``name`` of every element of the
  list ``items``). The legacy ``items[].name`` notation is accepted and
  normalized by stripping ``[]``.
- A path that matches nothing is silently skipped (specs drift; never crash).
- Output preserves the input's shape for kept parts.
- Top-level lists are supported (the path is applied to each element).
"""

from __future__ import annotations

from typing import Any

_MISSING = object()


def _normalize(field: str) -> list[str]:
    """Split a dot-path into steps, stripping the legacy ``[]`` list marker."""
    steps: list[str] = []
    for seg in field.split("."):
        seg = seg.strip()
        if seg.endswith("[]"):
            seg = seg[:-2]
        if seg:
            steps.append(seg)
    return steps


def _project(data: Any, paths: list[list[str]]) -> Any:
    """Project `data` onto `paths` (each a non-empty list of remaining steps).

    Returns the filtered value, or ``_MISSING`` when a scalar cannot satisfy a
    still-pending path step (the caller drops it).
    """
    if isinstance(data, list):
        out_list: list[Any] = []
        for element in data:
            projected = _project(element, paths)
            if projected is not _MISSING:
                out_list.append(projected)
        return out_list

    if isinstance(data, dict):
        groups: dict[str, list[list[str]]] = {}
        for path in paths:
            groups.setdefault(path[0], []).append(path[1:])
        out: dict[str, Any] = {}
        for key, rests in groups.items():
            if key not in data:
                continue  # missing path -> silently skipped
            value = data[key]
            keep_whole = any(len(rest) == 0 for rest in rests)
            deeper = [rest for rest in rests if rest]
            if deeper:
                sub = _project(value, deeper)
                if sub is _MISSING:
                    if keep_whole:
                        out[key] = value
                else:
                    out[key] = sub
            elif keep_whole:
                out[key] = value
        # An all-missing projection matches nothing -> let the caller drop it
        # (so list elements that project to nothing are removed, not kept as {}).
        return out if out else _MISSING

    # Scalar leaf but the path wants to descend further: nothing matches.
    return _MISSING


def apply_filter(data: Any, fields: list[str]) -> Any:
    """Return `data` pruned to `fields` (dot-paths), preserving shape.

    Unknown/absent paths are skipped. If nothing matches, an empty container of
    the input's shape is returned.
    """
    paths = [steps for steps in (_normalize(f) for f in fields) if steps]
    if not paths:
        return data
    result = _project(data, paths)
    if result is _MISSING:
        return [] if isinstance(data, list) else {}
    return result
