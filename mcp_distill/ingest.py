"""Spec loading: local file or http(s) URL, JSON or YAML, with $ref resolution.

Kept CLI-independent so later milestones (`plan`, `eval`) can reuse it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import jsonref
import yaml


class SpecLoadError(RuntimeError):
    """Raised when a spec cannot be fetched or parsed."""


class RefResolutionError(RuntimeError):
    """Raised when $ref resolution fails or is not fully reliable.

    The raw (un-dereferenced) spec is attached so callers can degrade
    gracefully instead of hard-failing.
    """

    def __init__(self, message: str, raw_spec: dict[str, Any]):
        super().__init__(message)
        self.raw_spec = raw_spec


def _is_url(spec: str) -> bool:
    return spec.startswith("http://") or spec.startswith("https://")


def _parse_text(text: str, *, hint_path: str | None = None) -> dict[str, Any]:
    """Parse text as JSON or YAML.

    JSON is attempted first when the source looks like JSON (by extension or
    by a leading '{'); otherwise YAML is used (YAML is a superset of JSON so
    this also transparently handles JSON files with a .yml/.yaml misnomer).
    """
    looks_like_json = (hint_path or "").lower().endswith(".json") or text.lstrip()[:1] == "{"
    if looks_like_json:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SpecLoadError(f"Could not parse spec as JSON or YAML: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SpecLoadError("Parsed spec is not a JSON/YAML object at the top level.")
    return parsed


def fetch_raw(spec: str) -> tuple[str, str]:
    """Fetch the raw text of a spec from a local path or URL.

    Returns (text, base_uri) where base_uri is used for relative $ref
    resolution.
    """
    if _is_url(spec):
        try:
            resp = httpx.get(spec, follow_redirects=True, timeout=60.0)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise SpecLoadError(f"Failed to fetch spec from {spec}: {exc}") from exc
        return resp.text, spec

    path = Path(spec)
    if not path.exists():
        raise SpecLoadError(f"Spec file not found: {spec}")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SpecLoadError(f"Could not read spec file {spec}: {exc}") from exc
    return text, path.resolve().as_uri()


def load_spec(spec: str, *, resolve_refs: bool = True) -> dict[str, Any]:
    """Load an OpenAPI spec from a local file path or http(s) URL.

    Handles JSON or YAML. When `resolve_refs` is True (default), attempts to
    resolve all internal/external $refs via jsonref so downstream analysis
    can treat the spec as fully inlined. If resolution fails (e.g. on huge
    specs that blow recursion limits), raises RefResolutionError carrying the
    raw spec so callers can fall back gracefully.
    """
    text, base_uri = fetch_raw(spec)
    raw = _parse_text(text, hint_path=spec)

    if not resolve_refs:
        return raw

    try:
        resolved = jsonref.replace_refs(raw, base_uri=base_uri, lazy_load=False, proxies=False)
    except Exception as exc:  # noqa: BLE001 - deliberately broad, see RefResolutionError contract
        raise RefResolutionError(
            f"$ref resolution failed ({type(exc).__name__}: {exc}); "
            "falling back to the raw, un-dereferenced spec.",
            raw_spec=raw,
        ) from exc

    if not isinstance(resolved, dict):
        raise RefResolutionError(
            "$ref resolution did not produce an object at the top level.",
            raw_spec=raw,
        )
    return resolved
