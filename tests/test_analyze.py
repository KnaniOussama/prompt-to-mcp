import math

from prompt_to_mcp.analyze import (
    analyze_spec,
    cluster_by_path_segment,
    cluster_by_tag,
    cluster_operations,
    count_operations,
    count_pagination_operations,
    estimate_total_tokens,
    iter_operations,
)
from prompt_to_mcp.ingest import load_spec

FIXTURE = "tests/fixtures/petstore.yaml"


def _petstore_operations():
    spec = load_spec(FIXTURE)
    return iter_operations(spec)


# --- operation counting -----------------------------------------------------


def test_iter_operations_counts_petstore():
    ops = _petstore_operations()
    assert len(ops) == 6  # listPets, createPet, getPet, deletePet, listOrdersForPet, getInventory


def test_count_operations_by_method_and_deprecated():
    ops = _petstore_operations()
    total, by_method, deprecated = count_operations(ops)
    assert total == 6
    assert by_method == {"get": 4, "post": 1, "delete": 1}
    assert deprecated == 1  # deletePet is deprecated


# --- tag clustering -----------------------------------------------------


def test_cluster_by_tag_petstore():
    ops = _petstore_operations()
    clusters = cluster_by_tag(ops)
    assert clusters == {"pets": 4, "store": 2}


def test_cluster_operations_uses_tags_when_present():
    ops = _petstore_operations()
    clusters, used_fallback = cluster_operations(ops)
    assert used_fallback is False
    assert clusters == {"pets": 4, "store": 2}


def test_cluster_by_tag_untagged_bucket():
    spec = {
        "paths": {
            "/a": {"get": {"operationId": "opA", "tags": ["x"]}},
            "/b": {"get": {"operationId": "opB"}},
        }
    }
    ops = iter_operations(spec)
    clusters = cluster_by_tag(ops)
    assert clusters == {"x": 1, "(untagged)": 1}


# --- path-segment fallback clustering -----------------------------------------------------


def test_path_segment_fallback_when_no_tags_at_all():
    spec = {
        "paths": {
            "/pets": {"get": {"operationId": "listPets"}},
            "/pets/{id}": {"get": {"operationId": "getPet"}},
            "/orders": {"get": {"operationId": "listOrders"}},
        }
    }
    ops = iter_operations(spec)
    clusters, used_fallback = cluster_operations(ops)
    assert used_fallback is True
    assert clusters == {"pets": 2, "orders": 1}


def test_cluster_by_path_segment_direct():
    spec = {
        "paths": {
            "/widgets": {"get": {"operationId": "listWidgets"}},
            "/widgets/{id}/parts": {"get": {"operationId": "listParts"}},
        }
    }
    ops = iter_operations(spec)
    clusters = cluster_by_path_segment(ops)
    assert clusters == {"widgets": 2}


# --- pagination detection -----------------------------------------------------


def test_pagination_detection_petstore():
    ops = _petstore_operations()
    # listPets has `limit`, listOrdersForPet has `cursor` and `per_page`.
    assert count_pagination_operations(ops) == 2


def test_pagination_detection_ignores_unrelated_params():
    spec = {
        "paths": {
            "/things": {
                "get": {
                    "operationId": "listThings",
                    "parameters": [{"name": "search", "in": "query"}],
                }
            }
        }
    }
    ops = iter_operations(spec)
    assert count_pagination_operations(ops) == 0


# --- token estimation (pinned math on a tiny synthetic spec) -----------------


SYNTHETIC_SPEC = {
    "info": {"title": "Synthetic", "version": "0.0.1"},
    "paths": {
        "/a": {
            "get": {
                "operationId": "opA",
            }
        },
        "/widgets/{id}": {
            "get": {
                "operationId": "getWidget",
                "description": "Fetch a widget by id.",
                "parameters": [
                    {
                        "name": "id",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "string"},
                    },
                    {
                        "name": "verbose",
                        "in": "query",
                        "required": False,
                        "schema": {"type": "boolean"},
                    },
                ],
            }
        },
    },
}

# Pinned by hand: json.dumps({"description": "", "name": "opA", "parameters": [],
# "requestBody": None}, sort_keys=True) has length 73 -> ceil(73/4) == 19 tokens.
OP_A_CHARS = 73
OP_A_TOKENS = 19

# Pinned the same way for getWidget's payload -> length 262 -> ceil(262/4) == 66 tokens.
GET_WIDGET_CHARS = 262
GET_WIDGET_TOKENS = 66


def test_token_estimation_pinned_values():
    assert math.ceil(OP_A_CHARS / 4) == OP_A_TOKENS
    assert math.ceil(GET_WIDGET_CHARS / 4) == GET_WIDGET_TOKENS

    ops = iter_operations(SYNTHETIC_SPEC)
    total, top = estimate_total_tokens(ops, top_n=10)

    by_name = {c.name: c for c in top}
    assert by_name["opA"].chars == OP_A_CHARS
    assert by_name["opA"].tokens == OP_A_TOKENS
    assert by_name["getWidget"].chars == GET_WIDGET_CHARS
    assert by_name["getWidget"].tokens == GET_WIDGET_TOKENS

    assert total == OP_A_TOKENS + GET_WIDGET_TOKENS
    # Heaviest operation first.
    assert top[0].name == "getWidget"


def test_analyze_spec_petstore_end_to_end():
    spec = load_spec(FIXTURE)
    report = analyze_spec(spec)

    assert report.title == "Petstore"
    assert report.version == "1.0.0"
    assert report.servers == ["https://petstore.example.com/v1"]
    assert report.operation_count == 6
    assert report.naive_tool_count == 6
    assert report.naive_tool_count_warning is False
    assert report.deprecated_count == 1
    assert report.tag_clusters == {"pets": 4, "store": 2}
    assert report.used_path_fallback_clustering is False
    assert report.pagination_operation_count == 2
    assert {s.name for s in report.security_schemes} == {"apiKeyAuth", "petstoreAuth"}
    assert report.total_estimated_tokens > 0
    assert len(report.top_token_operations) == 6  # fewer than 10 ops total


def test_naive_tool_count_warning_threshold():
    spec = {
        "paths": {
            f"/thing{i}": {"get": {"operationId": f"op{i}"}} for i in range(41)
        }
    }
    report = analyze_spec(spec)
    assert report.operation_count == 41
    assert report.naive_tool_count_warning is True
