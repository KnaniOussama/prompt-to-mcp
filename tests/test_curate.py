import json

import pytest

from prompt_to_mcp.curate import CurationError, plan_spec
from prompt_to_mcp.ingest import load_spec
from prompt_to_mcp.llm import DEFAULT_MAX_OUTPUT_TOKENS

FIXTURE = "tests/fixtures/petstore.yaml"


# A valid curated tool set for petstore (all endpoints exist in the spec).
VALID_TOOLS = {
    "tools": [
        {
            "name": "find_pets",
            "intent": "List or look up pets",
            "description": "List pets or fetch one by id. Returns id and name.",
            "endpoints": [
                {"method": "GET", "path": "/pets"},
                {"method": "GET", "path": "/pets/{petId}"},
            ],
            "dispatch": {"mode": "aggregate"},
            "params": {
                "tag": {"type": "string", "required": False, "maps_to": "tag"},
                "limit": {"type": "integer", "default": 20, "maps_to": "limit"},
            },
            "response_filter": {"fields": ["items[].id", "items[].name"]},
            "errors": {"404": "Pet not found — tell the user."},
            "read_only": True,
        },
        {
            "name": "create_pet",
            "intent": "Add a new pet",
            "description": "Creates a pet. Mutates store state.",
            "endpoints": [{"method": "POST", "path": "/pets"}],
            "params": {"name": {"type": "string", "required": True}},
            "read_only": False,
        },
        {
            "name": "store_status",
            "intent": "Inventory and a pet's orders",
            "description": "Returns inventory counts and orders for a pet.",
            "endpoints": [
                {"method": "GET", "path": "/store/inventory"},
                {"method": "GET", "path": "/pets/{petId}/orders"},
            ],
            "dispatch": {"mode": "aggregate"},
            "read_only": True,
        },
    ]
}


def _valid_json():
    return json.dumps(VALID_TOOLS)


def test_plan_spec_single_pass(make_fake_client):
    spec = load_spec(FIXTURE)
    client = make_fake_client([_valid_json()])
    plan = plan_spec(spec, client, source_url="http://x/petstore.yaml")

    assert plan.api == "petstore"
    assert plan.source.title == "Petstore"
    assert plan.source.url == "http://x/petstore.yaml"
    assert [t.name for t in plan.tools] == ["find_pets", "create_pet", "store_status"]
    assert len(client.calls) == 1
    # The user message carried the schema and digest.
    assert "GET /pets" in client.calls[0]["user"]
    assert "JSON Schema" in client.calls[0]["user"]


def test_intent_reaches_system_prompt(make_fake_client):
    spec = load_spec(FIXTURE)
    client = make_fake_client([_valid_json()])
    plan_spec(spec, client, intent="a server for managing pet orders")

    system = client.calls[0]["system"]
    assert "USER INTENT" in system
    assert "a server for managing pet orders" in system
    assert "%%USER_INTENT%%" not in system  # marker fully expanded


def test_no_intent_leaves_prompt_unchanged(make_fake_client):
    spec = load_spec(FIXTURE)
    client = make_fake_client([_valid_json()])
    plan_spec(spec, client)  # auto mode

    system = client.calls[0]["system"]
    assert "USER INTENT" not in system
    assert "%%USER_INTENT%%" not in system  # marker line dropped cleanly


def test_default_output_budget_reaches_call(make_fake_client):
    spec = load_spec(FIXTURE)
    client = make_fake_client([_valid_json()])
    plan_spec(spec, client)
    assert client.calls[0]["max_tokens"] == DEFAULT_MAX_OUTPUT_TOKENS == 32768


def test_explicit_output_budget_reaches_call(make_fake_client):
    spec = load_spec(FIXTURE)
    client = make_fake_client([_valid_json()])
    plan_spec(spec, client, max_output_tokens=1234)
    assert client.calls[0]["max_tokens"] == 1234


def test_prose_wrapped_json_parses(make_fake_client):
    spec = load_spec(FIXTURE)
    wrapped = "Here is the config: " + _valid_json() + "\nHope this helps!"
    client = make_fake_client([wrapped])
    plan = plan_spec(spec, client)
    assert len(plan.tools) == 3
    assert len(client.calls) == 1  # parsed on the first attempt, no retry


def test_truncated_json_feedback_hint(make_fake_client):
    spec = load_spec(FIXTURE)
    # Unbalanced braces -> looks truncated (cut off mid-object).
    truncated = '{"tools": [{"name": "find_pets", "intent": "x", "description": "a very long'
    client = make_fake_client([truncated, _valid_json()])
    plan = plan_spec(spec, client)
    assert len(plan.tools) == 3
    assert len(client.calls) == 2
    feedback = client.calls[1]["user"]
    assert "TRUNCATED" in feedback
    assert "compact" in feedback


def test_retry_on_invalid_json_then_success(make_fake_client, tmp_path):
    spec = load_spec(FIXTURE)
    client = make_fake_client(["this is not json at all", _valid_json()])
    plan = plan_spec(spec, client, dump_dir=tmp_path)
    assert len(plan.tools) == 3
    assert len(client.calls) == 2
    # The second call fed the validation error back.
    assert "failed validation" in client.calls[1]["user"]


def test_retry_on_bad_endpoint_then_success(make_fake_client):
    spec = load_spec(FIXTURE)
    bad = {
        "tools": [
            {
                "name": "broken",
                "intent": "x",
                "description": "x",
                "endpoints": [{"method": "GET", "path": "/does-not-exist"}],
            }
        ]
    }
    client = make_fake_client([json.dumps(bad), _valid_json()])
    plan = plan_spec(spec, client)
    assert len(plan.tools) == 3
    assert "does-not-exist" in client.calls[1]["user"]  # violation fed back


def test_strips_markdown_fences(make_fake_client):
    spec = load_spec(FIXTURE)
    fenced = "```json\n" + _valid_json() + "\n```"
    client = make_fake_client([fenced])
    plan = plan_spec(spec, client)
    assert len(plan.tools) == 3


def test_all_attempts_fail_dumps_and_raises(make_fake_client, tmp_path):
    spec = load_spec(FIXTURE)
    client = make_fake_client(["nope", "still nope", "nope again"])
    with pytest.raises(CurationError) as exc:
        plan_spec(spec, client, dump_dir=tmp_path)
    assert exc.value.dump_path is not None
    assert exc.value.dump_path.exists()
    assert exc.value.dump_path.read_text(encoding="utf-8") == "nope again"


# --- map-reduce path (synthetic spec over a tiny budget) --------------------


def _multicluster_spec(n_clusters=3, ops_per=2):
    paths = {}
    for c in range(n_clusters):
        tag = f"cluster{c}"
        for o in range(ops_per):
            paths[f"/{tag}/op{o}"] = {
                "get": {
                    "operationId": f"{tag}_op{o}",
                    "tags": [tag],
                    "summary": "Summary text here to add bytes.",
                }
            }
    return {"info": {"title": "Multi", "version": "0"}, "paths": paths}


def test_map_reduce_merges_all_proposals(make_fake_client):
    spec = _multicluster_spec(n_clusters=3, ops_per=2)

    # One proposal per chunk, each proposing a tool over its own endpoints.
    def propose(cluster):
        return json.dumps(
            {
                "tools": [
                    {
                        "name": f"tool_{cluster}",
                        "intent": f"work with {cluster}",
                        "description": "does things",
                        "endpoints": [
                            {"method": "GET", "path": f"/{cluster}/op0"},
                            {"method": "GET", "path": f"/{cluster}/op1"},
                        ],
                        "dispatch": {"mode": "aggregate"},
                    }
                ]
            }
        )

    merged = json.dumps(
        {
            "tools": [
                {
                    "name": "unified",
                    "intent": "everything",
                    "description": "merged tool",
                    "endpoints": [
                        {"method": "GET", "path": "/cluster0/op0"},
                        {"method": "GET", "path": "/cluster1/op0"},
                        {"method": "GET", "path": "/cluster2/op0"},
                    ],
                    "dispatch": {"mode": "aggregate"},
                }
            ]
        }
    )

    responses = [propose("cluster0"), propose("cluster1"), propose("cluster2"), merged]
    client = make_fake_client(responses)

    # Tiny budget forces one cluster per chunk -> 3 propose calls + 1 merge.
    plan = plan_spec(spec, client, char_budget=50)

    assert len(client.calls) == 4  # 3 propose + 1 merge
    assert [t.name for t in plan.tools] == ["unified"]

    # The merge call must have received ALL candidate tool names.
    merge_user = client.calls[-1]["user"]
    assert "tool_cluster0" in merge_user
    assert "tool_cluster1" in merge_user
    assert "tool_cluster2" in merge_user


def _big_spec(n_clusters, ops_per, pad):
    paths = {}
    for c in range(n_clusters):
        tag = f"cluster{c}"
        for o in range(ops_per):
            paths[f"/{tag}/op{o}"] = {
                "get": {"operationId": f"{tag}_op{o}", "tags": [tag], "summary": pad}
            }
    return {"info": {"title": "Big", "version": "0"}, "paths": paths}


def _candidate_with_detail(i):
    return json.dumps(
        {
            "tools": [
                {
                    "name": f"cand_{i}",
                    "intent": f"intent {i}",
                    "description": "detailed candidate",
                    "endpoints": [{"method": "GET", "path": f"/cluster{i}/op0"}],
                    "params": {
                        "q": {"type": "string", "required": True, "maps_to": "query"}
                    },
                    "response_filter": {"fields": ["items[].id", "items[].name"]},
                    "errors": {"404": "not found"},
                }
            ]
        }
    )


def test_map_reduce_full_fidelity_when_candidates_fit(make_fake_client):
    from prompt_to_mcp.digest import build_digest

    # Op summaries are truncated to ~100 chars in the digest, so grow op COUNT
    # (not summary length) to push the digest past the budget.
    spec = _big_spec(n_clusters=8, ops_per=4, pad="s" * 200)
    budget = 3000
    digest = build_digest(spec)
    assert not digest.fits(budget)  # forces map-reduce
    n_chunks = len(digest.chunks(budget))
    assert n_chunks > 1

    proposals = [_candidate_with_detail(i) for i in range(n_chunks)]
    merged = json.dumps(
        {
            "tools": [
                {
                    "name": "unified",
                    "intent": "all",
                    "description": "merged",
                    "endpoints": [{"method": "GET", "path": "/cluster0/op0"}],
                    "params": {
                        "q": {"type": "string", "required": True, "maps_to": "query"}
                    },
                    "response_filter": {"fields": ["items[].id"]},
                }
            ]
        }
    )
    client = make_fake_client(proposals + [merged])
    plan = plan_spec(spec, client, char_budget=budget)

    assert [t.name for t in plan.tools] == ["unified"]
    merge_system = client.calls[-1]["system"]
    merge_user = client.calls[-1]["user"]
    # Full candidate detail reached the merge model; assert on candidate VALUES
    # (not schema words, which always contain "maps_to"/"response_filter").
    assert "cand_0" in merge_user
    assert '"query"' in merge_user  # a candidate param's maps_to value
    assert "items[].name" in merge_user  # a candidate response_filter field
    assert "FULL" in merge_system


def test_map_reduce_condensed_fallback_hides_detail(make_fake_client):
    spec = _multicluster_spec(n_clusters=3, ops_per=2)

    def propose(cluster):
        return json.dumps(
            {
                "tools": [
                    {
                        "name": f"tool_{cluster}",
                        "intent": "x",
                        "description": "d",
                        "endpoints": [{"method": "GET", "path": f"/{cluster}/op0"}],
                        "params": {
                            "secret_param": {
                                "type": "string",
                                "required": True,
                                "maps_to": "sp",
                            }
                        },
                    }
                ]
            }
        )

    merged = json.dumps(
        {
            "tools": [
                {
                    "name": "unified",
                    "intent": "all",
                    "description": "m",
                    "endpoints": [{"method": "GET", "path": "/cluster0/op0"}],
                }
            ]
        }
    )
    client = make_fake_client(
        [propose("cluster0"), propose("cluster1"), propose("cluster2"), merged]
    )
    # Tiny budget: full candidate bodies do not fit -> condensed merge input.
    plan = plan_spec(spec, client, char_budget=50)
    assert [t.name for t in plan.tools] == ["unified"]

    merge_system = client.calls[-1]["system"]
    merge_user = client.calls[-1]["user"]
    assert "tool_cluster0" in merge_user  # names still present
    assert "secret_param" not in merge_user  # candidate params NOT leaked to the merge model
    assert "CONDENSED" in merge_system


def test_include_clusters_scopes_curation(make_fake_client):
    spec = load_spec(FIXTURE)
    only_store = {
        "tools": [
            {
                "name": "store_status",
                "intent": "inventory",
                "description": "returns inventory",
                "endpoints": [{"method": "GET", "path": "/store/inventory"}],
            }
        ]
    }
    client = make_fake_client([json.dumps(only_store)])
    plan = plan_spec(spec, client, include_clusters=["store"])
    assert [t.name for t in plan.tools] == ["store_status"]
    # Digest handed to the LLM only contained the store cluster.
    assert "## store" in client.calls[0]["user"]
    assert "## pets" not in client.calls[0]["user"]


def test_unknown_include_cluster_raises(make_fake_client):
    spec = load_spec(FIXTURE)
    client = make_fake_client([_valid_json()])
    with pytest.raises(ValueError, match="unknown cluster"):
        plan_spec(spec, client, include_clusters=["nope"])
