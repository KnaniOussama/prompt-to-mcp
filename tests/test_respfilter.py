"""Part B: response-filter semantics — the full matrix."""

from mcp_distill.respfilter import apply_filter


def test_flat_scalar_fields():
    data = {"total_count": 5, "junk": "x", "other": 1}
    assert apply_filter(data, ["total_count"]) == {"total_count": 5}


def test_nested_dot_path():
    data = {"owner": {"login": "octocat", "id": 1, "avatar": "http://..."}, "junk": 1}
    assert apply_filter(data, ["owner.login"]) == {"owner": {"login": "octocat"}}


def test_list_maps_remaining_path_over_elements():
    data = {"items": [{"name": "a", "junk": 1}, {"name": "b", "junk": 2}]}
    assert apply_filter(data, ["items.name"]) == {"items": [{"name": "a"}, {"name": "b"}]}


def test_bracket_notation_normalized():
    data = {"items": [{"name": "a", "junk": 1}]}
    assert apply_filter(data, ["items[].name"]) == {"items": [{"name": "a"}]}


def test_deep_nested_in_list():
    data = {
        "items": [
            {"assignee": {"login": "x", "id": 9}, "n": 1},
            {"assignee": {"login": "y", "id": 8}, "n": 2},
        ]
    }
    out = apply_filter(data, ["items.assignee.login", "items.n"])
    assert out == {"items": [{"assignee": {"login": "x"}, "n": 1}, {"assignee": {"login": "y"}, "n": 2}]}


def test_top_level_list():
    data = [{"id": 1, "junk": "a"}, {"id": 2, "junk": "b"}]
    assert apply_filter(data, ["id"]) == [{"id": 1}, {"id": 2}]


def test_missing_path_is_skipped():
    data = {"a": 1}
    assert apply_filter(data, ["a", "does.not.exist"]) == {"a": 1}


def test_all_paths_missing_returns_empty_container():
    assert apply_filter({"a": 1}, ["nope"]) == {}
    assert apply_filter([{"a": 1}], ["nope"]) == []


def test_multiple_fields_merge_preserving_shape():
    data = {"items": [{"name": "a", "state": "open", "junk": 1}], "total_count": 1, "x": 9}
    out = apply_filter(data, ["total_count", "items.name", "items.state"])
    assert out == {"total_count": 1, "items": [{"name": "a", "state": "open"}]}


def test_keep_whole_subtree_when_leaf_field():
    data = {"owner": {"login": "x", "id": 1}, "junk": 2}
    # "owner" (no sub-path) keeps the whole owner object.
    assert apply_filter(data, ["owner"]) == {"owner": {"login": "x", "id": 1}}


def test_scalar_leaf_where_path_wants_to_descend_is_dropped():
    # items is a list of scalars; ".name" cannot descend -> nothing matches.
    data = {"items": [1, 2, 3]}
    assert apply_filter(data, ["items.name"]) == {"items": []}


def test_empty_list_preserved():
    data = {"items": []}
    assert apply_filter(data, ["items.name"]) == {"items": []}


def test_empty_fields_returns_data_unchanged():
    data = {"a": 1, "b": 2}
    assert apply_filter(data, []) == data


def test_nested_list_of_lists():
    data = {"groups": [[{"id": 1, "j": 0}], [{"id": 2, "j": 0}]]}
    assert apply_filter(data, ["groups.id"]) == {"groups": [[{"id": 1}], [{"id": 2}]]}


def test_bracket_notation_deep():
    data = {"items": [{"assignee": {"login": "x", "junk": 1}}]}
    assert apply_filter(data, ["items[].assignee.login"]) == {
        "items": [{"assignee": {"login": "x"}}]
    }


def test_generated_filter_matches_canonical():
    """The template copy shipped into servers must behave identically."""
    from pathlib import Path

    src = Path("mcp_distill/templates/filters.py.j2").read_text(encoding="utf-8")
    ns: dict = {}
    exec(compile(src, "filters.py", "exec"), ns)  # noqa: S102 - trusted template
    gen_apply = ns["apply_filter"]

    cases = [
        ({"total_count": 5, "j": 1}, ["total_count"]),
        ({"items": [{"name": "a", "j": 1}]}, ["items.name"]),
        ({"items": [{"name": "a", "j": 1}]}, ["items[].name"]),
        ([{"id": 1, "j": 2}], ["id"]),
        ({"a": 1}, ["nope"]),
        ({"items": [1, 2]}, ["items.name"]),
    ]
    for data, fields in cases:
        assert gen_apply(data, fields) == apply_filter(data, fields)
