import json

import pytest

from prompt_to_mcp.ingest import RefResolutionError, SpecLoadError, load_spec

FIXTURE = "tests/fixtures/petstore.yaml"


def test_load_yaml_spec():
    spec = load_spec(FIXTURE)
    assert spec["info"]["title"] == "Petstore"
    assert spec["openapi"] == "3.0.3"


def test_load_json_spec(tmp_path):
    yaml_spec = load_spec(FIXTURE, resolve_refs=False)
    json_path = tmp_path / "petstore.json"
    json_path.write_text(json.dumps(yaml_spec), encoding="utf-8")

    spec = load_spec(str(json_path))
    assert spec["info"]["title"] == "Petstore"


def test_ref_resolution_inlines_component_schemas():
    spec = load_spec(FIXTURE)
    pet_list_schema = spec["paths"]["/pets"]["get"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]
    # The $ref should be resolved: PetList -> array of Pet, with Pet's own
    # properties inlined rather than left as a $ref pointer.
    assert pet_list_schema["type"] == "array"
    item_schema = pet_list_schema["items"]
    assert item_schema["type"] == "object"
    assert "id" in item_schema["properties"]
    assert "name" in item_schema["properties"]


def test_load_missing_file_raises():
    with pytest.raises(SpecLoadError):
        load_spec("tests/fixtures/does-not-exist.yaml")


def test_load_spec_without_ref_resolution_keeps_refs():
    spec = load_spec(FIXTURE, resolve_refs=False)
    schema = spec["paths"]["/pets"]["get"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]
    assert schema == {"$ref": "#/components/schemas/PetList"}


def test_ref_resolution_error_carries_raw_spec(monkeypatch):
    import prompt_to_mcp.ingest as ingest_mod

    def boom(*args, **kwargs):
        raise RecursionError("simulated deep $ref cycle")

    monkeypatch.setattr(ingest_mod.jsonref, "replace_refs", boom)

    with pytest.raises(RefResolutionError) as exc_info:
        load_spec(FIXTURE)

    assert exc_info.value.raw_spec["info"]["title"] == "Petstore"
