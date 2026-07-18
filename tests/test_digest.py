from prompt_to_mcp.digest import build_digest
from prompt_to_mcp.ingest import load_spec

FIXTURE = "tests/fixtures/petstore.yaml"


def test_petstore_digest_content():
    spec = load_spec(FIXTURE)
    digest = build_digest(spec)
    assert digest.used_path_fallback is False
    assert set(digest.cluster_names) == {"pets", "store"}

    text = digest.render()
    assert "GET /pets listPets" in text
    assert "POST /pets createPet" in text
    assert "[paginated]" in text  # listPets has `limit`
    assert "[deprecated]" in text  # deletePet is deprecated
    assert "[params: petId,cursor,per_page]" in text  # listOrdersForPet (petId inherited)
    # Cluster headers present.
    assert "## pets (4 operations)" in text
    assert "## store (2 operations)" in text


def test_estimated_size_positive():
    spec = load_spec(FIXTURE)
    digest = build_digest(spec)
    assert digest.estimated_chars == len(digest.render())
    assert digest.estimated_tokens == -(-digest.estimated_chars // 4)  # ceil


def test_select_scopes_clusters():
    spec = load_spec(FIXTURE)
    digest = build_digest(spec).select(["pets"])
    assert digest.cluster_names == ["pets"]
    assert "store/inventory" not in digest.render()


# --- chunking: synthetic spec engineered to exceed a tiny budget -----------


def _synthetic_multicluster_spec(n_clusters=4, ops_per=3):
    paths = {}
    for c in range(n_clusters):
        tag = f"cluster{c}"
        for o in range(ops_per):
            paths[f"/{tag}/op{o}"] = {
                "get": {
                    "operationId": f"{tag}_op{o}",
                    "tags": [tag],
                    "summary": "A reasonably long summary line to add some bytes here.",
                }
            }
    return {"info": {"title": "Synthetic", "version": "0"}, "paths": paths}


def test_chunking_packs_whole_clusters():
    spec = _synthetic_multicluster_spec(n_clusters=4, ops_per=3)
    digest = build_digest(spec)
    assert len(digest.clusters) == 4

    # Budget just above a single cluster's size -> one cluster per chunk.
    one_cluster_size = digest.clusters[0].char_size
    chunks = digest.chunks(budget=one_cluster_size + 5)
    assert len(chunks) == 4
    # Every chunk holds exactly one whole cluster; union == all clusters.
    names = [c.name for chunk in chunks for c in chunk.clusters]
    assert sorted(names) == sorted(digest.cluster_names)
    for chunk in chunks:
        assert len(chunk.clusters) == 1


def test_chunking_greedy_packs_multiple():
    spec = _synthetic_multicluster_spec(n_clusters=4, ops_per=3)
    digest = build_digest(spec)
    total = digest.estimated_chars
    # A budget big enough for two clusters but not all four -> fewer chunks.
    chunks = digest.chunks(budget=total // 2 + 10)
    assert 1 < len(chunks) < 4
    names = [c.name for chunk in chunks for c in chunk.clusters]
    assert sorted(names) == sorted(digest.cluster_names)


def test_whole_digest_fits_default_budget():
    spec = load_spec(FIXTURE)
    digest = build_digest(spec)
    assert digest.fits()
    assert len(digest.chunks()) == 1
