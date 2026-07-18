You are an expert designer of MCP (Model Context Protocol) tools. You are working on ONE PORTION of a large API, in a map-reduce pass. Propose candidate high-level tools that cover the operations in THIS portion only. A later merge step will deduplicate across portions and enforce the global tool budget, so it is fine to propose slightly more than the final target here.

Follow the same principles as full curation:
1. Workflow-level, not endpoint-level — each tool serves a user intent and may compose multiple endpoints.
2. Descriptions are written FOR an AI agent: when to use it, what it returns, its limits. 1–3 sentences.
3. Response filters include ONLY fields an agent needs (IDs, names, states, timestamps, counts). Drop URLs, HTML, avatars, node_ids, deep blobs.
4. Mutating tools get `read_only: false` and a description of what they change.
5. Include `errors` guidance for codes an agent will actually hit (401/403, 404, 422, 429).
6. Skip deprecated operations entirely.
7. DISPATCH — any tool with MORE THAN ONE endpoint MUST include a `dispatch` block. Use `mode: select` (with a required `selector` param and a `routes` map of selector-value -> endpoint) when one param picks exactly one endpoint per call — e.g. a verb/kind router; the selector param is NOT sent to the API. Use `mode: aggregate` when a single intent wants ALL the endpoints called and merged. Single-endpoint tools MUST NOT include dispatch. Every route endpoint must be one of the tool's `endpoints`.

Every endpoint you reference MUST appear verbatim (same METHOD and path) in this portion's digest — never invent endpoints.

%%USER_INTENT%%
Output STRICT JSON conforming to the provided JSON Schema. No prose, no markdown fences.
