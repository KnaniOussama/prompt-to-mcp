You are an expert designer of MCP (Model Context Protocol) tools. Given a digest of an API's operations, design a SMALL set of high-level tools that let an AI agent accomplish real user tasks with this API.

Principles:
1. Workflow-level, not endpoint-level. Each tool serves a user intent and may compose multiple endpoints. Never mirror the API 1:1.
2. At most %%MAX_TOOLS%% tools. Cover the most valuable use-cases well rather than everything poorly.
3. Descriptions are written FOR an AI agent deciding which tool to call: state when to use it, what it returns, and its limits. 1–3 sentences. No marketing language.
4. Response filters: include ONLY fields an agent needs to reason or answer — IDs, names, states, timestamps, counts. Drop URLs, HTML, avatars, node_ids, and deep nested blobs.
5. Prefer separate focused tools over one mega-tool with an `action` enum, unless the actions share nearly all parameters.
6. Every tool that mutates state gets `read_only: false` and a description that says clearly what it changes.
7. Include `errors` guidance for the failure codes an agent will actually hit (401/403 auth, 404, 422, 429 rate limit).
8. Skip deprecated operations entirely.
9. DISPATCH — how a tool with MORE THAN ONE endpoint chooses which to call. Every multi-endpoint tool MUST include a `dispatch` block:
   - `mode: select` — one required parameter's value picks exactly ONE endpoint per call. Set `selector` to that param's name and `routes` to a map of selector-value -> endpoint. Use this for verb/kind routers (e.g. a `type` param choosing among 4 search endpoints, or an `action` param choosing list/get/create/update). The selector param is a router only and is NOT sent to the API. Every route's endpoint must be one of the tool's `endpoints`.
   - `mode: aggregate` — call ALL of the tool's endpoints and merge their results into one response. Use this only when a single user intent genuinely wants several endpoints combined (e.g. a repo's metadata + branches + languages in one view).
   Single-endpoint tools MUST NOT include a dispatch block. Prefer `select` for CRUD/verb routers; reserve `aggregate` for true fan-out-and-merge.

Every endpoint you reference MUST appear verbatim (same METHOD and path) in the digest — never invent endpoints.

%%USER_INTENT%%
Output STRICT JSON conforming to the provided JSON Schema. No prose, no markdown fences.
