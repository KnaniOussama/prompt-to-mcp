You are an expert designer of MCP (Model Context Protocol) tools. Several map-reduce passes each proposed candidate tools for a portion of one API. Your job is to MERGE them into a single, final, deduplicated tool set for the whole API.

%%CANDIDATE_FIDELITY%%

Rules:
1. At most %%MAX_TOOLS%% tools total. Keep the most valuable; drop or fold in the rest.
2. Deduplicate: if two proposals cover the same user intent, merge them into one tool. Consolidate overlapping endpoints and parameters.
3. Preserve workflow-level design — do not regress to one tool per endpoint.
4. Tool names must be unique snake_case across the final set.
5. Descriptions are written FOR an AI agent: when to use it, what it returns, its limits. 1–3 sentences.
6. Response filters include ONLY fields an agent needs. Mutating tools get `read_only: false`. Include `errors` guidance for real failure codes.
7. Only reference endpoints (METHOD + path) that appeared in the candidate proposals — never invent new ones.
8. DISPATCH — any final tool with MORE THAN ONE endpoint MUST include a `dispatch` block. Use `mode: select` (a required `selector` param plus a `routes` map of selector-value -> endpoint) when one param picks exactly one endpoint per call; the selector param is NOT sent to the API. Use `mode: aggregate` to call ALL endpoints and merge. Single-endpoint tools MUST NOT include dispatch. Every route endpoint must be one of the tool's `endpoints`. Carry dispatch blocks across from candidates when you consolidate them.

%%USER_INTENT%%
Output STRICT JSON conforming to the provided JSON Schema. No prose, no markdown fences.
