"""Protocol conversion for the chat-with-tools layer, with no SDK network paths.

We feed the parsers SDK-SHAPED fakes (plain namespaces mirroring the anthropic
Message / openai ChatCompletion object graphs) and assert the neutral<->native
conversions round-trip correctly.
"""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

from prompt_to_mcp.llm import (
    ChatTurn,
    ToolCallRequest,
    parse_anthropic_response,
    parse_openai_response,
    tools_to_anthropic,
    tools_to_openai,
    turns_to_anthropic,
    turns_to_openai,
)

NEUTRAL_TOOLS = [
    {
        "name": "search",
        "description": "Search things",
        "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
    {"name": "noschema"},  # missing description + schema -> defaults filled in
]


# --- tools ------------------------------------------------------------------


def test_tools_to_anthropic():
    out = tools_to_anthropic(NEUTRAL_TOOLS)
    assert out[0] == {
        "name": "search",
        "description": "Search things",
        "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
    }
    # missing fields get sensible defaults
    assert out[1]["name"] == "noschema"
    assert out[1]["description"] == ""
    assert out[1]["input_schema"] == {"type": "object", "properties": {}}


def test_tools_to_openai():
    out = tools_to_openai(NEUTRAL_TOOLS)
    assert out[0]["type"] == "function"
    assert out[0]["function"]["name"] == "search"
    assert out[0]["function"]["parameters"]["properties"]["q"]["type"] == "string"
    assert out[1]["function"]["parameters"] == {"type": "object", "properties": {}}


# --- turns ------------------------------------------------------------------


def _convo() -> list[ChatTurn]:
    return [
        ChatTurn(role="user", content="hi"),
        ChatTurn(
            role="assistant",
            content="calling",
            tool_calls=[ToolCallRequest(id="c1", name="search", arguments={"q": "x"})],
        ),
        ChatTurn(role="tool", content="result-1", tool_call_id="c1"),
    ]


def test_turns_to_anthropic_tool_result_coalesces_into_user():
    msgs = turns_to_anthropic(_convo())
    assert msgs[0] == {"role": "user", "content": "hi"}
    # assistant message carries text + tool_use block
    assistant = msgs[1]
    assert assistant["role"] == "assistant"
    types = [b["type"] for b in assistant["content"]]
    assert types == ["text", "tool_use"]
    assert assistant["content"][1]["id"] == "c1"
    assert assistant["content"][1]["input"] == {"q": "x"}
    # tool result becomes a user message with a tool_result block
    tool_msg = msgs[2]
    assert tool_msg["role"] == "user"
    assert tool_msg["content"][0]["type"] == "tool_result"
    assert tool_msg["content"][0]["tool_use_id"] == "c1"


def test_turns_to_anthropic_coalesces_consecutive_tool_results():
    turns = [
        ChatTurn(role="user", content="hi"),
        ChatTurn(
            role="assistant",
            content=None,
            tool_calls=[
                ToolCallRequest(id="c1", name="a", arguments={}),
                ToolCallRequest(id="c2", name="b", arguments={}),
            ],
        ),
        ChatTurn(role="tool", content="r1", tool_call_id="c1"),
        ChatTurn(role="tool", content="r2", tool_call_id="c2"),
    ]
    msgs = turns_to_anthropic(turns)
    # both tool results land in ONE user message
    assert msgs[-1]["role"] == "user"
    assert [b["tool_use_id"] for b in msgs[-1]["content"]] == ["c1", "c2"]


def test_turns_to_openai():
    msgs = turns_to_openai(_convo())
    assert msgs[0] == {"role": "user", "content": "hi"}
    assistant = msgs[1]
    assert assistant["role"] == "assistant"
    assert assistant["tool_calls"][0]["id"] == "c1"
    assert assistant["tool_calls"][0]["function"]["name"] == "search"
    # arguments are JSON-encoded per the OpenAI schema
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"q": "x"}
    tool_msg = msgs[2]
    assert tool_msg == {"role": "tool", "tool_call_id": "c1", "content": "result-1"}


# --- response parsing -------------------------------------------------------


def test_parse_anthropic_response_text_and_tool_use():
    resp = NS(
        content=[
            NS(type="text", text="here"),
            NS(type="tool_use", id="tc1", name="search", input={"q": "y"}),
        ],
        usage=NS(input_tokens=11, output_tokens=7),
        stop_reason="tool_use",
    )
    out = parse_anthropic_response(resp)
    assert out.text == "here"
    assert out.tool_calls[0].id == "tc1"
    assert out.tool_calls[0].name == "search"
    assert out.tool_calls[0].arguments == {"q": "y"}
    assert (out.input_tokens, out.output_tokens) == (11, 7)
    assert out.stop_reason == "tool_use"


def test_parse_anthropic_response_missing_usage_is_zero():
    resp = NS(content=[NS(type="text", text="hi")], usage=None, stop_reason="end_turn")
    out = parse_anthropic_response(resp)
    assert out.text == "hi"
    assert out.tool_calls == []
    assert (out.input_tokens, out.output_tokens) == (0, 0)


def test_parse_openai_response_tool_calls():
    resp = NS(
        choices=[
            NS(
                message=NS(
                    content=None,
                    tool_calls=[
                        NS(
                            id="tc9",
                            function=NS(name="search", arguments='{"q": "z"}'),
                        )
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=NS(prompt_tokens=20, completion_tokens=4),
    )
    out = parse_openai_response(resp)
    assert out.text is None
    assert out.tool_calls[0].id == "tc9"
    assert out.tool_calls[0].arguments == {"q": "z"}
    assert (out.input_tokens, out.output_tokens) == (20, 4)
    assert out.stop_reason == "tool_calls"


def test_openai_thought_signature_roundtrip():
    """Gemini 3 attaches a thought_signature to each tool call and rejects the
    follow-up turn unless it is echoed back verbatim. Capture it on parse and
    re-emit it on turns_to_openai."""
    sig = {"google": {"thought_signature": "abc=="}}
    resp = NS(
        choices=[
            NS(
                message=NS(
                    content=None,
                    tool_calls=[
                        NS(
                            id="tc1",
                            function=NS(name="search", arguments='{"q": "x"}'),
                            extra_content=sig,
                        )
                    ],
                ),
                finish_reason="tool_calls",
            )
        ],
        usage=NS(prompt_tokens=1, completion_tokens=1),
    )
    parsed = parse_openai_response(resp)
    assert parsed.tool_calls[0].extra == sig

    # It must reappear on the reconstructed assistant message.
    turns = [
        ChatTurn(role="assistant", content=None, tool_calls=parsed.tool_calls),
    ]
    msgs = turns_to_openai(turns)
    assert msgs[0]["tool_calls"][0]["extra_content"] == sig


def test_parse_openai_response_bad_arguments_and_missing_usage():
    resp = NS(
        choices=[
            NS(
                message=NS(
                    content="final",
                    tool_calls=[NS(id="t", function=NS(name="f", arguments="not-json"))],
                ),
                finish_reason="stop",
            )
        ],
        usage=None,  # some OpenAI-compat gateways omit usage entirely
    )
    out = parse_openai_response(resp)
    assert out.text == "final"
    # unparseable arguments degrade to {} rather than crashing
    assert out.tool_calls[0].arguments == {}
    assert (out.input_tokens, out.output_tokens) == (0, 0)
