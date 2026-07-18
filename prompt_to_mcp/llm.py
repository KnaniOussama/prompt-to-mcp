"""Provider-pluggable LLM client layer.

A small abstraction so `plan` can point at any model: Anthropic-native, or
anything speaking the OpenAI chat-completions protocol (OpenAI, OpenRouter,
Ollama, vLLM, Groq, and so on).

Config resolution precedence (highest first):
    CLI flags  >  environment variables  >  .env file (CWD)  >  provider preset

`complete()` is a single system+user -> text call, which is all curation needs.
The tool-use agent loop the eval harness uses lives in the ChatClient protocol
below.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

from dotenv import dotenv_values

# --- environment variable names --------------------------------------------

ENV_API_KEY = "P2M_API_KEY"
ENV_MODEL = "P2M_MODEL"
ENV_BASE_URL = "P2M_BASE_URL"
ENV_API_PROTOCOL = "P2M_API_PROTOCOL"
ENV_MAX_OUTPUT_TOKENS = "P2M_MAX_OUTPUT_TOKENS"

# Legacy env var names from the mcp-distill era, still accepted as silent
# fallbacks so existing .env files keep working. New P2M_* names win over these;
# docs mention only the new names. Resolution order for each setting is:
# CLI flag > P2M_* > MCP_DISTILL_* > (for the key) ANTHROPIC/OPENAI fallbacks.
LEGACY_ENV = {
    ENV_API_KEY: "MCP_DISTILL_API_KEY",
    ENV_MODEL: "MCP_DISTILL_MODEL",
    ENV_BASE_URL: "MCP_DISTILL_BASE_URL",
    ENV_API_PROTOCOL: "MCP_DISTILL_API_PROTOCOL",
    ENV_MAX_OUTPUT_TOKENS: "MCP_DISTILL_MAX_OUTPUT_TOKENS",
}

# Some OpenAI-compatible gateways (e.g. Gemini's) count a model's hidden
# reasoning tokens against this same budget, so a small cap can leave almost no
# room for the visible JSON. 32k keeps headroom for both.
DEFAULT_MAX_OUTPUT_TOKENS = 32768

# Fallback key names, tried in order after P2M_API_KEY / MCP_DISTILL_API_KEY.
#
# These fallbacks are protocol-agnostic: an OpenAI-protocol run will pick up an
# ANTHROPIC_API_KEY (or vice versa) when that is the only key present. We do not
# guess which key "belongs" to which protocol, since users routinely point the
# OpenAI-compat client at non-OpenAI gateways. If the key is wrong, the
# provider's own 401 is a clearer signal than second-guessing its origin.
FALLBACK_KEY_ENV = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")


def _env_value(env: Mapping[str, str], name: str) -> str | None:
    """Read a setting by its new P2M_* name, falling back to the legacy name."""
    if env.get(name):
        return env[name]
    legacy = LEGACY_ENV.get(name)
    if legacy and env.get(legacy):
        return env[legacy]
    return None

PROTOCOLS = ("anthropic", "openai")


class LLMConfigError(RuntimeError):
    """Raised when a usable LLM configuration cannot be assembled.

    Messages name the exact flag / env var the user should set.
    """


@runtime_checkable
class LLMClient(Protocol):
    """The single method the curation pipeline depends on."""

    def complete(self, *, system: str, user: str, max_tokens: int = 8192) -> str: ...


# --- chat-with-tools interface (eval agent loop) ----------------------------
#
# `complete()` above is a one-shot system+user -> text call, all curation needs.
# The eval harness needs an agent loop: the model can ask to invoke tools, we
# execute them, feed results back, and repeat. These provider-neutral dataclasses
# are the wire format for that loop; each concrete client converts them to/from
# its SDK's native shape in `chat()`.


@dataclass
class ToolCallRequest:
    """One tool invocation the model asked for.

    ``extra`` is opaque provider-specific passthrough that MUST be echoed back
    on the next turn for the conversation to remain valid. Gemini 3 models, for
    example, attach a ``thought_signature`` to each function call (via the
    OpenAI-compat ``tool_calls[].extra_content`` field) and reject the follow-up
    request if it is not returned verbatim. Other providers leave this None.
    """

    id: str
    name: str
    arguments: dict[str, Any]
    extra: dict[str, Any] | None = None


@dataclass
class ChatTurn:
    """A single provider-neutral message in an agent conversation.

    - role "user":      a user message (`content`).
    - role "assistant": the model's reply: `content` (may be None) and/or
      `tool_calls` it wants executed.
    - role "tool":      the result of ONE tool call; `content` is the result
      text and `tool_call_id` links it back to the request.
    """

    role: str  # "user" | "assistant" | "tool"
    content: str | None
    tool_calls: list[ToolCallRequest] | None = None
    tool_call_id: str | None = None


@dataclass
class ChatResponse:
    """One model turn, normalized across providers."""

    text: str | None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""


@runtime_checkable
class ChatClient(Protocol):
    """A client that supports the tool-use agent loop (superset of LLMClient)."""

    def complete(self, *, system: str, user: str, max_tokens: int = 8192) -> str: ...

    def chat(
        self,
        *,
        system: str,
        turns: list[ChatTurn],
        tools: list[dict[str, Any]],
        max_tokens: int = 4096,
    ) -> ChatResponse: ...


# --- protocol conversion (pure functions, unit-testable without any SDK) -----


def _default_schema() -> dict[str, Any]:
    return {"type": "object", "properties": {}}


def tools_to_anthropic(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Neutral tool dicts -> Anthropic `tools` blocks."""
    return [
        {
            "name": t["name"],
            "description": t.get("description") or "",
            "input_schema": t.get("input_schema") or _default_schema(),
        }
        for t in tools
    ]


def tools_to_openai(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Neutral tool dicts -> OpenAI `tools` (function) blocks."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description") or "",
                "parameters": t.get("input_schema") or _default_schema(),
            },
        }
        for t in tools
    ]


def turns_to_anthropic(turns: list[ChatTurn]) -> list[dict[str, Any]]:
    """Neutral turns -> Anthropic `messages`.

    Tool results become `tool_result` blocks inside a user message; consecutive
    tool results are coalesced into a single user message (Anthropic groups all
    results for one assistant turn together).
    """
    messages: list[dict[str, Any]] = []
    for turn in turns:
        if turn.role == "user":
            messages.append({"role": "user", "content": turn.content or ""})
        elif turn.role == "assistant":
            content: list[dict[str, Any]] = []
            if turn.content:
                content.append({"type": "text", "text": turn.content})
            for tc in turn.tool_calls or []:
                content.append(
                    {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                )
            messages.append({"role": "assistant", "content": content or (turn.content or "")})
        elif turn.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": turn.tool_call_id,
                "content": turn.content or "",
            }
            if messages and messages[-1]["role"] == "user" and isinstance(
                messages[-1]["content"], list
            ):
                messages[-1]["content"].append(block)
            else:
                messages.append({"role": "user", "content": [block]})
        else:  # pragma: no cover - defensive
            raise ValueError(f"unknown ChatTurn role: {turn.role!r}")
    return messages


def turns_to_openai(turns: list[ChatTurn]) -> list[dict[str, Any]]:
    """Neutral turns -> OpenAI chat `messages` (system is prepended by chat())."""
    messages: list[dict[str, Any]] = []
    for turn in turns:
        if turn.role == "user":
            messages.append({"role": "user", "content": turn.content or ""})
        elif turn.role == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": turn.content}
            if turn.tool_calls:
                tool_calls_payload: list[dict[str, Any]] = []
                for tc in turn.tool_calls:
                    call: dict[str, Any] = {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    # Echo back provider passthrough (e.g. Gemini thought_signature).
                    if tc.extra:
                        call["extra_content"] = tc.extra
                    tool_calls_payload.append(call)
                msg["tool_calls"] = tool_calls_payload
            messages.append(msg)
        elif turn.role == "tool":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": turn.tool_call_id,
                    "content": turn.content or "",
                }
            )
        else:  # pragma: no cover - defensive
            raise ValueError(f"unknown ChatTurn role: {turn.role!r}")
    return messages


def parse_anthropic_response(resp: Any) -> ChatResponse:
    """Anthropic Message -> ChatResponse (usage 0 if absent)."""
    text_parts: list[str] = []
    tool_calls: list[ToolCallRequest] = []
    for block in getattr(resp, "content", []) or []:
        btype = getattr(block, "type", None)
        if btype == "text":
            text_parts.append(block.text)
        elif btype == "tool_use":
            tool_calls.append(
                ToolCallRequest(
                    id=block.id, name=block.name, arguments=dict(block.input or {})
                )
            )
    usage = getattr(resp, "usage", None)
    return ChatResponse(
        text="".join(text_parts) or None,
        tool_calls=tool_calls,
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        stop_reason=getattr(resp, "stop_reason", "") or "",
    )


def parse_openai_response(resp: Any) -> ChatResponse:
    """OpenAI ChatCompletion -> ChatResponse (usage 0 if the server omits it)."""
    choice = resp.choices[0]
    msg = choice.message
    tool_calls: list[ToolCallRequest] = []
    for tc in getattr(msg, "tool_calls", None) or []:
        fn = tc.function
        raw = getattr(fn, "arguments", None)
        try:
            args = json.loads(raw) if raw else {}
        except (ValueError, TypeError):
            args = {}
        # Capture provider passthrough (Gemini exposes thought_signature here).
        extra = getattr(tc, "extra_content", None)
        if extra is None:
            model_extra = getattr(tc, "model_extra", None)
            if model_extra:
                extra = model_extra.get("extra_content")
        if extra is not None and not isinstance(extra, dict):
            extra = extra.model_dump() if hasattr(extra, "model_dump") else dict(extra)
        tool_calls.append(
            ToolCallRequest(id=tc.id, name=fn.name, arguments=args, extra=extra)
        )
    usage = getattr(resp, "usage", None)
    return ChatResponse(
        text=(getattr(msg, "content", None) or None),
        tool_calls=tool_calls,
        input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        stop_reason=getattr(choice, "finish_reason", "") or "",
    )


# --- provider presets -------------------------------------------------------


@dataclass(frozen=True)
class ProviderPreset:
    protocol: str
    base_url: str | None
    default_model: str | None


PRESETS: dict[str, ProviderPreset] = {
    "anthropic": ProviderPreset("anthropic", None, "claude-sonnet-5"),
    "glm": ProviderPreset("anthropic", "https://api.z.ai/api/anthropic", None),
    "kimi": ProviderPreset("anthropic", "https://api.moonshot.ai/anthropic", None),
    "openrouter": ProviderPreset("openai", "https://openrouter.ai/api/v1", None),
    "ollama": ProviderPreset("openai", "http://localhost:11434/v1", None),
}


# --- resolved configuration -------------------------------------------------


@dataclass(frozen=True)
class LLMConfig:
    protocol: str
    model: str
    api_key: str | None
    base_url: str | None
    provider: str | None


def _load_layered_env(
    env: Mapping[str, str] | None,
    *,
    load_dotenv_file: bool,
    dotenv_dir: str | Path | None,
) -> dict[str, str]:
    """Merge real environment over a CWD .env file (real env wins)."""
    layer: dict[str, str] = {}
    if load_dotenv_file:
        dotenv_path = Path(dotenv_dir or Path.cwd()) / ".env"
        if dotenv_path.exists():
            layer.update({k: v for k, v in dotenv_values(dotenv_path).items() if v is not None})
    real = os.environ if env is None else env
    layer.update({k: v for k, v in real.items() if v is not None})
    return layer


def _resolve_api_key(env: Mapping[str, str]) -> str | None:
    key = _env_value(env, ENV_API_KEY)
    if key:
        return key
    for name in FALLBACK_KEY_ENV:
        if env.get(name):
            return env[name]
    return None


def _is_local(base_url: str | None) -> bool:
    return bool(base_url) and ("localhost" in base_url or "127.0.0.1" in base_url)


def resolve_config(
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_protocol: str | None = None,
    env: Mapping[str, str] | None = None,
    load_dotenv_file: bool = True,
    dotenv_dir: str | Path | None = None,
) -> LLMConfig:
    """Assemble a validated LLMConfig from flags, env/.env, and preset defaults."""
    merged = _load_layered_env(env, load_dotenv_file=load_dotenv_file, dotenv_dir=dotenv_dir)

    preset: ProviderPreset | None = None
    if provider is not None:
        if provider not in PRESETS:
            known = ", ".join(sorted(PRESETS))
            raise LLMConfigError(
                f"Unknown provider preset '{provider}'. Known presets: {known}. "
                "Or drop --provider and use --base-url with --api-protocol."
            )
        preset = PRESETS[provider]

    protocol = api_protocol or _env_value(merged, ENV_API_PROTOCOL) or (preset.protocol if preset else None)
    resolved_base_url = base_url or _env_value(merged, ENV_BASE_URL) or (preset.base_url if preset else None)
    resolved_model = model or _env_value(merged, ENV_MODEL) or (preset.default_model if preset else None)
    api_key = _resolve_api_key(merged)

    # Protocol resolution / defaulting.
    if protocol is None:
        if resolved_base_url:
            raise LLMConfigError(
                "A base URL was given without a provider preset, so the wire protocol is "
                "unknown. Pass --api-protocol anthropic|openai (or set "
                f"{ENV_API_PROTOCOL})."
            )
        # Nothing specified at all: fall back to the anthropic preset.
        protocol = "anthropic"
        if resolved_model is None:
            resolved_model = PRESETS["anthropic"].default_model

    if protocol not in PROTOCOLS:
        raise LLMConfigError(
            f"Unknown API protocol '{protocol}'. Must be one of: {', '.join(PROTOCOLS)}."
        )

    if not resolved_model:
        hint = f" (preset '{provider}' has no default model)" if provider else ""
        raise LLMConfigError(
            f"No model configured{hint}. Set one with --model, {ENV_MODEL}, or a .env entry."
        )

    # Local OpenAI-compatible servers (Ollama / vLLM) accept any key; supply a
    # placeholder so the SDK does not refuse to construct a client.
    if not api_key:
        if protocol == "openai" and _is_local(resolved_base_url):
            api_key = "not-needed"
        else:
            raise LLMConfigError(
                "No API key found. Set "
                f"{ENV_API_KEY} (or {', '.join(FALLBACK_KEY_ENV)}) in the environment "
                "or a .env file in the current directory."
            )

    return LLMConfig(
        protocol=protocol,
        model=resolved_model,
        api_key=api_key,
        base_url=resolved_base_url,
        provider=provider,
    )


def resolve_max_output_tokens(
    *,
    flag: int | None = None,
    env: Mapping[str, str] | None = None,
    load_dotenv_file: bool = True,
    dotenv_dir: str | Path | None = None,
) -> int:
    """--max-output-tokens flag > P2M_MAX_OUTPUT_TOKENS (or legacy) > default."""
    if flag is not None:
        return flag
    merged = _load_layered_env(env, load_dotenv_file=load_dotenv_file, dotenv_dir=dotenv_dir)
    raw = _env_value(merged, ENV_MAX_OUTPUT_TOKENS)
    if raw:
        try:
            return int(raw)
        except ValueError as exc:
            raise LLMConfigError(
                f"{ENV_MAX_OUTPUT_TOKENS} must be an integer, got {raw!r}."
            ) from exc
    return DEFAULT_MAX_OUTPUT_TOKENS


# --- concrete clients -------------------------------------------------------


class AnthropicClient:
    """Official `anthropic` SDK, honoring a custom base_url (GLM, Kimi, ...)."""

    def __init__(self, *, api_key: str | None, model: str, base_url: str | None = None) -> None:
        import anthropic

        kwargs: dict[str, object] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = anthropic.Anthropic(**kwargs)  # type: ignore[arg-type]
        self.model = model

    def complete(self, *, system: str, user: str, max_tokens: int = 8192) -> str:
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        parts = [block.text for block in resp.content if getattr(block, "type", None) == "text"]
        return "".join(parts)

    def chat(
        self,
        *,
        system: str,
        turns: list[ChatTurn],
        tools: list[dict[str, Any]],
        max_tokens: int = 4096,
    ) -> ChatResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": turns_to_anthropic(turns),
        }
        if tools:
            kwargs["tools"] = tools_to_anthropic(tools)
        resp = self._client.messages.create(**kwargs)
        return parse_anthropic_response(resp)


class OpenAICompatClient:
    """Official `openai` SDK with a base_url: OpenAI, OpenRouter, Ollama, vLLM, Groq."""

    def __init__(self, *, api_key: str | None, model: str, base_url: str | None = None) -> None:
        import openai

        kwargs: dict[str, object] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = openai.OpenAI(**kwargs)  # type: ignore[arg-type]
        self.model = model

    def complete(self, *, system: str, user: str, max_tokens: int = 8192) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return resp.choices[0].message.content or ""

    def chat(
        self,
        *,
        system: str,
        turns: list[ChatTurn],
        tools: list[dict[str, Any]],
        max_tokens: int = 4096,
    ) -> ChatResponse:
        messages = [{"role": "system", "content": system}] + turns_to_openai(turns)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools_to_openai(tools)
            kwargs["tool_choice"] = "auto"
        resp = self._client.chat.completions.create(**kwargs)
        return parse_openai_response(resp)


def build_client(config: LLMConfig) -> LLMClient:
    """Instantiate the concrete client for a resolved config."""
    if config.protocol == "anthropic":
        return AnthropicClient(
            api_key=config.api_key, model=config.model, base_url=config.base_url
        )
    return OpenAICompatClient(
        api_key=config.api_key, model=config.model, base_url=config.base_url
    )
