"""Provider-pluggable LLM client layer.

A deliberately tiny abstraction so `plan` (and later milestones) can point at
ANY model: Anthropic-native, or anything speaking the OpenAI chat-completions
protocol (OpenAI, OpenRouter, Ollama, vLLM, Groq, ...).

Config resolution precedence (highest first):
    CLI flags  >  environment variables  >  .env file (CWD)  >  provider preset

NOTE: M3's eval harness will extend the LLMClient protocol with tool-use
support (an agent loop). Do NOT build that here — `complete()` is a single
system+user -> text call, which is all curation needs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, runtime_checkable

from dotenv import dotenv_values

# --- environment variable names --------------------------------------------

ENV_API_KEY = "MCP_DISTILL_API_KEY"
ENV_MODEL = "MCP_DISTILL_MODEL"
ENV_BASE_URL = "MCP_DISTILL_BASE_URL"
ENV_API_PROTOCOL = "MCP_DISTILL_API_PROTOCOL"
ENV_MAX_OUTPUT_TOKENS = "MCP_DISTILL_MAX_OUTPUT_TOKENS"

# Generous default: some OpenAI-compatible gateways (e.g. Gemini's) count a
# model's hidden REASONING tokens against this same budget, so a small cap can
# leave almost no room for the visible JSON. 32k keeps headroom for both.
DEFAULT_MAX_OUTPUT_TOKENS = 32768

# Fallback key names, tried in order after MCP_DISTILL_API_KEY.
#
# NOTE: these fallbacks are protocol-agnostic BY DESIGN — an OpenAI-protocol run
# will happily pick up an ANTHROPIC_API_KEY (or vice versa) if that is the only
# key present. We do not try to guess which key "belongs" to which protocol:
# users routinely point the OpenAI-compat client at non-OpenAI gateways, and a
# stray key from the other ecosystem is harmless here — if it is wrong, the
# provider's own 401/authentication error is the clearest, most actionable
# signal, far better than us second-guessing the key's origin.
FALLBACK_KEY_ENV = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")

PROTOCOLS = ("anthropic", "openai")


class LLMConfigError(RuntimeError):
    """Raised when a usable LLM configuration cannot be assembled.

    Messages name the exact flag / env var the user should set.
    """


@runtime_checkable
class LLMClient(Protocol):
    """The single method the curation pipeline depends on."""

    def complete(self, *, system: str, user: str, max_tokens: int = 8192) -> str: ...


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
    if env.get(ENV_API_KEY):
        return env[ENV_API_KEY]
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

    protocol = api_protocol or merged.get(ENV_API_PROTOCOL) or (preset.protocol if preset else None)
    resolved_base_url = base_url or merged.get(ENV_BASE_URL) or (preset.base_url if preset else None)
    resolved_model = model or merged.get(ENV_MODEL) or (preset.default_model if preset else None)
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
    """--max-output-tokens flag > MCP_DISTILL_MAX_OUTPUT_TOKENS > default."""
    if flag is not None:
        return flag
    merged = _load_layered_env(env, load_dotenv_file=load_dotenv_file, dotenv_dir=dotenv_dir)
    raw = merged.get(ENV_MAX_OUTPUT_TOKENS)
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


class OpenAICompatClient:
    """Official `openai` SDK with a base_url — OpenAI, OpenRouter, Ollama, vLLM, Groq..."""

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


def build_client(config: LLMConfig) -> LLMClient:
    """Instantiate the concrete client for a resolved config."""
    if config.protocol == "anthropic":
        return AnthropicClient(
            api_key=config.api_key, model=config.model, base_url=config.base_url
        )
    return OpenAICompatClient(
        api_key=config.api_key, model=config.model, base_url=config.base_url
    )
