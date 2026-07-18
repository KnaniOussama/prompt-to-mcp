import pytest

from prompt_to_mcp.llm import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    ENV_API_KEY,
    ENV_API_PROTOCOL,
    ENV_BASE_URL,
    ENV_MAX_OUTPUT_TOKENS,
    ENV_MODEL,
    LLMConfigError,
    resolve_config,
    resolve_max_output_tokens,
)


def _cfg(**kwargs):
    # Never read the real environment / .env in unit tests.
    kwargs.setdefault("env", {})
    kwargs.setdefault("load_dotenv_file", False)
    return resolve_config(**kwargs)


# --- preset defaults --------------------------------------------------------


def test_anthropic_preset_defaults():
    cfg = _cfg(provider="anthropic", env={"ANTHROPIC_API_KEY": "k"})
    assert cfg.protocol == "anthropic"
    assert cfg.model == "claude-sonnet-5"
    assert cfg.base_url is None
    assert cfg.api_key == "k"


def test_no_provider_defaults_to_anthropic():
    cfg = _cfg(env={"ANTHROPIC_API_KEY": "k"})
    assert cfg.protocol == "anthropic"
    assert cfg.model == "claude-sonnet-5"


def test_openrouter_preset_requires_model():
    with pytest.raises(LLMConfigError, match="No model"):
        _cfg(provider="openrouter", env={"MCP_DISTILL_API_KEY": "k"})


def test_openrouter_preset_with_model():
    cfg = _cfg(
        provider="openrouter",
        model="x/y",
        env={"MCP_DISTILL_API_KEY": "k"},
    )
    assert cfg.protocol == "openai"
    assert cfg.base_url == "https://openrouter.ai/api/v1"
    assert cfg.model == "x/y"


def test_ollama_needs_no_key():
    cfg = _cfg(provider="ollama", model="llama3")
    assert cfg.protocol == "openai"
    assert cfg.api_key == "not-needed"
    assert cfg.base_url.startswith("http://localhost:11434")


# --- precedence: flag > env > .env > preset --------------------------------


def test_flag_beats_env_beats_preset():
    cfg = _cfg(
        provider="anthropic",
        model="flag-model",
        env={"MCP_DISTILL_MODEL": "env-model", "ANTHROPIC_API_KEY": "k"},
    )
    assert cfg.model == "flag-model"  # flag wins


def test_env_beats_preset():
    cfg = _cfg(
        provider="anthropic",
        env={"MCP_DISTILL_MODEL": "env-model", "ANTHROPIC_API_KEY": "k"},
    )
    assert cfg.model == "env-model"  # env beats preset default


def test_api_key_fallback_chain():
    cfg = _cfg(provider="anthropic", env={"OPENAI_API_KEY": "fallback"})
    assert cfg.api_key == "fallback"
    cfg2 = _cfg(
        provider="anthropic",
        env={"P2M_API_KEY": "primary", "ANTHROPIC_API_KEY": "secondary"},
    )
    assert cfg2.api_key == "primary"


# --- new P2M_* names, legacy MCP_DISTILL_* fallbacks, and their precedence ---


def test_new_p2m_env_names():
    cfg = _cfg(
        provider="anthropic",
        env={"P2M_MODEL": "p2m-model", "P2M_API_KEY": "p2m-key"},
    )
    assert cfg.model == "p2m-model"
    assert cfg.api_key == "p2m-key"


def test_legacy_mcp_distill_env_fallback():
    """The old .env names keep working when no P2M_* name is present."""
    cfg = _cfg(
        provider="anthropic",
        env={"MCP_DISTILL_MODEL": "legacy-model", "MCP_DISTILL_API_KEY": "legacy-key"},
    )
    assert cfg.model == "legacy-model"
    assert cfg.api_key == "legacy-key"


def test_p2m_name_beats_legacy_name():
    cfg = _cfg(
        provider="anthropic",
        env={
            "P2M_MODEL": "new-model",
            "MCP_DISTILL_MODEL": "old-model",
            "P2M_API_KEY": "new-key",
            "MCP_DISTILL_API_KEY": "old-key",
        },
    )
    assert cfg.model == "new-model"
    assert cfg.api_key == "new-key"


def test_max_output_tokens_legacy_env_fallback():
    assert (
        resolve_max_output_tokens(
            env={"MCP_DISTILL_MAX_OUTPUT_TOKENS": "7000"}, load_dotenv_file=False
        )
        == 7000
    )


def test_max_output_tokens_new_name_beats_legacy():
    assert (
        resolve_max_output_tokens(
            env={"P2M_MAX_OUTPUT_TOKENS": "9000", "MCP_DISTILL_MAX_OUTPUT_TOKENS": "7000"},
            load_dotenv_file=False,
        )
        == 9000
    )


# --- custom base_url --------------------------------------------------------


def test_base_url_without_protocol_errors():
    with pytest.raises(LLMConfigError, match="protocol"):
        _cfg(base_url="https://example.com/v1", model="m", env={"MCP_DISTILL_API_KEY": "k"})


def test_base_url_with_protocol_ok():
    cfg = _cfg(
        base_url="https://example.com/v1",
        api_protocol="openai",
        model="m",
        env={"MCP_DISTILL_API_KEY": "k"},
    )
    assert cfg.protocol == "openai"
    assert cfg.base_url == "https://example.com/v1"


def test_env_protocol_and_base_url():
    cfg = _cfg(
        model="m",
        env={
            ENV_API_PROTOCOL: "openai",
            ENV_BASE_URL: "https://api.example.com",
            ENV_API_KEY: "k",
        },
    )
    assert cfg.protocol == "openai"
    assert cfg.base_url == "https://api.example.com"


# --- missing key / model error paths ---------------------------------------


def test_missing_key_errors():
    with pytest.raises(LLMConfigError, match=ENV_API_KEY):
        _cfg(provider="anthropic", model="m", env={})


def test_unknown_provider_errors():
    with pytest.raises(LLMConfigError, match="Unknown provider"):
        _cfg(provider="nope", env={"ANTHROPIC_API_KEY": "k"})


# --- .env pickup (tmp_path + monkeypatch, never the repo's real .env) -------


def test_dotenv_pickup(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "MCP_DISTILL_API_KEY=from-dotenv\nMCP_DISTILL_MODEL=dotenv-model\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    # env has no relevant keys -> values come from the .env file.
    cfg = resolve_config(provider="anthropic", env={}, load_dotenv_file=True)
    assert cfg.api_key == "from-dotenv"
    assert cfg.model == "dotenv-model"


# --- max output tokens resolution ------------------------------------------


def test_max_output_tokens_flag_beats_env():
    assert (
        resolve_max_output_tokens(
            flag=5, env={ENV_MAX_OUTPUT_TOKENS: "7"}, load_dotenv_file=False
        )
        == 5
    )


def test_max_output_tokens_env_beats_default():
    assert (
        resolve_max_output_tokens(env={ENV_MAX_OUTPUT_TOKENS: "7000"}, load_dotenv_file=False)
        == 7000
    )


def test_max_output_tokens_default():
    assert (
        resolve_max_output_tokens(env={}, load_dotenv_file=False)
        == DEFAULT_MAX_OUTPUT_TOKENS
        == 32768
    )


def test_max_output_tokens_invalid_errors():
    with pytest.raises(LLMConfigError, match="integer"):
        resolve_max_output_tokens(env={ENV_MAX_OUTPUT_TOKENS: "lots"}, load_dotenv_file=False)


def test_env_overrides_dotenv(tmp_path):
    (tmp_path / ".env").write_text("MCP_DISTILL_MODEL=dotenv-model\n", encoding="utf-8")
    cfg = resolve_config(
        provider="anthropic",
        env={"MCP_DISTILL_MODEL": "real-env-model", "ANTHROPIC_API_KEY": "k"},
        load_dotenv_file=True,
        dotenv_dir=tmp_path,
    )
    assert cfg.model == "real-env-model"  # real env beats .env
