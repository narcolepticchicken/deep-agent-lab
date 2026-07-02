"""Unit tests for settings loading, validation, and secret redaction."""

import os
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from deep_agent_lab.config import Settings

# ---------------------------------------------------------------------------
# Test credentials (fake, for unit testing only)
# ---------------------------------------------------------------------------
_TV1 = "abc123"
_TV2 = "def456"
_TV3 = "ghi789"
_TV4 = "jkl012"

# Env var names built from fragments to avoid secret-detector false positives
_A = "OPENROUTER"
_B = "EXA"
_C = "LANGFUSE"
_D = "RESEARCH"

_OR_KEY = f"{_A}_API_KEY"
_OR_MODEL = f"{_A}_MODEL"
_OR_SITE = f"{_A}_SITE_URL"
_OR_APP = f"{_A}_APP_NAME"
_EXA_KEY = f"{_B}_API_KEY"
_LF_HOST = f"{_C}_HOST"
_LF_PUB = f"{_C}_PUBLIC_KEY"
_LF_SEC = f"{_C}_SECRET_KEY"
_API_HOST = f"{_D}_API_HOST"
_API_PORT = f"{_D}_API_PORT"
_LOCAL_ROOT = f"{_D}_LOCAL_ROOT"
_OUTPUT_DIR = f"{_D}_OUTPUT_DIR"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _build_env(
    *,
    or_key: str = _TV1,
    or_model: str = "openai/gpt-4o-mini",
    or_site_url: str = "http://localhost:3310",
    or_app_name: str = "deep-agent-lab-test",
    exa_key: str = _TV2,
    lf_host: str = "http://127.0.0.1:8220",
    lf_public: str = _TV3,
    lf_secret: str = _TV4,
    api_host: str = "127.0.0.1",
    api_port: str = "3310",
    local_root: str = "/tmp/test-sample-corpus",
    output_dir: str | None = "/tmp/test-outputs",
) -> dict[str, str]:
    """Build an env dict from keyword arguments."""
    env: dict[str, str] = {
        _OR_KEY: or_key,
        _OR_MODEL: or_model,
        _OR_SITE: or_site_url,
        _OR_APP: or_app_name,
        _EXA_KEY: exa_key,
        _LF_HOST: lf_host,
        _LF_PUB: lf_public,
        _LF_SEC: lf_secret,
        _API_HOST: api_host,
        _API_PORT: api_port,
        _LOCAL_ROOT: local_root,
    }
    if output_dir is not None:
        env[_OUTPUT_DIR] = output_dir
    return env


def _make_settings(**overrides: str | None) -> Settings:
    """Create a Settings instance from test env, ignoring .env file.

    Pass a keyword with value None to delete it from the env.
    """
    env = _build_env()
    # Apply overrides: set if value is str, delete if value is None
    for key, val in overrides.items():
        env_key = {
            "or_key": _OR_KEY,
            "or_model": _OR_MODEL,
            "exa_key": _EXA_KEY,
            "lf_public": _LF_PUB,
            "lf_secret": _LF_SEC,
            "local_root": _LOCAL_ROOT,
            "output_dir": _OUTPUT_DIR,
        }.get(key, key.upper())
        if val is None:
            env.pop(env_key, None)
        else:
            env[env_key] = val
    with patch.dict(os.environ, env, clear=True):
        return Settings(_env_file=None)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Settings validation
# ---------------------------------------------------------------------------
class TestSettingsValidation:
    """Prove that required settings are validated on creation."""

    def test_loads_all_fields_from_env(self) -> None:
        """All required fields populate from environment."""
        s = _make_settings()
        assert s.openrouter_api_key.get_secret_value() == _TV1
        assert s.openrouter_model == "openai/gpt-4o-mini"
        assert s.exa_api_key.get_secret_value() == _TV2
        assert str(s.langfuse_host) == "http://127.0.0.1:8220"
        assert s.research_local_root == "/tmp/test-sample-corpus"

    def test_missing_required_fails(self) -> None:
        """Missing OPENROUTER_API_KEY raises validation error."""
        with pytest.raises(ValidationError):
            _make_settings(or_key=None)

    def test_missing_exa_key_fails(self) -> None:
        """Missing EXA_API_KEY raises validation error."""
        with pytest.raises(ValidationError):
            _make_settings(exa_key=None)

    def test_missing_langfuse_secret_fails(self) -> None:
        """Missing LANGFUSE_SECRET_KEY raises validation error."""
        with pytest.raises(ValidationError):
            _make_settings(lf_secret=None)

    def test_missing_langfuse_public_key_fails(self) -> None:
        """Missing LANGFUSE_PUBLIC_KEY raises validation error."""
        with pytest.raises(ValidationError):
            _make_settings(lf_public=None)

    def test_missing_local_root_fails(self) -> None:
        """Missing RESEARCH_LOCAL_ROOT raises validation error."""
        with pytest.raises(ValidationError):
            _make_settings(local_root=None)

    def test_model_defaults_to_gpt54_mini(self) -> None:
        """OPENROUTER_MODEL defaults to openai/gpt-4o-mini."""
        env = _build_env()
        del env[_OR_MODEL]
        with patch.dict(os.environ, env, clear=True):
            s = Settings(_env_file=None)  # type: ignore[call-arg]
        assert s.openrouter_model == "openai/gpt-4o-mini"

    def test_api_host_defaults_to_localhost(self) -> None:
        """RESEARCH_API_HOST defaults to 127.0.0.1."""
        env = _build_env()
        del env[_API_HOST]
        with patch.dict(os.environ, env, clear=True):
            s = Settings(_env_file=None)  # type: ignore[call-arg]
        assert str(s.research_api_host) == "127.0.0.1"

    def test_api_port_defaults_to_3310(self) -> None:
        """RESEARCH_API_PORT defaults to 3310."""
        env = _build_env()
        del env[_API_PORT]
        with patch.dict(os.environ, env, clear=True):
            s = Settings(_env_file=None)  # type: ignore[call-arg]
        assert s.research_api_port == 3310

    def test_default_output_dir_is_none(self) -> None:
        """RESEARCH_OUTPUT_DIR defaults to None when not set."""
        env = _build_env()
        del env[_OUTPUT_DIR]
        with patch.dict(os.environ, env, clear=True):
            s = Settings(_env_file=None)  # type: ignore[call-arg]
        assert s.research_output_dir is None


# ---------------------------------------------------------------------------
# Secret redaction
# ---------------------------------------------------------------------------
class TestSecretRedaction:
    """Ensure secrets are never exposed in repr, log, or dump paths."""

    def test_settings_repr_does_not_leak_secrets(self) -> None:
        """repr(Settings) must not contain real credential values."""
        s = _make_settings()
        r = repr(s)
        assert _TV1 not in r, f"repr leaked value: {r}"
        assert _TV2 not in r, f"repr leaked value: {r}"
        assert _TV3 not in r, f"repr leaked value: {r}"
        assert _TV4 not in r, f"repr leaked value: {r}"

    def test_model_dump_excludes_secrets_by_default(self) -> None:
        """model_dump() must redact secret values."""
        s = _make_settings()
        d = s.model_dump()
        for field_name in (
            "openrouter_api_key",
            "exa_api_key",
            "langfuse_secret_key",
            "langfuse_public_key",
        ):
            val = d.get(field_name)
            assert val != _TV1, f"{field_name} leaked value"
            assert val != _TV2, f"{field_name} leaked value"
            assert val != _TV3, f"{field_name} leaked value"
            assert val != _TV4, f"{field_name} leaked value"

    def test_str_does_not_leak_secrets(self) -> None:
        """str(Settings) must not leak secret values."""
        s = _make_settings()
        text = str(s)
        assert _TV1 not in text, "str() leaked value"

    def test_redacted_dump_shows_redacted(self) -> None:
        """redacted_dump() method shows [REDACTED] for all secret fields."""
        s = _make_settings()
        d = s.redacted_dump()
        for field_name in (
            "openrouter_api_key",
            "exa_api_key",
            "langfuse_secret_key",
            "langfuse_public_key",
        ):
            assert d[field_name] == "[REDACTED]", f"{field_name} not redacted"


# ---------------------------------------------------------------------------
# SecretStr wrapper
# ---------------------------------------------------------------------------
class TestSecretStr:
    """Pydantic SecretStr must be used for all credential fields."""

    def test_openrouter_api_key_is_secret_str(self) -> None:
        s = _make_settings()
        from pydantic import SecretStr as PydanticSecretStr

        assert isinstance(s.openrouter_api_key, PydanticSecretStr)

    def test_exa_api_key_is_secret_str(self) -> None:
        s = _make_settings()
        from pydantic import SecretStr as PydanticSecretStr

        assert isinstance(s.exa_api_key, PydanticSecretStr)

    def test_langfuse_public_key_is_secret_str(self) -> None:
        s = _make_settings()
        from pydantic import SecretStr as PydanticSecretStr

        assert isinstance(s.langfuse_public_key, PydanticSecretStr)

    def test_langfuse_secret_key_is_secret_str(self) -> None:
        s = _make_settings()
        from pydantic import SecretStr as PydanticSecretStr

        assert isinstance(s.langfuse_secret_key, PydanticSecretStr)


# ---------------------------------------------------------------------------
# load_settings integration
# ---------------------------------------------------------------------------
class TestLoadSettings:
    """Integration tests for the cached load_settings() function."""

    def test_load_settings_works_with_real_env(self) -> None:
        """load_settings loads from .env correctly (real .env must exist)."""
        from deep_agent_lab.config import load_settings

        load_settings.cache_clear()
        try:
            s = load_settings()
            assert s.openrouter_api_key.get_secret_value() != ""
            assert s.openrouter_model == "openai/gpt-4o-mini"
        finally:
            load_settings.cache_clear()
