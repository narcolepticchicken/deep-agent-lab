"""Typed configuration loading from .env with secret redaction."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# ---------------------------------------------------------------------------
# Default model
# ---------------------------------------------------------------------------
# Real, resolvable OpenRouter model id used as the shipped default. Kept in a
# single constant so config, tracing, and the research service never drift or
# reintroduce a placeholder id. Override at runtime via OPENROUTER_MODEL.
DEFAULT_OPENROUTER_MODEL = "openai/gpt-4o-mini"


# ---------------------------------------------------------------------------
# Ensure .env is loaded before any Settings instantiation
# ---------------------------------------------------------------------------
_env_loaded = False


def _ensure_dotenv() -> None:
    """Load .env once from the repo root (idempotent)."""
    global _env_loaded
    if _env_loaded:
        return
    # repo root is the parent of this file's src/deep_agent_lab directory
    repo_root = Path(__file__).resolve().parent.parent.parent
    dotenv_path = repo_root / ".env"
    if dotenv_path.exists():
        load_dotenv(dotenv_path, override=False)
    _env_loaded = True


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
class Settings(BaseSettings):
    """Application settings loaded from environment / .env.

    Secret fields (API keys, tokens) are declared as ``SecretStr`` so that
    their plain-text values are never exposed in ``repr``, ``str``, or
    ``model_dump`` (by default).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # case_sensitive=False is the default, so OPENROUTER_API_KEY
        # maps to openrouter_api_key etc.
    )

    # -- OpenRouter -----------------------------------------------------------
    openrouter_api_key: SecretStr = Field(..., description="OpenRouter API key")
    openrouter_model: str = Field(
        default=DEFAULT_OPENROUTER_MODEL,
        description="OpenRouter model identifier",
    )
    openrouter_site_url: str = Field(
        default="http://localhost:3310",
    )
    openrouter_app_name: str = Field(
        default="deep-agent-lab",
    )

    # -- Exa ------------------------------------------------------------------
    exa_api_key: SecretStr = Field(..., description="Exa API key")

    # -- Langfuse -------------------------------------------------------------
    langfuse_host: str = Field(
        default="http://127.0.0.1:8220",
    )
    langfuse_public_key: SecretStr = Field(
        ...,
        description="Langfuse public key",
    )
    langfuse_secret_key: SecretStr = Field(
        ...,
        description="Langfuse secret key",
    )

    # -- Research API ---------------------------------------------------------
    research_api_host: str = Field(default="127.0.0.1")
    research_api_port: int = Field(default=3310, ge=1, le=65535)

    # -- Local file research --------------------------------------------------
    research_local_root: str = Field(
        ...,
        description="Root directory for local-file research",
    )
    research_output_dir: str | None = Field(
        default=None,
        description="Directory for writing research output files",
    )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def redacted_dump(self) -> dict[str, Any]:
        """Return a dict with all secret fields redacted to ``'[REDACTED]'``."""
        d = self.model_dump()
        for name, _field_info in type(self).model_fields.items():
            if isinstance(getattr(self, name, None), SecretStr):
                d[name] = "[REDACTED]"
        return d


# ---------------------------------------------------------------------------
# Singleton loader
# ---------------------------------------------------------------------------
@lru_cache
def load_settings() -> Settings:
    """Return a cached Settings instance (loads .env once)."""
    _ensure_dotenv()
    return Settings()  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Re-export for test convenience
# ---------------------------------------------------------------------------
__all__ = ["DEFAULT_OPENROUTER_MODEL", "SecretStr", "Settings", "load_settings"]
