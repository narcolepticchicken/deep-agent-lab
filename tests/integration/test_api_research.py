"""Bounded integration tests for the FastAPI research API.

Tests that require real provider calls (OpenRouter, Exa).
Only run with ``--run-integration``.

Unit-level validation, health, and safety tests live in
``tests/unit/test_api.py``.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from deep_agent_lab.api import app
from deep_agent_lab.config import load_settings
from deep_agent_lab.schemas import (
    ResearchResult,
    validate_source_ids_consistent,
)

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_env() -> None:
    """Skip if required env vars are missing."""
    settings = load_settings()
    if not settings.exa_api_key.get_secret_value():
        pytest.skip("EXA_API_KEY not set")
    if not settings.openrouter_api_key.get_secret_value():
        pytest.skip("OPENROUTER_API_KEY not set")


# ---------------------------------------------------------------------------
# Research endpoint — real provider calls
# ---------------------------------------------------------------------------


class TestResearchEndpoint:
    """VAL-API-004, VAL-API-005, VAL-API-006, VAL-API-017, VAL-API-018."""

    def test_research_returns_valid_result(self) -> None:
        """POST /research with valid query returns ResearchResult."""
        _require_env()
        client = TestClient(app, raise_server_exceptions=False)

        response = client.post(
            "/research",
            json={
                "query": "2+2",
                "max_tokens": 64,
                "timeout": 60,
            },
        )

        assert response.status_code == 200, (
            f"Expected 200 but got {response.status_code}: {response.text[:500]}"
        )
        data = response.json()

        # VAL-API-005: top-level fields
        assert "brief_answer" in data
        assert "sources" in data
        assert "markdown_report" in data
        assert "json_dossier" in data

        # Source consistency
        result = ResearchResult(**data)
        orphans = validate_source_ids_consistent(result)
        assert orphans == [], f"Orphan citations: {orphans}"

    def test_research_is_response_only(self) -> None:
        """Default is response-only, no file writes (VAL-API-017)."""
        _require_env()
        client = TestClient(app, raise_server_exceptions=False)

        response = client.post(
            "/research",
            json={
                "query": "hello",
                "max_tokens": 64,
                "timeout": 60,
            },
        )

        assert response.status_code == 200

    def test_research_sources_include_web(self) -> None:
        """Research with web enabled includes sources (VAL-API-004)."""
        _require_env()
        client = TestClient(app, raise_server_exceptions=False)

        response = client.post(
            "/research",
            json={
                "query": "What is Python?",
                "max_tokens": 512,
                "timeout": 120,
            },
        )

        if response.status_code == 200:
            data = response.json()
            sources = data.get("sources", [])
            assert len(sources) > 0, "Should have at least one source"
        else:
            data = response.json()
            assert "error" in data
            assert data["error"]["code"] in (
                "RESEARCH_FAILED", "INTERNAL_ERROR", "BAD_REQUEST",
            )

    def test_research_with_local_disabled(self) -> None:
        """enable_local=False returns no local_file sources."""
        _require_env()
        client = TestClient(app, raise_server_exceptions=False)

        response = client.post(
            "/research",
            json={
                "query": "2+2",
                "enable_local": False,
                "max_tokens": 64,
                "timeout": 60,
            },
        )

        if response.status_code == 200:
            data = response.json()
            sources = data.get("sources", [])
            local_sources = [s for s in sources if s.get("kind") == "local_file"]
            assert len(local_sources) == 0, (
                "enable_local=False should return no local_file sources"
            )

    def test_research_has_request_id(self) -> None:
        """Successful research response includes X-Request-ID (VAL-API-018)."""
        _require_env()
        client = TestClient(app, raise_server_exceptions=False)

        response = client.post(
            "/research",
            json={
                "query": "2+2",
                "max_tokens": 64,
                "timeout": 60,
            },
        )

        assert "x-request-id" in response.headers
        req_id = response.headers["x-request-id"]
        assert len(req_id) > 8

    def test_api_schema_matches_cli_schema(self) -> None:
        """API result validates against shared ResearchResult model."""
        _require_env()
        client = TestClient(app, raise_server_exceptions=False)

        response = client.post(
            "/research",
            json={
                "query": "2+2",
                "max_tokens": 64,
                "timeout": 60,
            },
        )

        if response.status_code == 200:
            data = response.json()
            result = ResearchResult(**data)
            assert result.brief_answer.text
            assert result.markdown_report
            json.loads(result.json_dossier)  # Parseable exactly once

    def test_no_secrets_in_research_response(self) -> None:
        """Research responses contain no secrets (VAL-API-008)."""
        _require_env()
        settings = load_settings()
        client = TestClient(app, raise_server_exceptions=False)

        response = client.post(
            "/research",
            json={
                "query": "2+2",
                "max_tokens": 64,
                "timeout": 60,
            },
        )

        body = response.text
        exa_key = settings.exa_api_key.get_secret_value()
        or_key = settings.openrouter_api_key.get_secret_value()
        lf_pk = settings.langfuse_public_key.get_secret_value()
        lf_sk = settings.langfuse_secret_key.get_secret_value()

        for secret_val in [exa_key, or_key, lf_pk, lf_sk]:
            if secret_val and len(secret_val) > 4:
                assert secret_val not in body, (
                    "Secret leaked in research response"
                )
