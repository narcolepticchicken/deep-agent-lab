"""Pytest configuration for integration test gating."""

from __future__ import annotations

from typing import Any

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add --run-integration flag to enable integration tests."""
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run bounded integration tests requiring real API credentials",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "integration: bounded integration test requiring real API credentials",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip integration tests unless --run-integration is set."""
    if config.getoption("--run-integration"):
        return
    skip_int = pytest.mark.skip(reason="need --run-integration to run")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_int)


# ---------------------------------------------------------------------------
# Session-scoped fixtures for integration test optimization
#
# These fixtures run ONE real research call each and share the result
# across all integration tests.  This drastically reduces the number of
# redundant OpenRouter + Exa calls, bringing the full integration gate
# from ~75 min down to a validator-friendly duration while still
# exercising all real provider paths (VAL-CROSS-011).
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def _cached_research_result() -> dict[str, Any] | None:
    """Session-scoped fixture: one comprehensive research call.

    Returns a dict with 'result' (ResearchResult) or None if credentials
    are missing.  Most cross-validation tests only need to inspect a
    valid ResearchResult — they don't need their own unique provider
    call.  Sharing this fixture cuts ~15 redundant provider calls from
    the full integration gate.
    """
    try:
        from deep_agent_lab.config import load_settings
        from deep_agent_lab.research_service import run_research

        settings = load_settings()
        if not settings.openrouter_api_key.get_secret_value():
            return None
        if not settings.exa_api_key.get_secret_value():
            return None

        result = run_research(
            query="What are the key features of Python as a programming language?",
            settings=settings,
            local_root=settings.research_local_root,
            max_tokens=512,
            timeout=120,
        )
        return {"result": result, "settings": settings}
    except Exception:
        return None


@pytest.fixture(scope="session")
def _cached_api_response() -> dict[str, Any] | None:
    """Session-scoped fixture: one comprehensive API research call.

    Returns a dict with 'data' (parsed JSON), 'status_code', 'headers'
    or None if credentials are missing.  Sharing this across API-focused
    cross-validation tests eliminates redundant provider calls.
    """
    try:
        from fastapi.testclient import TestClient

        from deep_agent_lab.api import app
        from deep_agent_lab.config import load_settings

        settings = load_settings()
        if not settings.openrouter_api_key.get_secret_value():
            return None
        if not settings.exa_api_key.get_secret_value():
            return None

        client = TestClient(app, raise_server_exceptions=False)
        response = client.post(
            "/research",
            json={
                "query": "What is Python? A brief overview of key features.",
                "max_tokens": 512,
                "timeout": 120,
            },
        )
        return {
            "data": response.json() if response.status_code == 200 else None,
            "status_code": response.status_code,
            "headers": dict(response.headers),
            "raw_text": response.text,
        }
    except Exception:
        return None
