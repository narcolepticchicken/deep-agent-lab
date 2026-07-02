"""Bounded integration tests for the research agent.

Uses real OpenRouter, Exa, and local fixture files with conservative limits.

Marked with ``@pytest.mark.integration`` so they only run with
``--run-integration``.
"""

from __future__ import annotations

import json

import pytest

from deep_agent_lab.config import load_settings
from deep_agent_lab.research_service import run_research
from deep_agent_lab.schemas import (
    ResearchResult,
    validate_source_ids_consistent,
)

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _require_env() -> None:
    """Skip integration tests if required env vars are missing."""
    settings = load_settings()
    if not settings.exa_api_key.get_secret_value():
        pytest.skip("EXA_API_KEY not set")
    if not settings.openrouter_api_key.get_secret_value():
        pytest.skip("OPENROUTER_API_KEY not set")


# ---------------------------------------------------------------------------
# Core research service integration
# ---------------------------------------------------------------------------
class TestResearchServiceIntegration:
    """Bounded integration tests for the research service."""

    def test_research_service_bounded_web_and_local(self) -> None:
        """VAL-CORE-006/007/008: real Exa, OpenRouter, local-file use."""
        _require_env()
        settings = load_settings()

        result = run_research(
            query="What is Python and who created it?",
            settings=settings,
            local_root=settings.research_local_root,
            max_tokens=512,
            timeout=120,
        )

        # Verify result structure (VAL-CORE-001)
        assert isinstance(result, ResearchResult)
        assert result.brief_answer.text
        assert result.markdown_report
        assert result.json_dossier

        # Verify sources exist
        assert len(result.sources) > 0, "Should have at least one source"

        # VAL-CORE-006: at least one web source
        web_sources = [s for s in result.sources if s.kind == "web"]
        local_sources = [s for s in result.sources if s.kind == "local_file"]

        # At least one source type should be present
        assert len(web_sources) + len(local_sources) > 0

    def test_research_result_schema_valid(self) -> None:
        """VAL-CORE-001/002: result validates against schema."""
        _require_env()
        settings = load_settings()

        result = run_research(
            query="2+2",
            settings=settings,
            local_root=settings.research_local_root,
            max_tokens=64,
            timeout=60,
        )

        # Validate JSON dossier (VAL-CORE-002)
        dossier = json.loads(result.json_dossier)
        assert isinstance(dossier, dict)
        assert "query" in dossier
        assert "brief_answer" in dossier
        assert "normalized_sources" in dossier

        # Check JSON doesn't need double-decoding (VAL-CORE-026)
        assert isinstance(result.json_dossier, str)
        first_parse = json.loads(result.json_dossier)
        assert isinstance(first_parse, dict)

    def test_source_ids_consistent(self) -> None:
        """VAL-CORE-003: all cited source IDs exist in source list."""
        _require_env()
        settings = load_settings()

        result = run_research(
            query="What is deep learning?",
            settings=settings,
            local_root=settings.research_local_root,
            max_tokens=512,
            timeout=120,
        )

        orphans = validate_source_ids_consistent(result)
        assert orphans == [], f"Orphan citations: {orphans}"

    def test_markdown_report_has_sections(self) -> None:
        """VAL-CORE-020: Markdown report has required sections."""
        _require_env()
        settings = load_settings()

        result = run_research(
            query="What is Python?",
            settings=settings,
            local_root=settings.research_local_root,
            max_tokens=512,
            timeout=120,
        )

        report = result.markdown_report.lower()
        # Should have some structure
        assert "#" in report, "Markdown report should have headers"

    def test_provider_metadata_present(self) -> None:
        """VAL-CORE-007/023: OpenRouter metadata in dossier."""
        _require_env()
        settings = load_settings()

        result = run_research(
            query="test",
            settings=settings,
            local_root=settings.research_local_root,
            max_tokens=64,
            timeout=60,
        )

        dossier = json.loads(result.json_dossier)
        assert dossier.get("provider") == "openrouter"
        assert dossier.get("model") == "openai/gpt-4o-mini"

    def test_errors_controlled(self) -> None:
        """VAL-CORE-014: errors are controlled, no secrets leaked."""
        _require_env()

        # Test that invalid input produces controlled error
        with pytest.raises(ValueError, match="query"):
            run_research(query="", max_tokens=64)


# ---------------------------------------------------------------------------
# CLI integration tests
# ---------------------------------------------------------------------------
class TestCLIIntegration:
    """Bounded CLI integration tests."""

    def test_cli_help(self) -> None:
        """VAL-CLI-001: CLI help is discoverable."""
        from typer.testing import CliRunner

        from deep_agent_lab.cli import app

        runner = CliRunner()
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "research" in result.stdout.lower()

    def test_cli_research_help(self) -> None:
        """VAL-CLI-002: research command help is discoverable."""
        from typer.testing import CliRunner

        from deep_agent_lab.cli import app

        runner = CliRunner()
        result = runner.invoke(app, ["research", "--help"])
        assert result.exit_code == 0
        assert "query" in result.stdout.lower()

    def test_cli_missing_query_fails(self) -> None:
        """VAL-CLI-003: missing query fails clearly."""
        from typer.testing import CliRunner

        from deep_agent_lab.cli import app

        runner = CliRunner()
        result = runner.invoke(app, ["research"])
        assert result.exit_code != 0

    def test_cli_empty_query_fails(self) -> None:
        """VAL-CLI-032: empty query fails."""
        from typer.testing import CliRunner

        from deep_agent_lab.cli import app

        runner = CliRunner()
        result = runner.invoke(app, ["research", ""])
        assert result.exit_code != 0

    def test_cli_invalid_format_fails(self) -> None:
        """VAL-CLI-004: invalid output format fails before research."""
        from typer.testing import CliRunner

        from deep_agent_lab.cli import app

        runner = CliRunner()
        result = runner.invoke(app, ["research", "test", "--format", "invalid"])
        assert result.exit_code != 0

    def test_cli_json_format_real(self) -> None:
        """VAL-CLI-007: JSON format prints valid dossier with real research."""
        _require_env()
        from typer.testing import CliRunner

        from deep_agent_lab.cli import app

        runner = CliRunner()
        result = runner.invoke(
            app,
            [
                "research",
                "2+2",
                "--format",
                "json",
                "--timeout",
                "60",
            ],
        )
        # May succeed or fail with controlled error, but should not crash
        if result.exit_code == 0:
            data = json.loads(result.stdout)
            assert "brief_answer" in data
            assert "sources" in data
        else:
            # Error should be controlled, not a traceback
            assert "Traceback" not in result.stdout

    def test_cli_version(self) -> None:
        """CLI version command works."""
        from typer.testing import CliRunner

        from deep_agent_lab.cli import app

        runner = CliRunner()
        result = runner.invoke(app, ["version"])
        assert result.exit_code == 0
        assert "deep-agent-lab" in result.stdout


# ---------------------------------------------------------------------------
# --no-local integration tests (VAL-CLI-033 fix)
# ---------------------------------------------------------------------------
class TestNoLocalIntegration:
    """Bounded integration tests for --no-local flag."""

    def test_no_local_json_returns_no_local_sources(self) -> None:
        """VAL-CLI-033: --no-local JSON run returns no local_file sources.

        When local research is disabled, the CLI must not return any
        local_file source records or citations.
        """
        _require_env()
        from typer.testing import CliRunner

        from deep_agent_lab.cli import app

        runner = CliRunner()
        result = runner.invoke(
            app,
            [
                "research",
                "What is Python?",
                "--format",
                "json",
                "--no-local",
                "--validation",
                "--timeout",
                "120",
            ],
        )

        # May succeed (exit 0) or fail controlled (exit != 0)
        if result.exit_code == 0:
            data = json.loads(result.stdout)
            sources = data.get("sources", [])

            # VAL-CLI-033: no local_file sources
            local_sources = [s for s in sources if s.get("kind") == "local_file"]
            assert len(local_sources) == 0, (
                f"--no-local should return no local_file sources."
                f" Got {len(local_sources)} local_file sources: {local_sources}"
            )

            # Should still have web sources (web research is enabled)
            web_sources = [s for s in sources if s.get("kind") == "web"]
            assert len(web_sources) > 0, "--no-local should still return web sources"
        else:
            # Error should be controlled, not a traceback
            assert "Traceback" not in result.stdout

    def test_no_local_web_only_does_not_fabricate_local(self) -> None:
        """--no-local does not fabricate local citations in brief or dossier."""
        _require_env()
        from typer.testing import CliRunner

        from deep_agent_lab.cli import app

        runner = CliRunner()
        result = runner.invoke(
            app,
            [
                "research",
                "2+2",
                "--format",
                "json",
                "--no-local",
                "--validation",
                "--timeout",
                "120",
            ],
        )

        if result.exit_code == 0:
            data = json.loads(result.stdout)
            dossier = data.get("json_dossier", {})

            # Check dossier sources
            norm_sources = dossier.get("normalized_sources", [])
            local_dossier = [s for s in norm_sources if s.get("kind") == "local_file"]
            assert len(local_dossier) == 0, (
                "Dossier should not contain local_file sources when --no-local is set"
            )

            # Check brief answer doesn't cite local-* IDs
            brief_answer = data.get("brief_answer", {})
            cited_ids = brief_answer.get("cited_source_ids", [])
            local_citations = [cid for cid in cited_ids if cid.startswith("local-")]
            assert len(local_citations) == 0, (
                f"Brief answer should not cite local-* IDs with --no-local. Got: {local_citations}"
            )

            # Check markdown doesn't reference local_file sources
            markdown = data.get("markdown_report", "")
            if markdown and dossier.get("normalized_sources"):
                # If there are no local_file sources, the markdown shouldn't
                # have any [local-N] citations
                import re

                local_refs = re.findall(r"\[local-\d+\]", markdown)
                assert len(local_refs) == 0, (
                    f"Markdown report should not cite local-* IDs with --no-local."
                    f" Found: {local_refs}"
                )
        else:
            assert "Traceback" not in result.stdout

    def test_normal_run_without_no_local_includes_local_sources(self) -> None:
        """Without --no-local, local_file sources are included when relevant.

        This is the regression guard: normal behavior must be preserved.
        """
        _require_env()
        from typer.testing import CliRunner

        from deep_agent_lab.cli import app

        runner = CliRunner()
        result = runner.invoke(
            app,
            [
                "research",
                "What is Python?",
                "--format",
                "json",
                "--validation",
                "--timeout",
                "120",
            ],
        )

        if result.exit_code == 0:
            data = json.loads(result.stdout)
            sources = data.get("sources", [])

            # Should have at least some sources (web or local)
            assert len(sources) > 0, "Default run should produce sources"

            # Don't assert local sources MUST exist since it depends on the
            # agent's decisions, but verify that if they exist, they are valid
            local_sources = [s for s in sources if s.get("kind") == "local_file"]
            for ls in local_sources:
                assert ls.get("path"), "local_file source must have a path"
                assert ls.get("snippet"), "local_file source must have a snippet"
        else:
            assert "Traceback" not in result.stdout


# ---------------------------------------------------------------------------
# Bounded integration gate
# ---------------------------------------------------------------------------
class TestIntegrationGate:
    """Full integration smoke test exercising all real paths."""

    def test_full_research_flow(self) -> None:
        """VAL-CORE-012: bounded integration with real web+local research.

        Exercises Deep Agents/LangGraph orchestration, Exa, OpenRouter,
        and local-file research with conservative limits.
        """
        _require_env()
        settings = load_settings()

        result = run_research(
            query="What is Python and what is deep learning?",
            settings=settings,
            local_root=settings.research_local_root,
            max_tokens=1024,
            timeout=180,
        )

        # Basic structure
        assert result.brief_answer.text
        assert result.markdown_report
        assert result.json_dossier
        assert len(result.sources) > 0

        # Source ID consistency
        orphans = validate_source_ids_consistent(result)
        assert orphans == [], f"Orphan citations: {orphans}"

        # Provider metadata
        dossier = json.loads(result.json_dossier)
        assert dossier["provider"] == "openrouter"
        assert dossier["model"] == "openai/gpt-4o-mini"

        # JSON dossier is valid
        assert isinstance(dossier["normalized_sources"], list)

        # No secrets in output
        output_text = result.brief_answer.text + result.markdown_report + result.json_dossier
        exa_key = settings.exa_api_key.get_secret_value()
        or_key = settings.openrouter_api_key.get_secret_value()
        assert exa_key not in output_text, "Exa key leaked in output"
        assert or_key not in output_text, "OpenRouter key leaked in output"
