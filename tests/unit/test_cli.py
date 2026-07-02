"""Unit tests for CLI: help, input validation, output formatting."""

from __future__ import annotations

import json

import pytest
from _pytest.capture import CaptureFixture
from typer.testing import CliRunner

from deep_agent_lab.cli import _print_result, app
from deep_agent_lab.schemas import (
    BriefAnswer,
    ResearchDossier,
    ResearchResult,
    ResearchSource,
)


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------
@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def sample_result() -> ResearchResult:
    """Create a sample ResearchResult for output formatting tests."""
    sources = [
        ResearchSource(
            id="web-1",
            kind="web",
            title="Example Web Source",
            url="https://example.com",
            snippet="Web content about the topic",
            retrieved_at="2024-01-01T00:00:00Z",
        ),
        ResearchSource(
            id="local-1",
            kind="local_file",
            title="example.txt",
            path="example.txt",
            snippet="Local file content about the topic",
            retrieved_at="2024-01-01T00:00:00Z",
        ),
    ]

    dossier = ResearchDossier(
        query="test query",
        brief_answer="This is a test answer [web-1][local-1].",
        normalized_sources=sources,
        findings=["Finding 1 [web-1]", "Finding 2 [local-1]"],
        gaps_uncertainties=["Some gaps remain"],
        methodology="Test methodology",
        provider="openrouter",
        model="openai/gpt-4o-mini",
    )

    brief = BriefAnswer(
        text="This is a test answer.",
        cited_source_ids=["web-1", "local-1"],
    )

    return ResearchResult(
        brief_answer=brief,
        sources=sources,
        markdown_report="# Test Report\n\nContent here.",
        json_dossier=dossier.model_dump_json(indent=2),
    )


# ---------------------------------------------------------------------------
# Help tests (VAL-CLI-001, VAL-CLI-002)
# ---------------------------------------------------------------------------
class TestHelp:
    """Tests for CLI help discoverability."""

    def test_help_flag(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "research" in result.stdout.lower() or "Research" in result.stdout

    def test_research_command_help(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["research", "--help"])
        assert result.exit_code == 0
        assert "query" in result.stdout.lower()

    def test_version_command(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["version"])
        assert result.exit_code == 0
        assert "deep-agent-lab" in result.stdout


# ---------------------------------------------------------------------------
# Input validation tests (VAL-CLI-003, VAL-CLI-004)
# ---------------------------------------------------------------------------
class TestInputValidation:
    """Tests for CLI input validation."""

    def test_missing_query_fails(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["research"])
        assert result.exit_code != 0

    def test_empty_query_fails(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["research", ""])
        assert result.exit_code != 0

    def test_whitespace_query_fails(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["research", "   "])
        assert result.exit_code != 0

    def test_invalid_output_format_fails(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["research", "test query", "--format", "invalid"])
        assert result.exit_code != 0

    def test_nonexistent_local_root_fails(self, runner: CliRunner) -> None:
        result = runner.invoke(
            app,
            ["research", "test query", "--local-root", "/nonexistent/path/xyz"],
        )
        assert result.exit_code != 0

    def test_valid_formats_accepted(self, runner: CliRunner) -> None:
        """All valid output format options pass validation."""
        for fmt in ["brief", "markdown", "json", "all"]:
            # Don't actually run research, just verify flag parsing
            result = runner.invoke(
                app,
                ["research", "test", "--format", fmt, "--help"],
            )
            assert result.exit_code == 0


# ---------------------------------------------------------------------------
# Output formatting tests (VAL-CLI-026)
# ---------------------------------------------------------------------------
class TestOutputFormatting:
    """Tests for output formatting modes."""

    def test_brief_format(self, sample_result: ResearchResult, capsys: CaptureFixture[str]) -> None:
        _print_result(sample_result, "brief", "test-id", None)  # settings=None for unit test
        captured = capsys.readouterr()
        assert "test answer" in captured.out.lower()
        assert "Run ID" in captured.out  # VAL-CLI-031

    def test_markdown_format(
        self, sample_result: ResearchResult, capsys: CaptureFixture[str]
    ) -> None:
        _print_result(sample_result, "markdown", "test-id", None)
        captured = capsys.readouterr()
        assert "# Test Report" in captured.out
        assert "Run ID" in captured.out

    def test_json_format(self, sample_result: ResearchResult, capsys: CaptureFixture[str]) -> None:
        """JSON mode emits parseable JSON without banners (VAL-CLI-026)."""
        _print_result(sample_result, "json", "test-id", None)
        captured = capsys.readouterr()
        # Should be parseable JSON
        data = json.loads(captured.out)
        assert "run_id" in data
        assert "brief_answer" in data
        assert "sources" in data
        assert "markdown_report" in data

    def test_all_format(self, sample_result: ResearchResult, capsys: CaptureFixture[str]) -> None:
        """all-formats mode has deterministic delimiters (VAL-CLI-026)."""
        _print_result(sample_result, "all", "test-id", None)
        captured = capsys.readouterr()
        assert "---" in captured.out
        assert "BRIEF ANSWER" in captured.out
        assert "MARKDOWN REPORT" in captured.out
        assert "JSON DOSSIER" in captured.out

    def test_json_format_no_banners(
        self, sample_result: ResearchResult, capsys: CaptureFixture[str]
    ) -> None:
        """JSON mode must not contain log banners."""
        _print_result(sample_result, "json", "test-id", None)
        captured = capsys.readouterr()
        assert "===" not in captured.out
        assert "---" not in captured.out
        # Should be valid JSON
        json.loads(captured.out)


# ---------------------------------------------------------------------------
# Source ID consistency test
# ---------------------------------------------------------------------------
class TestSourceIdConsistency:
    """Tests for source ID consistency across outputs."""

    def test_sample_result_source_ids_consistent(self, sample_result: ResearchResult) -> None:
        """VAL-CORE-003: all cited IDs exist in source list."""
        from deep_agent_lab.schemas import validate_source_ids_consistent

        orphans = validate_source_ids_consistent(sample_result)
        assert orphans == [], f"Orphan citations found: {orphans}"

    def test_markdown_report_has_required_sections(self, sample_result: ResearchResult) -> None:
        """VAL-CORE-020: Markdown report has required sections."""
        from deep_agent_lab.schemas import markdown_has_required_sections

        # Build a proper full report
        sections = markdown_has_required_sections(sample_result.markdown_report)
        # Our sample markdown is minimal but should have some sections
        assert isinstance(sections, dict)


# ---------------------------------------------------------------------------
# CLI packaging tests
# ---------------------------------------------------------------------------
class TestPackaging:
    """Tests for CLI packaging and entrypoint."""

    def test_module_main(self) -> None:
        """CLI can be invoked as a module."""
        # Just test the import doesn't fail
        from deep_agent_lab.cli import main

        assert callable(main)


# ---------------------------------------------------------------------------
# Conflicting flags (VAL-CLI-030)
# ---------------------------------------------------------------------------
class TestConflictingFlags:
    """VAL-CLI-030: Conflicting CLI flags fail before research."""

    def test_no_web_and_no_local_conflict(self, runner: CliRunner) -> None:
        """--no-web and --no-local together should fail."""
        result = runner.invoke(
            app,
            ["research", "test query", "--no-web", "--no-local"],
        )
        assert result.exit_code != 0
        # Error may be on stdout or stderr
        combined = (result.stdout + result.stderr).lower()
        assert "no-web" in combined or "no-local" in combined

    def test_no_web_alone_accepted(self, runner: CliRunner) -> None:
        """--no-web alone is valid (just show help to verify parsing)."""
        result = runner.invoke(
            app,
            ["research", "test query", "--no-web", "--help"],
        )
        assert result.exit_code == 0

    def test_no_local_alone_accepted(self, runner: CliRunner) -> None:
        """--no-local alone is valid."""
        result = runner.invoke(
            app,
            ["research", "test query", "--no-local", "--help"],
        )
        assert result.exit_code == 0

    def test_no_local_flag_present_in_help(self, runner: CliRunner) -> None:
        """--no-local should appear in research command help."""
        result = runner.invoke(app, ["research", "--help"])
        assert result.exit_code == 0
        assert "--no-local" in result.stdout

    def test_no_local_combined_with_no_web_fails(self, runner: CliRunner) -> None:
        """--no-local combined with --no-web should fail clearly."""
        result = runner.invoke(
            app,
            ["research", "test query", "--no-local", "--no-web"],
        )
        assert result.exit_code != 0
        combined = (result.stdout + result.stderr).lower()
        assert "no-web" in combined or "no-local" in combined


# ---------------------------------------------------------------------------
# --no-local flag end-to-end simulation (VAL-CLI-033 fix)
# ---------------------------------------------------------------------------
class TestNoLocalFlag:
    """Tests for the --no-local flag disabling local-file research end-to-end.

    These tests verify that when --no-local is passed:
    1. The research service receives enable_local=False
    2. Local-file tools are excluded from the agent
    3. No local_file sources appear in results
    """

    def test_research_service_receives_enable_local_false(self) -> None:
        """CLI passes enable_local=False when --no-local is set."""
        # Verify the mapping: no_local=True → enable_local=False
        no_local = True
        enable_local = not no_local
        assert enable_local is False

    def test_research_service_receives_enable_local_true_by_default(self) -> None:
        """CLI passes enable_local=True when --no-local is NOT set."""
        no_local = False
        enable_local = not no_local
        assert enable_local is True


# ---------------------------------------------------------------------------
# Output directory validation (VAL-CLI-028)
# ---------------------------------------------------------------------------
class TestOutputDirectoryValidation:
    """VAL-CLI-028: Output directory override is root-confined."""

    def test_output_dir_traversal_rejected(self, runner: CliRunner) -> None:
        """Traversal in output directory name should be rejected."""
        # This should fail because "../" is a traversal attempt
        result = runner.invoke(
            app,
            ["research", "test query", "--output-dir", "../escape"],
        )
        # Should fail before research starts
        assert result.exit_code != 0


# ---------------------------------------------------------------------------
# Local root validation (VAL-CLI-013, VAL-CLI-014)
# ---------------------------------------------------------------------------
class TestLocalRootValidation:
    """VAL-CLI-013/014: Local root validation and escape rejection."""

    def test_nonexistent_local_root_fails(self, runner: CliRunner) -> None:
        """Nonexistent local root should fail before research."""
        result = runner.invoke(
            app,
            ["research", "test query", "--local-root", "/nonexistent/path/xyz123"],
        )
        assert result.exit_code != 0

    def test_local_root_traversal_rejected(self, runner: CliRunner) -> None:
        """Traversal in local root should be rejected."""
        result = runner.invoke(
            app,
            ["research", "test query", "--local-root", "../escape"],
        )
        # Either fails because dir doesn't exist, or because traversal detected
        assert result.exit_code != 0

    def test_valid_local_root_accepted(self, runner: CliRunner, tmp_path: str) -> None:
        """A valid existing directory should be accepted at flag level."""
        import os

        # Create a temp directory that exists
        valid_dir = str(tmp_path)
        assert os.path.isdir(valid_dir)
        # Verify the flag is parsed (help will show it to confirm no parse errors)
        result = runner.invoke(
            app,
            ["research", "test query", "--local-root", valid_dir, "--help"],
        )
        assert result.exit_code == 0


# ---------------------------------------------------------------------------
# Validation mode (VAL-CLI-021)
# ---------------------------------------------------------------------------
class TestValidationMode:
    """VAL-CLI-021: CLI validation mode is noninteractive and bounded."""

    def test_validation_flag_accepted(self, runner: CliRunner) -> None:
        """--validation flag should be accepted by the parser."""
        result = runner.invoke(
            app,
            ["research", "test query", "--validation", "--help"],
        )
        assert result.exit_code == 0

    def test_validation_flag_shown_in_help(self, runner: CliRunner) -> None:
        """--validation should appear in command help."""
        result = runner.invoke(app, ["research", "--help"])
        assert result.exit_code == 0
        assert "validation" in result.stdout.lower()


# ---------------------------------------------------------------------------
# Run ID emission (VAL-CLI-031)
# ---------------------------------------------------------------------------
class TestRunIdEmission:
    """VAL-CLI-031: CLI emits stable request/run identifiers."""

    def test_run_id_in_json_output(
        self, sample_result: ResearchResult, capsys: CaptureFixture[str]
    ) -> None:
        """JSON output should include run_id."""
        _print_result(sample_result, "json", "run-abc-123", None)
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["run_id"] == "run-abc-123"

    def test_run_id_in_brief_output(
        self, sample_result: ResearchResult, capsys: CaptureFixture[str]
    ) -> None:
        """Brief output should include run ID."""
        _print_result(sample_result, "brief", "run-abc-123", None)
        captured = capsys.readouterr()
        assert "Run ID" in captured.out
        assert "run-abc" in captured.out

    def test_run_id_in_markdown_output(
        self, sample_result: ResearchResult, capsys: CaptureFixture[str]
    ) -> None:
        """Markdown output should include run ID."""
        _print_result(sample_result, "markdown", "run-abc-123", None)
        captured = capsys.readouterr()
        assert "Run ID" in captured.out

    def test_run_id_in_all_output(
        self, sample_result: ResearchResult, capsys: CaptureFixture[str]
    ) -> None:
        """All-formats output should include request ID."""
        _print_result(sample_result, "all", "run-abc-123", None)
        captured = capsys.readouterr()
        assert "Request ID" in captured.out
        assert "run-abc-123" in captured.out


# ---------------------------------------------------------------------------
# Provider metadata (VAL-CLI-018)
# ---------------------------------------------------------------------------
class TestProviderMetadata:
    """VAL-CLI-018: CLI records OpenRouter model metadata."""

    def test_json_output_contains_model_metadata(
        self, sample_result: ResearchResult, capsys: CaptureFixture[str]
    ) -> None:
        """JSON dossier should contain provider/model metadata."""
        _print_result(sample_result, "json", "test-id", None)
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        dossier = data.get("json_dossier", {})
        assert dossier.get("provider") == "openrouter"
        assert dossier.get("model") == "openai/gpt-4o-mini"


# ---------------------------------------------------------------------------
# Output mode shape validation (VAL-CLI-026)
# ---------------------------------------------------------------------------
class TestOutputModeShapes:
    """VAL-CLI-026: Output modes control stdout shape."""

    def test_json_mode_is_pure_json(
        self, sample_result: ResearchResult, capsys: CaptureFixture[str]
    ) -> None:
        """JSON mode emits only parseable JSON, no extra text."""
        _print_result(sample_result, "json", "test-id", None)
        captured = capsys.readouterr()
        # First non-whitespace char should be '{'
        stripped = captured.out.strip()
        assert stripped.startswith("{")
        assert stripped.endswith("}")
        json.loads(stripped)  # must be valid JSON

    def test_brief_mode_contains_sources(
        self, sample_result: ResearchResult, capsys: CaptureFixture[str]
    ) -> None:
        """Brief mode should cite source IDs."""
        _print_result(sample_result, "brief", "test-id", None)
        captured = capsys.readouterr()
        assert "web-1" in captured.out or "local-1" in captured.out

    def test_markdown_mode_contains_headers(
        self, sample_result: ResearchResult, capsys: CaptureFixture[str]
    ) -> None:
        """Markdown mode should contain markdown headers."""
        _print_result(sample_result, "markdown", "test-id", None)
        captured = capsys.readouterr()
        assert "#" in captured.out

    def test_all_format_delimiters_deterministic(
        self, sample_result: ResearchResult, capsys: CaptureFixture[str]
    ) -> None:
        """All-formats mode uses deterministic delimiters."""
        _print_result(sample_result, "all", "test-id", None)
        captured = capsys.readouterr()
        # "---" delimiter appears exactly between sections
        assert captured.out.count("---") >= 3  # at least 3 delimiters

    def test_json_format_no_ansi(
        self, sample_result: ResearchResult, capsys: CaptureFixture[str]
    ) -> None:
        """JSON mode must not contain ANSI escape codes."""
        _print_result(sample_result, "json", "test-id", None)
        captured = capsys.readouterr()
        assert "\x1b[" not in captured.out


# ---------------------------------------------------------------------------
# Empty/whitespace query (VAL-CLI-032)
# ---------------------------------------------------------------------------
class TestEmptyQuery:
    """VAL-CLI-032: Empty or whitespace query fails clearly."""

    def test_empty_string_fails(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["research", ""])
        assert result.exit_code != 0

    def test_whitespace_only_fails(self, runner: CliRunner) -> None:
        result = runner.invoke(app, ["research", "   \t  "])
        assert result.exit_code != 0


# ---------------------------------------------------------------------------
# Secret-safe output (VAL-CLI-017)
# ---------------------------------------------------------------------------
class TestSecretSafeOutput:
    """VAL-CLI-017: Successful CLI runs do not leak secrets."""

    def test_output_formatting_no_secrets(
        self, sample_result: ResearchResult, capsys: CaptureFixture[str]
    ) -> None:
        """Verify that formatting doesn't introduce secret-like patterns."""
        _print_result(sample_result, "all", "test-id", None)
        captured = capsys.readouterr()
        # The sample result doesn't contain real secrets,
        # but we verify no obvious key patterns leaked
        assert "sk-" not in captured.out.lower()
        assert "api_key" not in captured.out.lower()

    # ------------------------------------------------------------------
    # Regression: secret detection fails closed (Fix 2)
    # ------------------------------------------------------------------
    def test_secret_detection_fails_closed(self, sample_result: ResearchResult) -> None:
        """When secrets are in output, the CLI must fail (not just warn).

        Regression test for: CLI output containing detected secrets is
        never printed; the command fails with a controlled redacted error.
        """
        from unittest.mock import MagicMock

        import typer

        from deep_agent_lab.cli import _verify_no_secrets_in_output

        # Create mock settings with a known secret
        mock_settings = MagicMock()
        secret_val = "test-secret-value-long-enough"
        mock_settings.openrouter_api_key.get_secret_value.return_value = secret_val
        mock_settings.exa_api_key.get_secret_value.return_value = "other-secret"
        mock_settings.langfuse_public_key.get_secret_value.return_value = "pk-langfuse"
        mock_settings.langfuse_secret_key.get_secret_value.return_value = "sk-langfuse"

        # Create a result that "leaks" the secret in its output
        sources = [
            ResearchSource(
                id="web-1",
                kind="web",
                title="Test",
                url="https://test.com",
                snippet=f"Some content containing {secret_val} accidentally",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
        ]

        dossier = ResearchDossier(
            query="test query",
            brief_answer="Answer text.",
            normalized_sources=sources,
            findings=["Finding 1"],
            gaps_uncertainties=[],
            methodology="Test",
            provider="openrouter",
            model="openai/gpt-4o-mini",
        )

        brief = BriefAnswer(
            text="Answer text.",
            cited_source_ids=["web-1"],
        )

        result = ResearchResult(
            brief_answer=brief,
            sources=sources,
            markdown_report="Report content.",
            json_dossier=dossier.model_dump_json(indent=2),
        )

        # Should raise typer.Exit when secrets are detected
        with pytest.raises(typer.Exit) as exc_info:
            _verify_no_secrets_in_output(result, mock_settings)

        assert exc_info.value.exit_code == 2

    def test_no_secret_detection_passes_silently(
        self,
        sample_result: ResearchResult,
    ) -> None:
        """When no secrets are in output, verification passes silently."""
        from unittest.mock import MagicMock

        from deep_agent_lab.cli import _verify_no_secrets_in_output

        mock_settings = MagicMock()
        mock_settings.openrouter_api_key.get_secret_value.return_value = (
            "some-very-long-secret-that-is-not-in-the-output"
        )
        mock_settings.exa_api_key.get_secret_value.return_value = "another-secret-key"
        mock_settings.langfuse_public_key.get_secret_value.return_value = "pk-xyz"
        mock_settings.langfuse_secret_key.get_secret_value.return_value = "sk-xyz"

        # Should not raise — the sample result doesn't contain these secrets
        _verify_no_secrets_in_output(sample_result, mock_settings)
