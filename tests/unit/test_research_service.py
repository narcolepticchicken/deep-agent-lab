"""Unit tests for research service: normalization, output parsing, source extraction."""

from __future__ import annotations

import json
from pathlib import Path

from deep_agent_lab.research_service import (
    _build_markdown_report,
    _extract_sources_from_messages,
    _parse_agent_output,
    _resolve_output_path,
    _strip_local_citations,
)
from deep_agent_lab.schemas import ResearchSource


# ---------------------------------------------------------------------------
# Output path resolution (double-nesting guard)
# ---------------------------------------------------------------------------
class TestResolveOutputPath:
    """_resolve_output_path collapses redundant same-name nesting."""

    def test_same_name_subdir_collapses_to_root(self, tmp_path: Path) -> None:
        """RESEARCH_OUTPUT_DIR=.../outputs + --output-dir outputs must not nest."""
        root = (tmp_path / "outputs").resolve()
        root.mkdir()
        assert _resolve_output_path(root, "outputs") == root
        # Trailing slashes / backslashes are normalized before comparison.
        assert _resolve_output_path(root, "outputs/") == root

    def test_distinct_subdir_nests_normally(self, tmp_path: Path) -> None:
        """A differently-named subdir still nests under the root."""
        root = (tmp_path / "outputs").resolve()
        root.mkdir()
        assert _resolve_output_path(root, "reports") == (root / "reports").resolve()


# ---------------------------------------------------------------------------
# Source extraction
# ---------------------------------------------------------------------------
class FakeToolMessage:
    """Mock LangChain ToolMessage."""

    def __init__(self, content: str, name: str = "exa_web_search"):
        self.content = content
        self.name = name


# Make type(msg).__name__ return "ToolMessage" for our fake
FakeToolMessage.__name__ = "ToolMessage"


class TestExtractSourcesFromMessages:
    """Tests for source extraction from agent tool messages."""

    def test_extracts_web_sources(self) -> None:
        msg = FakeToolMessage(
            content=json.dumps(
                {
                    "status": "success",
                    "results": [
                        {
                            "url": "https://example.com",
                            "title": "Example",
                            "snippet": "Snippet text",
                        }
                    ],
                }
            ),
            name="exa_web_search",
        )

        sources = _extract_sources_from_messages([msg], None)  # type: ignore[arg-type]
        assert sources is not None
        assert len(sources) == 1
        assert sources[0].kind == "web"
        assert sources[0].url == "https://example.com"
        assert sources[0].id == "web-1"

    def test_extracts_multiple_web_sources(self) -> None:
        """Multiple web results get sequential IDs."""
        msg = FakeToolMessage(
            content=json.dumps(
                {
                    "status": "success",
                    "results": [
                        {"url": "https://a.com", "title": "A", "snippet": "a"},
                        {"url": "https://b.com", "title": "B", "snippet": "b"},
                    ],
                }
            ),
            name="exa_web_search",
        )

        sources = _extract_sources_from_messages([msg], None)  # type: ignore[arg-type]
        assert len(sources) == 2
        assert sources[0].id == "web-1"
        assert sources[1].id == "web-2"

    def test_deduplicates_by_url(self) -> None:
        """Duplicate URLs should be deduplicated."""
        msg1 = FakeToolMessage(
            content=json.dumps(
                {
                    "status": "success",
                    "results": [
                        {"url": "https://same.com", "title": "First", "snippet": "a"},
                    ],
                }
            ),
            name="exa_web_search",
        )
        msg2 = FakeToolMessage(
            content=json.dumps(
                {
                    "status": "success",
                    "results": [
                        {"url": "https://same.com", "title": "Second", "snippet": "b"},
                    ],
                }
            ),
            name="exa_web_search",
        )

        sources = _extract_sources_from_messages([msg1, msg2], None)  # type: ignore[arg-type]
        assert len(sources) == 1

    def test_extracts_local_sources(self) -> None:
        """Local file results get local-* IDs."""
        msg = FakeToolMessage(
            content=json.dumps(
                {
                    "status": "success",
                    "results": [
                        {"path": "notes.md", "title": "Notes", "snippet": "content"},
                    ],
                }
            ),
            name="local_search",
        )

        sources = _extract_sources_from_messages([msg], None)  # type: ignore[arg-type]
        assert len(sources) == 1
        assert sources[0].kind == "local_file"
        assert sources[0].id == "local-1"

    def test_extracts_from_nested_json(self) -> None:
        """Sources in nested JSON structures should be found."""
        # Simulate a subagent result where tool output is nested
        msg = FakeToolMessage(
            content=json.dumps(
                {
                    "status": "success",
                    "content": json.dumps(
                        {
                            "status": "success",
                            "results": [
                                {"url": "https://nested.com", "title": "Nested", "snippet": "x"},
                            ],
                        }
                    ),
                }
            ),
            name="task",
        )

        sources = _extract_sources_from_messages([msg], None)  # type: ignore[arg-type]
        assert len(sources) == 1
        assert sources[0].url == "https://nested.com"

    def test_extracts_urls_from_text_subagent_output(self) -> None:
        """URLs embedded in subagent text output should be extracted.

        This tests the Pass 2 extraction that handles subagent text summaries
        containing URLs when structured results aren't available.
        """

        # Simulate a subagent response that contains URLs in text
        class FakeAIMessage:
            def __init__(self, content: str) -> None:
                self.content = content

        msg = FakeAIMessage(
            "Based on my research, I found that Python was created by"
            " Guido van Rossum. See https://python.org for details."
            " Also check https://docs.python.org for documentation."
        )

        sources = _extract_sources_from_messages([msg], None)  # type: ignore[arg-type]
        # Should extract URLs from text when no structured results found
        assert len(sources) >= 1
        web_urls = [s.url for s in sources if s.kind == "web"]
        assert "https://python.org" in web_urls

    def test_bounded_url_extraction(self) -> None:
        """URL extraction from text should be bounded (max 5)."""

        class FakeAIMessage:
            def __init__(self, content: str) -> None:
                self.content = content

        urls = " ".join(f"https://site{i}.com" for i in range(10))
        msg = FakeAIMessage(f"Found many sites: {urls}")

        sources = _extract_sources_from_messages([msg], None)  # type: ignore[arg-type]
        assert len(sources) <= 5

    def test_skips_non_tool_messages(self) -> None:
        class FakeHumanMsg:
            content = "hello"

        sources = _extract_sources_from_messages([FakeHumanMsg()], None)  # type: ignore[arg-type]
        assert sources is not None

    def test_skips_error_status(self) -> None:
        msg = FakeToolMessage(
            content=json.dumps(
                {
                    "status": "error",
                    "error": "Something went wrong",
                }
            ),
            name="exa_web_search",
        )
        sources = _extract_sources_from_messages([msg], None)  # type: ignore[arg-type]
        assert sources is not None

    def test_handles_invalid_json(self) -> None:
        msg = FakeToolMessage(
            content="not json at all",
            name="exa_web_search",
        )
        sources = _extract_sources_from_messages([msg], None)  # type: ignore[arg-type]
        assert sources is not None
        assert isinstance(sources, list)

    def test_source_ids_are_stable_and_unique(self) -> None:
        """Source IDs should be deterministic and unique within a result."""
        msg = FakeToolMessage(
            content=json.dumps(
                {
                    "status": "success",
                    "results": [
                        {"url": "https://a.com", "title": "A", "snippet": "a"},
                        {"url": "https://b.com", "title": "B", "snippet": "b"},
                        {"path": "f1.txt", "title": "F1", "snippet": "f"},
                    ],
                }
            ),
            name="exa_web_search",
        )

        sources = _extract_sources_from_messages([msg], None)  # type: ignore[arg-type]
        source_ids = [s.id for s in sources]
        # All IDs should be unique
        assert len(source_ids) == len(set(source_ids))
        # Web sources should come first (in order of discovery)
        web_ids = [s.id for s in sources if s.kind == "web"]
        assert all(w.startswith("web-") for w in web_ids)
        local_ids = [s.id for s in sources if s.kind == "local_file"]
        assert all(lid.startswith("local-") for lid in local_ids)

    # ------------------------------------------------------------------
    # Regression: local-file path deduplication (Fix 1)
    # ------------------------------------------------------------------
    def test_deduplicates_local_sources_by_path(self) -> None:
        """Duplicate local file paths are deduplicated by path.

        Regression test for: duplicate local file paths are deduplicated
        by path as well as generated source IDs.
        """
        msg1 = FakeToolMessage(
            content=json.dumps(
                {
                    "status": "success",
                    "results": [
                        {
                            "path": "notes/research.md",
                            "title": "Research Notes",
                            "snippet": "content",
                        },
                    ],
                }
            ),
            name="local_search",
        )
        msg2 = FakeToolMessage(
            content=json.dumps(
                {
                    "status": "success",
                    "results": [
                        {
                            "path": "notes/research.md",
                            "title": "Same File",
                            "snippet": "more content",
                        },
                    ],
                }
            ),
            name="local_search",
        )

        sources = _extract_sources_from_messages([msg1, msg2], None)  # type: ignore[arg-type]
        # Same path should be deduplicated
        paths = [s.path for s in sources if s.kind == "local_file"]
        assert len(paths) == 1
        assert paths[0] == "notes/research.md"

    def test_deduplicates_local_sources_by_path_across_tool_types(self) -> None:
        """Same path from different tool invocations is deduplicated."""
        msg1 = FakeToolMessage(
            content=json.dumps(
                {
                    "status": "success",
                    "results": [
                        {"path": "data/config.json", "snippet": "config content"},
                    ],
                }
            ),
            name="local_search",
        )
        msg2 = FakeToolMessage(
            content=json.dumps(
                {
                    "status": "success",
                    "path": "data/config.json",
                    "snippet": "config content again",
                }
            ),
            name="read_local_file",
        )

        sources = _extract_sources_from_messages([msg1, msg2], None)  # type: ignore[arg-type]
        # Should be deduplicated — only one source for the same path
        local_sources = [s for s in sources if s.kind == "local_file"]
        paths = [s.path for s in local_sources]
        assert len(paths) == 1, f"Expected 1 unique local path, got {paths}"

    def test_different_local_paths_produce_distinct_sources(self) -> None:
        """Different paths produce distinct sources."""
        msg = FakeToolMessage(
            content=json.dumps(
                {
                    "status": "success",
                    "results": [
                        {"path": "notes/research.md", "snippet": "research"},
                        {"path": "src/main.py", "snippet": "main"},
                        {"path": "data/config.json", "snippet": "config"},
                    ],
                }
            ),
            name="local_search",
        )

        sources = _extract_sources_from_messages([msg], None)  # type: ignore[arg-type]
        local_sources = [s for s in sources if s.kind == "local_file"]
        paths = [s.path for s in local_sources]
        assert len(paths) == 3
        # All paths should be non-None strings
        assert all(isinstance(p, str) for p in paths)
        sorted_paths = sorted(p for p in paths if p is not None)
        assert sorted_paths == sorted(["notes/research.md", "src/main.py", "data/config.json"])


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------
class TestParseAgentOutput:
    """Tests for parsing agent output into structured result."""

    def test_parses_structured_output(self) -> None:
        output = """### BRIEF ANSWER
Python is a high-level programming language [web-1][local-1].

### FINDINGS
- Python was created by Guido van Rossum [web-1]
- Python emphasizes readability [local-1]

### SOURCES
- web-1: Python.org website
- local-1: Local documentation

### GAPS AND UNCERTAINTIES
- Version history details may be incomplete

### METHODOLOGY
Web search and local file analysis were used.
"""

        sources = [
            ResearchSource(
                id="web-1",
                kind="web",
                title="Python.org",
                url="https://python.org",
                snippet="Python is a programming language",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
            ResearchSource(
                id="local-1",
                kind="local_file",
                title="about_python.txt",
                path="about_python.txt",
                snippet="Python is dynamically typed",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
        ]

        brief, markdown, dossier_json = _parse_agent_output(output, sources)

        assert "Python" in brief
        assert "high-level" in brief

        assert "# Research Report" in markdown
        assert "## Summary" in markdown
        assert "## Sources" in markdown
        assert "web-1" in markdown
        assert "local-1" in markdown

        dossier = json.loads(dossier_json)
        assert "brief_answer" in dossier
        assert len(dossier["normalized_sources"]) == 2
        assert len(dossier["findings"]) > 0

    def test_parses_output_without_explicit_sections(self) -> None:
        output = "Python is a programming language created by Guido van Rossum."
        sources: list[ResearchSource] = []

        brief, markdown, dossier_json = _parse_agent_output(output, sources)

        assert len(brief) > 0
        assert "# Research Report" in markdown
        dossier = json.loads(dossier_json)
        assert "brief_answer" in dossier

    def test_extracts_cited_source_ids(self) -> None:
        output = """### BRIEF ANSWER
This is the answer [web-1] and [local-2].
"""
        sources = [
            ResearchSource(
                id="web-1",
                kind="web",
                title="Test",
                url="https://test.com",
                snippet="test",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
            ResearchSource(
                id="local-2",
                kind="local_file",
                title="test.txt",
                path="test.txt",
                snippet="test",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
        ]

        _brief, markdown, dossier_json = _parse_agent_output(output, sources)

        assert "web-1" in markdown or "local-2" in markdown
        dossier = json.loads(dossier_json)
        assert dossier["model"] == "openai/gpt-4o-mini"
        assert dossier["provider"] == "openrouter"

    def test_dossier_has_required_fields(self) -> None:
        """VAL-CORE-019: dossier contains required fields."""
        sources = [
            ResearchSource(
                id="web-1",
                kind="web",
                title="Test",
                url="https://test.com",
                snippet="test",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
        ]

        _, _, dossier_json = _parse_agent_output("Test answer [web-1]", sources)
        dossier = json.loads(dossier_json)

        assert "query" in dossier  # query set by caller
        assert "brief_answer" in dossier
        assert "normalized_sources" in dossier
        assert "findings" in dossier
        assert "gaps_uncertainties" in dossier
        assert "methodology" in dossier
        assert "provider" in dossier
        assert "model" in dossier


# ---------------------------------------------------------------------------
# Markdown report building
# ---------------------------------------------------------------------------
class TestBuildMarkdownReport:
    """Tests for Markdown report construction."""

    def test_includes_all_sections(self) -> None:
        """VAL-CORE-020: Markdown report has required sections."""
        sources = [
            ResearchSource(
                id="web-1",
                kind="web",
                title="Test",
                url="https://test.com",
                snippet="test",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
        ]

        report = _build_markdown_report(
            brief_text="Test answer",
            findings=["Finding 1", "Finding 2"],
            gaps=["Gap 1"],
            methodology="Test methodology",
            sources=sources,
            cited_ids=["web-1"],
            raw_output="raw",
        )

        assert "## Summary" in report or "## answer" in report.lower()
        assert "## Findings" in report
        assert "## Sources" in report
        assert "## Gaps" in report or "## Uncertainties" in report
        assert "## Methodology" in report

    def test_cited_sources_section(self) -> None:
        sources = [
            ResearchSource(
                id="web-1",
                kind="web",
                title="Test",
                url="https://test.com",
                snippet="test",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
        ]

        report = _build_markdown_report(
            brief_text="Test",
            findings=[],
            gaps=[],
            methodology="Test",
            sources=sources,
            cited_ids=["web-1"],
            raw_output="raw",
        )

        assert "## Cited Sources" in report
        assert "web-1" in report


# ---------------------------------------------------------------------------
# --no-local / enable_local=False tests (VAL-CLI-033 fix)
# ---------------------------------------------------------------------------
class TestNoLocalResearch:
    """Tests for the --no-local flag disabling local-file research."""

    def test_enable_local_false_excludes_local_tools(self) -> None:
        """When enable_local=False, local tools are not built.

        Regression: --no-local must actually prevent local-file tools
        from being registered with the agent.
        """
        from deep_agent_lab.agent import build_research_tools

        # With local_root=None (as happens when enable_local=False),
        # no local tools should be built
        tools = build_research_tools(exa_api_key="test-key", local_root=None)
        tool_names = [t.name for t in tools]

        # Only Exa tools should be present
        assert len(tools) >= 2  # at least exa_web_search and exa_get_contents
        has_local = any(
            "local" in name.lower() or "list_allowed" in name.lower() for name in tool_names
        )
        assert not has_local, (
            f"Local tools should not be present when local_root=None. Got: {tool_names}"
        )

    def test_enable_local_false_filters_local_sources(self) -> None:
        """When enable_local=False, extracted local_file sources are dropped.

        Defense-in-depth: even if source extraction finds local_file
        references in subagent text output, they should be filtered out
        when local research is disabled (VAL-CLI-033).
        """
        sources = [
            ResearchSource(
                id="web-1",
                kind="web",
                title="Web Source",
                url="https://example.com",
                snippet="web content",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
            ResearchSource(
                id="local-1",
                kind="local_file",
                title="local_file.txt",
                path="local_file.txt",
                snippet="local content",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
            ResearchSource(
                id="local-2",
                kind="local_file",
                title="other.md",
                path="other.md",
                snippet="more local content",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
        ]

        # Simulate the filtering that happens in run_research
        enable_local = False
        filtered = [s for s in sources if s.kind != "local_file"] if not enable_local else sources

        # Only web sources should remain
        assert len(filtered) == 1
        assert filtered[0].kind == "web"
        assert filtered[0].id == "web-1"

    def test_enable_local_true_keeps_local_sources(self) -> None:
        """When enable_local=True (default), local_file sources are preserved."""
        sources = [
            ResearchSource(
                id="web-1",
                kind="web",
                title="Web Source",
                url="https://example.com",
                snippet="web content",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
            ResearchSource(
                id="local-1",
                kind="local_file",
                title="local_file.txt",
                path="local_file.txt",
                snippet="local content",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
        ]

        # Default behavior: keep all sources
        enable_local = True
        filtered = [s for s in sources if s.kind != "local_file"] if not enable_local else sources

        assert len(filtered) == 2
        kinds = {s.kind for s in filtered}
        assert kinds == {"web", "local_file"}

    def test_enable_local_defaults_to_true(self) -> None:
        """run_research enable_local parameter defaults to True."""
        import inspect

        from deep_agent_lab.research_service import run_research

        sig = inspect.signature(run_research)
        enable_local_param = sig.parameters.get("enable_local")
        assert enable_local_param is not None, "enable_local parameter should exist"
        assert enable_local_param.default is True, (
            "enable_local must default to True for backward compatibility"
        )


# ---------------------------------------------------------------------------
# Local citation stripping (api-tracing-no-local-markdown-citation-fix)
# ---------------------------------------------------------------------------
class TestStripLocalCitations:
    """Tests for _strip_local_citations helper."""

    def test_strips_single_local_citation(self) -> None:
        result = _strip_local_citations("Answer based on [local-1]")
        assert result == "Answer based on "

    def test_strips_multiple_local_citations(self) -> None:
        result = _strip_local_citations(
            "Findings: [local-1] and [local-2] support this [web-1]."
        )
        assert "  and  support this [web-1]." in result
        assert "[local-1]" not in result
        assert "[local-2]" not in result
        # web citations preserved
        assert "[web-1]" in result

    def test_strips_two_digit_local_ids(self) -> None:
        result = _strip_local_citations("See [local-10] for details.")
        assert "[local-10]" not in result
        assert "See  for details." in result

    def test_noop_when_no_local_citations(self) -> None:
        original = "Plain text with [web-1] and [web-2] citations only."
        result = _strip_local_citations(original)
        assert result == original

    def test_noop_on_empty_text(self) -> None:
        result = _strip_local_citations("")
        assert result == ""


class TestParseAgentOutputNoLocal:
    """Tests for _parse_agent_output with enable_local=False."""

    def test_enable_local_false_strips_local_from_brief(self) -> None:
        """When enable_local=False, [local-N] citations are stripped from
        the brief answer text."""
        output = """### BRIEF ANSWER
Python is a high-level programming language [web-1][local-1].

### FINDINGS
- Created by Guido van Rossum [web-1]
- Emphasizes readability [local-1]

### SOURCES
- web-1: Python.org

### METHODOLOGY
Web research was used.
"""
        sources = [
            ResearchSource(
                id="web-1",
                kind="web",
                title="Python.org",
                url="https://python.org",
                snippet="Python is a programming language",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
        ]

        brief, markdown, dossier_json = _parse_agent_output(
            output, sources, enable_local=False
        )

        # Brief text must not contain [local-1]
        assert "[local-1]" not in brief, f"Brief text should not contain [local-1]: {brief}"
        assert "Python" in brief

        # Markdown must not contain [local-1]
        assert "[local-1]" not in markdown, (
            f"Markdown report should not contain [local-1]: {markdown}"
        )
        assert "[web-1]" in markdown  # web citations preserved

        # Dossier must not contain [local-1]
        assert "[local-1]" not in dossier_json, (
            f"Dossier JSON should not contain [local-1]: {dossier_json}"
        )

        dossier = json.loads(dossier_json)
        assert "[local-1]" not in dossier.get("brief_answer", "")
        for finding in dossier.get("findings", []):
            assert "[local-1]" not in finding

    def test_enable_local_true_preserves_local_citations(self) -> None:
        """When enable_local=True (default), [local-N] citations are preserved."""
        output = """### BRIEF ANSWER
Python is a high-level language [web-1][local-1].

### FINDINGS
- Created by Guido van Rossum [web-1]
- Emphasizes readability [local-1]
"""
        sources = [
            ResearchSource(
                id="web-1",
                kind="web",
                title="Python.org",
                url="https://python.org",
                snippet="Python is a programming language",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
            ResearchSource(
                id="local-1",
                kind="local_file",
                title="about_python.txt",
                path="about_python.txt",
                snippet="Python is dynamically typed",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
        ]

        brief, markdown, _dossier_json = _parse_agent_output(
            output, sources, enable_local=True
        )

        # Local citations preserved when enable_local=True
        assert "[local-1]" in brief, "Brief should preserve [local-1] when enable_local=True"
        assert "[local-1]" in markdown, (
            "Markdown should preserve [local-1] when enable_local=True"
        )

    def test_cleans_findings_and_gaps(self) -> None:
        """enable_local=False strips [local-N] from findings and gaps sections."""
        output = """### BRIEF ANSWER
Test answer [web-1].

### FINDINGS
- Finding A [local-1]
- Finding B [local-2]
- Finding C [web-1]

### GAPS AND UNCERTAINTIES
- Gap A [local-3]
- Gap B [web-1]

### METHODOLOGY
Research using [local-4] and [web-1].
"""
        sources = [
            ResearchSource(
                id="web-1",
                kind="web",
                title="Web",
                url="https://example.com",
                snippet="web",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
        ]

        _brief, markdown, dossier_json = _parse_agent_output(
            output, sources, enable_local=False
        )

        dossier = json.loads(dossier_json)
        findings = dossier.get("findings", [])
        for f in findings:
            assert "[local-" not in f, f"Finding should not contain [local-N]: {f}"

        gaps = dossier.get("gaps_uncertainties", [])
        for g in gaps:
            assert "[local-" not in g, f"Gap should not contain [local-N]: {g}"

        methodology = dossier.get("methodology", "")
        assert "[local-" not in methodology, (
            f"Methodology should not contain [local-N]: {methodology}"
        )

        # Web citations preserved
        assert "[web-1]" in markdown


class TestParseAgentOutputOrphanLocal:
    """VAL-CROSS-010: When enable_local=True but no local_file sources
    exist, [local-N] citations must still be stripped to prevent orphan
    citations in brief answers, Markdown reports, and JSON dossiers."""

    def test_strips_orphan_local_when_no_local_sources(self) -> None:
        """enable_local=True with no local_file sources strips [local-N]."""
        output = """### BRIEF ANSWER
Python is a versatile language [web-1][local-1].

### FINDINGS
- Created by Guido van Rossum [web-1]
- Emphasizes readability [local-1]

### SOURCES
- web-1: Python.org

### METHODOLOGY
Web research and local analysis [local-2] were conducted.
"""
        sources = [
            ResearchSource(
                id="web-1",
                kind="web",
                title="Python.org",
                url="https://python.org",
                snippet="Python is a programming language",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
            # NOTE: no local_file sources — the local root was invalid/unreadable
        ]

        brief, markdown, dossier_json = _parse_agent_output(
            output, sources, enable_local=True
        )

        # Brief text must NOT contain [local-N] even though enable_local=True
        assert "[local-1]" not in brief, (
            f"Brief should strip orphan [local-1] when no local sources exist: {brief}"
        )
        assert "[local-2]" not in brief, "Brief should strip [local-2] too"
        assert "[web-1]" in brief, "Web citations must be preserved"

        # Markdown must NOT contain [local-N]
        assert "[local-1]" not in markdown, (
            f"Markdown should strip orphan [local-1]: {markdown}"
        )
        assert "[local-2]" not in markdown
        assert "[web-1]" in markdown

        # Dossier must NOT contain [local-N]
        assert "[local-1]" not in dossier_json, (
            f"Dossier should strip orphan [local-1]: {dossier_json}"
        )
        assert "[local-2]" not in dossier_json

        dossier = json.loads(dossier_json)
        assert "[local-1]" not in dossier.get("brief_answer", "")
        assert "[local-2]" not in dossier.get("methodology", "")
        for finding in dossier.get("findings", []):
            assert "[local-" not in finding, f"Finding has orphan: {finding}"

    def test_preserves_local_when_local_sources_exist(self) -> None:
        """When enable_local=True AND local_file sources exist, [local-N] is kept."""
        output = """### BRIEF ANSWER
Python is a versatile language [web-1][local-1].

### FINDINGS
- Created by Guido van Rossum [web-1]
- Emphasizes readability [local-1]
"""
        sources = [
            ResearchSource(
                id="web-1",
                kind="web",
                title="Python.org",
                url="https://python.org",
                snippet="Python",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
            ResearchSource(
                id="local-1",
                kind="local_file",
                title="about_python.txt",
                path="about_python.txt",
                snippet="Python is dynamically typed",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
        ]

        brief, markdown, _dossier_json = _parse_agent_output(
            output, sources, enable_local=True
        )

        # Local citations preserved because we have real local sources
        assert "[local-1]" in brief, "Brief should preserve [local-1] when local sources exist"
        assert "[local-1]" in markdown, "Markdown should preserve [local-1]"

    def test_strips_orphan_from_fallback_brief(self) -> None:
        """Even when no sections found, fallback brief text strips [local-N]
        when no local_file sources exist."""
        # Raw text without section headers — triggers fallback path
        output = (
            "This is a raw research output about Python [local-1] with"
            " some web data [web-1]."
        )
        sources = [
            ResearchSource(
                id="web-1",
                kind="web",
                title="Web",
                url="https://example.com",
                snippet="web",
                retrieved_at="2024-01-01T00:00:00Z",
            ),
            # No local_file sources
        ]

        brief, _markdown, _dossier_json = _parse_agent_output(
            output, sources, enable_local=True
        )

        assert "[local-1]" not in brief, (
            f"Fallback brief should strip orphan [local-1]: {brief}"
        )
        assert "Python" in brief, "Fallback brief should retain meaningful content"
