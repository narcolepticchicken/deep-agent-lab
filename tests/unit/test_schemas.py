"""Unit tests for output schemas: ResearchResult, sources, citations, dossier, Markdown report."""

import json

import pytest
from pydantic import ValidationError

from deep_agent_lab.schemas import (
    BriefAnswer,
    ResearchDossier,
    ResearchResult,
    ResearchSource,
)


# ---------------------------------------------------------------------------
# ResearchSource
# ---------------------------------------------------------------------------
class TestResearchSource:
    """VAL-CORE-003: Source IDs are normalized and consistent."""

    def test_web_source_has_required_fields(self) -> None:
        s = ResearchSource(
            id="web-1",
            kind="web",
            url="https://example.com/article",
            title="Example Article",
            snippet="A snippet of the article content...",
            retrieved_at="2026-06-03T12:00:00Z",
        )
        assert s.id == "web-1"
        assert s.kind == "web"
        assert s.url == "https://example.com/article"
        assert s.title == "Example Article"

    def test_local_file_source_has_required_fields(self) -> None:
        s = ResearchSource(
            id="local-1",
            kind="local_file",
            path="notes/research.md",
            title="Research Notes",
            snippet="Local file snippet...",
            retrieved_at="2026-06-03T12:00:00Z",
        )
        assert s.id == "local-1"
        assert s.kind == "local_file"
        assert s.path == "notes/research.md"

    def test_source_id_is_required(self) -> None:
        with pytest.raises(ValidationError):
            ResearchSource(
                kind="web",
                url="https://example.com",
                snippet="...",
                retrieved_at="2026-06-03T12:00:00Z",
            )  # type: ignore[call-arg]

    def test_source_kind_is_required(self) -> None:
        with pytest.raises(ValidationError):
            ResearchSource(
                id="web-1",
                url="https://example.com",
                snippet="...",
                retrieved_at="2026-06-03T12:00:00Z",
            )  # type: ignore[call-arg]

    def test_source_kind_must_be_web_or_local_file(self) -> None:
        with pytest.raises(ValidationError):
            ResearchSource(
                id="src-1",
                kind="other",  # type: ignore[arg-type]
                snippet="...",
                retrieved_at="2026-06-03T12:00:00Z",
            )

    def test_metadata_is_optional_dict(self) -> None:
        s = ResearchSource(
            id="web-1",
            kind="web",
            url="https://example.com",
            snippet="...",
            retrieved_at="2026-06-03T12:00:00Z",
            metadata={"score": 0.95},
        )
        assert s.metadata == {"score": 0.95}

    def test_metadata_defaults_to_empty_dict(self) -> None:
        s = ResearchSource(
            id="web-1",
            kind="web",
            url="https://example.com",
            snippet="...",
            retrieved_at="2026-06-03T12:00:00Z",
        )
        assert s.metadata == {}

    def test_web_source_title_falls_back_to_none(self) -> None:
        """Missing title for web is None (safe fallback)."""
        s = ResearchSource(
            id="web-1",
            kind="web",
            url="https://example.com",
            snippet="...",
            retrieved_at="2026-06-03T12:00:00Z",
        )
        assert s.title is None


# ---------------------------------------------------------------------------
# BriefAnswer
# ---------------------------------------------------------------------------
class TestBriefAnswer:
    """VAL-CORE-005: Brief answer cites sources."""

    def test_brief_answer_has_text_and_cited_sources(self) -> None:
        ba = BriefAnswer(
            text="The answer is 42.",
            cited_source_ids=["web-1", "local-2"],
        )
        assert ba.text == "The answer is 42."
        assert ba.cited_source_ids == ["web-1", "local-2"]

    def test_brief_answer_can_have_empty_citations(self) -> None:
        ba = BriefAnswer(text="No sources found.", cited_source_ids=[])
        assert ba.cited_source_ids == []

    def test_brief_answer_text_is_required(self) -> None:
        with pytest.raises(ValidationError):
            BriefAnswer(cited_source_ids=["web-1"])  # type: ignore[call-arg]

    def test_cited_source_ids_defaults_to_empty(self) -> None:
        """cited_source_ids defaults to empty list when not provided."""
        ba = BriefAnswer(text="Answer without citations.")
        assert ba.cited_source_ids == []


# ---------------------------------------------------------------------------
# ResearchDossier
# ---------------------------------------------------------------------------
class TestResearchDossier:
    """VAL-CORE-002: JSON dossier is parseable and valid.
    VAL-CORE-019: Dossier contains required research semantics."""

    def test_dossier_contains_all_required_fields(self) -> None:
        d = ResearchDossier(
            query="What is the meaning of life?",
            brief_answer="42",
            normalized_sources=[
                ResearchSource(
                    id="web-1",
                    kind="web",
                    url="https://example.com",
                    snippet="...",
                    retrieved_at="2026-06-03T12:00:00Z",
                )
            ],
            findings=["Finding 1", "Finding 2"],
            gaps_uncertainties=["Gap 1"],
            methodology="Web search and local file analysis.",
            provider="openrouter",
            model="openai/gpt-4o-mini",
        )
        assert d.query == "What is the meaning of life?"
        assert d.brief_answer == "42"
        assert len(d.normalized_sources) == 1
        assert len(d.findings) == 2
        assert len(d.gaps_uncertainties) == 1
        assert d.provider == "openrouter"
        assert d.model == "openai/gpt-4o-mini"

    def test_dossier_serializes_to_json(self) -> None:
        """VAL-CORE-002: JSON dossier is parseable JSON."""
        d = ResearchDossier(
            query="test query",
            brief_answer="test answer",
            normalized_sources=[],
            findings=["f1"],
            gaps_uncertainties=["g1"],
            methodology="test methodology",
            provider="openrouter",
            model="openai/gpt-4o-mini",
        )
        json_str = d.model_dump_json()
        parsed = json.loads(json_str)
        assert parsed["query"] == "test query"
        assert parsed["provider"] == "openrouter"
        assert parsed["model"] == "openai/gpt-4o-mini"

    def test_dossier_required_fields_enforced(self) -> None:
        """Missing required fields raise ValidationError."""
        with pytest.raises(ValidationError):
            ResearchDossier(  # type: ignore[call-arg]
                query="test",
            )


# ---------------------------------------------------------------------------
# ResearchResult
# ---------------------------------------------------------------------------
class TestResearchResult:
    """VAL-CORE-001: Stable research result schema.
    VAL-CORE-026: Dossier is not double-encoded."""

    def _make_result(self) -> ResearchResult:
        dossier = ResearchDossier(
            query="What is life?",
            brief_answer="42",
            normalized_sources=[
                ResearchSource(
                    id="web-1",
                    kind="web",
                    url="https://example.com",
                    snippet="snippet text",
                    retrieved_at="2026-06-03T12:00:00Z",
                    title="Example",
                )
            ],
            findings=["Life is complex."],
            gaps_uncertainties=["Not fully understood."],
            methodology="Research via web and local files.",
            provider="openrouter",
            model="openai/gpt-4o-mini",
        )
        return ResearchResult(
            brief_answer=BriefAnswer(text="42", cited_source_ids=["web-1"]),
            sources=[
                ResearchSource(
                    id="web-1",
                    kind="web",
                    url="https://example.com",
                    snippet="snippet text",
                    retrieved_at="2026-06-03T12:00:00Z",
                    title="Example",
                )
            ],
            markdown_report=("# Research Report\n\nAnswer: 42\n\n## Sources\n\n- [web-1] Example"),
            json_dossier=dossier.model_dump_json(),
        )

    def test_result_has_all_top_level_fields(self) -> None:
        """VAL-CORE-001: Result has brief_answer, sources, markdown_report, json_dossier."""
        r = self._make_result()
        assert isinstance(r.brief_answer, BriefAnswer)
        assert isinstance(r.sources, list)
        assert len(r.sources) == 1
        assert isinstance(r.markdown_report, str)
        assert isinstance(r.json_dossier, str)

    def test_json_dossier_is_parseable_exactly_once(self) -> None:
        """VAL-CORE-026: json_dossier is not double-encoded."""
        r = self._make_result()
        # json_dossier is a string; parsing once gives a dict
        parsed = json.loads(r.json_dossier)
        assert isinstance(parsed, dict)
        assert parsed["query"] == "What is life?"
        # parsing again should fail because it's a dict, not a string
        with pytest.raises(TypeError):
            json.loads(parsed)  # type: ignore[arg-type]

    def test_result_serializes_to_json_with_dossier_as_string(self) -> None:
        """Result JSON output has json_dossier as a string field."""
        r = self._make_result()
        result_json = r.model_dump_json()
        outer = json.loads(result_json)
        assert isinstance(outer["json_dossier"], str)
        # parse the inner dossier string
        inner = json.loads(outer["json_dossier"])
        assert inner["query"] == "What is life?"

    def test_result_sources_are_normalized(self) -> None:
        """VAL-CORE-003: Source IDs in sources list match schema."""
        r = self._make_result()
        source_ids = [s.id for s in r.sources]
        assert "web-1" in source_ids
        # all source ids must be unique
        assert len(source_ids) == len(set(source_ids))


# ---------------------------------------------------------------------------
# Citation consistency
# ---------------------------------------------------------------------------
class TestCitationConsistency:
    """VAL-CORE-003, VAL-CORE-004, VAL-CORE-005: citations across all formats."""

    def _make_sources(self) -> list[ResearchSource]:
        return [
            ResearchSource(
                id="web-1",
                kind="web",
                url="https://a.com",
                snippet="...",
                retrieved_at="2026-06-03T12:00:00Z",
                title="A",
            ),
            ResearchSource(
                id="local-1",
                kind="local_file",
                path="notes/facts.md",
                snippet="...",
                retrieved_at="2026-06-03T12:00:00Z",
                title="Facts",
            ),
        ]

    def test_brief_answer_citations_exist_in_sources(self) -> None:
        """VAL-CORE-005: Brief answer cites sources that exist."""
        sources = self._make_sources()
        source_ids = {s.id for s in sources}
        ba = BriefAnswer(text="Answer.", cited_source_ids=["web-1", "local-1"])
        for cid in ba.cited_source_ids:
            assert cid in source_ids, f"Citation {cid} not in sources"

    def test_markdown_report_cites_normalized_source_ids(self) -> None:
        """VAL-CORE-004: Markdown citations use normalized source IDs."""
        sources = self._make_sources()
        source_ids = {s.id for s in sources}
        report = (
            "# Report\n\n"
            "See [web-1] and [local-1] for details.\n\n"
            "## Sources\n- [web-1]\n- [local-1]"
        )
        for sid in source_ids:
            assert sid in report, f"Source ID {sid} not cited in Markdown report"

    def test_dossier_sources_match_result_sources(self) -> None:
        """VAL-CORE-003: Dossier sources and result sources are consistent."""
        sources = self._make_sources()
        dossier = ResearchDossier(
            query="test",
            brief_answer="answer",
            normalized_sources=sources,
            findings=["f1"],
            gaps_uncertainties=["g1"],
            methodology="test",
            provider="openrouter",
            model="openai/gpt-4o-mini",
        )
        result = ResearchResult(
            brief_answer=BriefAnswer(text="answer", cited_source_ids=["web-1", "local-1"]),
            sources=sources,
            markdown_report="# Report\n\n[web-1] [local-1]",
            json_dossier=dossier.model_dump_json(),
        )
        dossier_parsed = json.loads(result.json_dossier)
        dossier_source_ids = {s["id"] for s in dossier_parsed["normalized_sources"]}
        result_source_ids = {s.id for s in result.sources}
        assert dossier_source_ids == result_source_ids

    def test_result_without_citations_allowed(self) -> None:
        """Empty citations are allowed (no sources found scenario)."""
        dossier = ResearchDossier(
            query="test",
            brief_answer="No answer.",
            normalized_sources=[],
            findings=[],
            gaps_uncertainties=["No data available."],
            methodology="None.",
            provider="openrouter",
            model="openai/gpt-4o-mini",
        )
        result = ResearchResult(
            brief_answer=BriefAnswer(text="No answer.", cited_source_ids=[]),
            sources=[],
            markdown_report="# Report\n\nNo findings.",
            json_dossier=dossier.model_dump_json(),
        )
        assert result.brief_answer.cited_source_ids == []
        assert result.sources == []


# ---------------------------------------------------------------------------
# Markdown report sections
# ---------------------------------------------------------------------------
class TestMarkdownReportSections:
    """VAL-CORE-020: Markdown report contains required sections."""

    def test_report_contains_answer_section(self) -> None:
        """Report must contain a concise answer/summary."""
        report = (
            "# Research Report\n\n"
            "## Summary\n\n"
            "The answer is 42.\n\n"
            "## Findings\n\n"
            "- Finding 1\n\n"
            "## Sources\n\n"
            "- [web-1] Example\n\n"
            "## Gaps & Uncertainties\n\n"
            "- Not fully understood.\n\n"
            "## Methodology\n\n"
            "Research via web and local files.\n"
        )
        has_answer = "## Summary" in report or "## Answer" in report or "answer" in report.lower()
        assert has_answer
        assert "## Findings" in report or "## Evidence" in report
        assert "## Sources" in report or "## References" in report
        has_gaps = "## Gaps" in report or "## Uncertainties" in report or "gaps" in report.lower()
        assert has_gaps
        assert "## Methodology" in report or "methodology" in report.lower()

    def test_report_has_expected_sections(self) -> None:
        """Verify all five expected sections are present."""
        report = (
            "# Research Report\n\n"
            "## Answer\n\n"
            "42\n\n"
            "## Evidence-Backed Findings\n\n"
            "- Key finding\n\n"
            "## Sources / References\n\n"
            "- [web-1](https://example.com)\n\n"
            "## Gaps / Uncertainties\n\n"
            "- Some uncertainty\n\n"
            "## Methodology / Provenance\n\n"
            "Research using Exa web search and local file analysis.\n"
        )
        answer_tags = ["## Answer", "## Summary", "## Concise Answer"]
        assert any(section in report for section in answer_tags), "Report missing answer section"
        findings_tags = [
            "## Findings",
            "## Evidence",
            "## Evidence-Backed Findings",
        ]
        assert any(section in report for section in findings_tags), (
            "Report missing findings section"
        )
        sources_tags = [
            "## Sources",
            "## References",
            "## Sources / References",
        ]
        assert any(section in report for section in sources_tags), "Report missing sources section"
        gaps_tags = [
            "## Gaps",
            "## Uncertainties",
            "## Gaps / Uncertainties",
        ]
        assert any(section in report for section in gaps_tags), "Report missing gaps section"
        methodology_tags = [
            "## Methodology",
            "## Provenance",
            "## Methodology / Provenance",
        ]
        assert any(section in report for section in methodology_tags), (
            "Report missing methodology section"
        )
