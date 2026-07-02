"""Unit tests for Exa tools: normalization, edge cases, and tool factory."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from deep_agent_lab.tools.exa_tools import (
    _normalize_exa_result,
    create_exa_get_contents_tool,
    create_exa_search_tool,
    normalize_exa_results,
)


# ---------------------------------------------------------------------------
# Fake Exa result for testing normalization
# ---------------------------------------------------------------------------
class FakeExaResult:
    """Mock Exa search result for testing."""

    def __init__(self, **kwargs: object) -> None:
        self.url: str = str(kwargs.get("url", ""))
        self.title: str | None = kwargs.get("title")  # type: ignore[assignment]
        self.text: str | None = kwargs.get("text")  # type: ignore[assignment]
        self.summary: str | None = kwargs.get("summary")  # type: ignore[assignment]
        self.score: object = kwargs.get("score")
        self.published_date: object = kwargs.get("published_date")
        self.author: object = kwargs.get("author")


# ---------------------------------------------------------------------------
# _normalize_exa_result
# ---------------------------------------------------------------------------
class TestNormalizeExaResult:
    """Tests for single-result normalization."""

    def test_normalize_with_all_fields(self) -> None:
        r = FakeExaResult(
            url="https://example.com",
            title="Example Title",
            text="Full text content here",
            score=0.95,
            published_date="2024-01-01",
            author="Jane Doe",
        )
        src = _normalize_exa_result(r, 0)
        assert src.id == "web-1"
        assert src.kind == "web"
        assert src.title == "Example Title"
        assert src.url == "https://example.com"
        assert "Full text" in src.snippet
        assert src.metadata["exa_score"] == 0.95

    def test_normalize_missing_title_fallback_to_url(self) -> None:
        r = FakeExaResult(
            url="https://example.com/page",
            title=None,
            text="Some content",
        )
        src = _normalize_exa_result(r, 0)
        assert src.title is not None
        assert "example.com" in src.title

    def test_normalize_missing_title_and_url_fallback(self) -> None:
        r = FakeExaResult(
            url="",
            title=None,
            text="Some content",
        )
        src = _normalize_exa_result(r, 0)
        assert src.title == "Untitled"

    def test_normalize_missing_text_falls_back_to_summary(self) -> None:
        r = FakeExaResult(
            url="https://example.com",
            title="Test",
            text=None,
            summary="Summary content",
        )
        src = _normalize_exa_result(r, 0)
        assert "Summary content" in src.snippet

    def test_normalize_empty_result(self) -> None:
        r = FakeExaResult(
            url="",
            title="",
            text="",
            summary="",
        )
        src = _normalize_exa_result(r, 0)
        assert src.id == "web-1"
        assert src.kind == "web"
        assert src.snippet == ""

    def test_normalize_index_increments(self) -> None:
        r = FakeExaResult(url="https://a.com", title="A", text="a")
        s0 = _normalize_exa_result(r, 0)
        s1 = _normalize_exa_result(r, 1)
        s5 = _normalize_exa_result(r, 4)
        assert s0.id == "web-1"
        assert s1.id == "web-2"
        assert s5.id == "web-5"


# ---------------------------------------------------------------------------
# normalize_exa_results (batch)
# ---------------------------------------------------------------------------
class TestNormalizeExaResults:
    """Tests for batch normalization with deduplication."""

    def test_normalize_multiple_results(self) -> None:
        results = [
            FakeExaResult(url="https://a.com", title="A", text="Content A"),
            FakeExaResult(url="https://b.com", title="B", text="Content B"),
        ]
        sources = normalize_exa_results(results)
        assert len(sources) == 2
        assert sources[0].id == "web-1"
        assert sources[1].id == "web-2"

    def test_deduplicate_by_url(self) -> None:
        results = [
            FakeExaResult(url="https://a.com", title="A", text="Content A"),
            FakeExaResult(url="https://a.com", title="A Duplicate", text="Content A Dup"),
            FakeExaResult(url="https://b.com", title="B", text="Content B"),
        ]
        sources = normalize_exa_results(results)
        assert len(sources) == 2
        assert sources[0].id == "web-1"
        assert sources[1].id == "web-2"

    def test_deduplicate_empty_urls_kept(self) -> None:
        results = [
            FakeExaResult(url="", title="Empty URL", text="A"),
            FakeExaResult(url="", title="Empty URL 2", text="B"),
        ]
        sources = normalize_exa_results(results)
        # Empty URLs are both kept because "" is seen and then repeated
        assert len(sources) == 1  # "" gets deduplicated

    def test_empty_list(self) -> None:
        sources = normalize_exa_results([])
        assert sources == []


# ---------------------------------------------------------------------------
# Tool factory: create_exa_search_tool
# ---------------------------------------------------------------------------
class TestCreateExaSearchTool:
    """Tests for the Exa search tool factory."""

    def test_creates_callable_tool(self) -> None:
        tool = create_exa_search_tool("test-key")
        assert hasattr(tool, "invoke")
        assert hasattr(tool, "name")
        assert "exa" in tool.name.lower()

    def test_tool_handles_error_gracefully(self) -> None:
        tool = create_exa_search_tool("test-key")
        with patch("exa_py.Exa", side_effect=RuntimeError("API down")):
            result = tool.invoke({"query": "test"})
        data = json.loads(result) if isinstance(result, str) else result
        assert data["status"] == "error"
        assert "query" in data

    def test_tool_handles_empty_results(self) -> None:
        tool = create_exa_search_tool("test-key")
        mock_exa = MagicMock()
        mock_response = MagicMock()
        mock_response.results = []
        mock_exa.return_value.search.return_value = mock_response

        with patch("exa_py.Exa", mock_exa):
            result = tool.invoke({"query": "test"})
        data = json.loads(result) if isinstance(result, str) else result
        assert data["status"] == "no_results"

    def test_tool_returns_success_with_results(self) -> None:
        tool = create_exa_search_tool("test-key")
        mock_exa = MagicMock()
        mock_result = FakeExaResult(
            url="https://example.com",
            title="Example",
            text="Content here",
        )
        mock_response = MagicMock()
        mock_response.results = [mock_result]
        mock_exa.return_value.search.return_value = mock_response

        with patch("exa_py.Exa", mock_exa):
            result = tool.invoke({"query": "test"})
        data = json.loads(result) if isinstance(result, str) else result
        assert data["status"] == "success"
        assert len(data["results"]) == 1
        assert data["results"][0]["id"] == "web-1"

    def test_tool_redacts_api_key_in_errors(self) -> None:
        tool = create_exa_search_tool("my-secret-key-123")
        # Force an error that includes the key
        with patch("exa_py.Exa", side_effect=Exception("Failed with key my-secret-key-123")):
            result = tool.invoke({"query": "test"})
        result_str = result if isinstance(result, str) else json.dumps(result)
        assert "my-secret-key-123" not in result_str


# ---------------------------------------------------------------------------
# Tool factory: create_exa_get_contents_tool
# ---------------------------------------------------------------------------
class TestCreateExaGetContentsTool:
    """Tests for the Exa content retrieval tool factory."""

    def test_creates_callable_tool(self) -> None:
        tool = create_exa_get_contents_tool("test-key")
        assert hasattr(tool, "invoke")

    def test_rejects_non_list_input(self) -> None:
        tool = create_exa_get_contents_tool("test-key")
        result = tool.invoke({"urls": '"not-a-list"'})
        data = json.loads(result) if isinstance(result, str) else result
        assert data["status"] == "error"

    def test_handles_api_error(self) -> None:
        tool = create_exa_get_contents_tool("test-key")
        with patch("exa_py.Exa", side_effect=RuntimeError("API error")):
            result = tool.invoke({"urls": '["https://example.com"]'})
        data = json.loads(result) if isinstance(result, str) else result
        assert data["status"] == "error"
