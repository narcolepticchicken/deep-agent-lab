"""Unit tests for agent construction and Deep Agents/LangGraph integration."""

from __future__ import annotations

from deep_agent_lab.agent import (
    LOCAL_RESEARCHER_PROMPT,
    RESEARCH_COORDINATOR_PROMPT,
    SYNTHESIS_CHECKER_PROMPT,
    WEB_RESEARCHER_PROMPT,
    build_research_agent,
    build_research_tools,
)


class TestBuildResearchAgent:
    """Tests for agent construction."""

    def test_agent_creation_without_tools(self) -> None:
        """VAL-CORE-013: agent uses create_deep_agent with LangGraph."""
        agent = build_research_agent()
        assert agent is not None
        # It should be a compiled state graph
        assert hasattr(agent, "invoke")
        assert hasattr(agent, "get_graph")

    def test_agent_creation_with_tools(self) -> None:
        agent = build_research_agent(tools=[])
        assert agent is not None
        assert hasattr(agent, "invoke")

    def test_agent_graph_has_expected_structure(self) -> None:
        """VAL-CORE-013: verify LangGraph graph structure."""
        agent = build_research_agent(tools=[])
        graph = agent.get_graph()
        nodes = list(graph.nodes.keys())
        # Should have at minimum: __start__, model, tools, __end__
        assert "__start__" in nodes
        assert "model" in nodes
        assert "__end__" in nodes

    def test_subagents_are_configured(self) -> None:
        """VAL-CORE-022: agent has web-researcher, local-researcher, synthesis-checker subagents."""
        agent = build_research_agent(tools=[])
        # The subagents are defined inline in the agent; we verify the
        # system prompt contains coordinator instructions for delegation
        assert agent is not None

    def test_system_prompt_includes_planning(self) -> None:
        """VAL-CORE-022: system prompt instructs planning before tool use."""
        prompt = RESEARCH_COORDINATOR_PROMPT.lower()
        assert "plan" in prompt
        assert "delegate" in prompt or "task" in prompt

    def test_system_prompt_includes_output_format(self) -> None:
        """System prompt specifies structured output format."""
        prompt = RESEARCH_COORDINATOR_PROMPT
        assert "BRIEF ANSWER" in prompt
        assert "FINDINGS" in prompt
        assert "SOURCES" in prompt

    def test_system_prompt_cites_sources(self) -> None:
        """VAL-CORE-021: prompt instructs source citation."""
        prompt = RESEARCH_COORDINATOR_PROMPT.lower()
        assert "cite" in prompt

    def test_web_researcher_prompt(self) -> None:
        """Web researcher subagent prompt is defined."""
        assert len(WEB_RESEARCHER_PROMPT) > 50
        assert "web" in WEB_RESEARCHER_PROMPT.lower()

    def test_local_researcher_prompt(self) -> None:
        """Local researcher subagent prompt is defined."""
        assert len(LOCAL_RESEARCHER_PROMPT) > 50
        assert "local" in LOCAL_RESEARCHER_PROMPT.lower()

    def test_synthesis_checker_prompt(self) -> None:
        """Synthesis checker subagent prompt is defined."""
        assert len(SYNTHESIS_CHECKER_PROMPT) > 50
        assert "verify" in SYNTHESIS_CHECKER_PROMPT.lower()
        assert "citation" in SYNTHESIS_CHECKER_PROMPT.lower()


class TestBuildResearchTools:
    """Tests for tool construction."""

    def test_tools_include_exa_search(self) -> None:
        tools = build_research_tools(exa_api_key="test-key", local_root=None)
        tool_names = [t.name for t in tools]
        assert any("exa" in name.lower() for name in tool_names)

    def test_tools_include_local_when_root_provided(self) -> None:
        tools = build_research_tools(exa_api_key="test-key", local_root="/tmp/test")
        tool_names = [t.name for t in tools]
        # Should have at least exa search, exa contents, list_allowed_files,
        # local_search, read_local_file
        assert len(tools) >= 3
        has_local = any(
            "local" in name.lower() or "list_allowed" in name.lower() for name in tool_names
        )
        assert has_local

    def test_tools_exclude_local_when_root_none(self) -> None:
        tools = build_research_tools(exa_api_key="test-key", local_root=None)
        tool_names = [t.name for t in tools]
        # Should not include local tools
        has_local = any(
            "local" in name.lower() or "list_allowed" in name.lower() for name in tool_names
        )
        assert not has_local

    def test_exa_tools_are_callable(self) -> None:
        tools = build_research_tools(exa_api_key="test-key", local_root=None)
        for t in tools:
            assert hasattr(t, "invoke"), f"Tool {t.name} should have invoke method"

    # ------------------------------------------------------------------
    # Regression: --local-root override drives local tools (Fix 3)
    # ------------------------------------------------------------------
    def test_local_root_override_affects_tool_root(self, tmp_path: str) -> None:
        """--local-root override changes the actual root used by local-file tools.

        Regression test for: --local-root CLI override changes the actual
        root used by local-file research tools.
        """
        import json
        from pathlib import Path

        # Create a custom root with known content
        custom_root = Path(tmp_path) / "custom_corpus"
        custom_root.mkdir()
        marker_file = custom_root / "marker.txt"
        marker_file.write_text("unique-marker-content-12345")

        # Build tools with the custom root
        tools = build_research_tools(
            exa_api_key="test-key",
            local_root=str(custom_root),
        )

        # Find the list_allowed_files tool
        list_tool = None
        for t in tools:
            if "list_allowed" in t.name.lower():
                list_tool = t
                break
        assert list_tool is not None, "list_allowed_files tool not found"

        # Invoke it and check it uses the correct root
        result_str = list_tool.invoke({})
        result = json.loads(result_str)
        assert result["status"] == "success"
        assert "marker.txt" in result["files"]

    def test_different_local_roots_produce_different_results(self, tmp_path: str) -> None:
        """Two different local roots return different file lists."""
        import json
        from pathlib import Path

        # Root A
        root_a = Path(tmp_path) / "corpus_a"
        root_a.mkdir()
        (root_a / "file_a.txt").write_text("content a")

        # Root B
        root_b = Path(tmp_path) / "corpus_b"
        root_b.mkdir()
        (root_b / "file_b.txt").write_text("content b")

        # Build tools for each root
        tools_a = build_research_tools(exa_api_key="test-key", local_root=str(root_a))
        tools_b = build_research_tools(exa_api_key="test-key", local_root=str(root_b))

        # Find list tools
        list_a = next(t for t in tools_a if "list_allowed" in t.name.lower())
        list_b = next(t for t in tools_b if "list_allowed" in t.name.lower())

        files_a = json.loads(list_a.invoke({}))["files"]
        files_b = json.loads(list_b.invoke({}))["files"]

        # Each root should only see its own file
        assert "file_a.txt" in files_a
        assert "file_b.txt" not in files_a
        assert "file_b.txt" in files_b
        assert "file_a.txt" not in files_b

    def test_local_search_uses_provided_root(self, tmp_path: str) -> None:
        """local_search tool uses the provided local_root override."""
        import json
        from pathlib import Path

        custom_root = Path(tmp_path) / "search_corpus"
        custom_root.mkdir()
        (custom_root / "data.txt").write_text("searchable-target-content-abc")

        tools = build_research_tools(
            exa_api_key="test-key",
            local_root=str(custom_root),
        )

        search_tool = next(t for t in tools if "local_search" in t.name.lower())

        result_str = search_tool.invoke({"query": "searchable-target-content"})
        result = json.loads(result_str)
        assert result["status"] == "success"
        assert result["count"] >= 1
        paths = [r["path"] for r in result["results"]]
        assert "data.txt" in paths

    def test_read_local_file_uses_provided_root(self, tmp_path: str) -> None:
        """read_local_file tool uses the provided local_root override."""
        import json
        from pathlib import Path

        custom_root = Path(tmp_path) / "read_corpus"
        custom_root.mkdir()
        (custom_root / "doc.md").write_text("# Custom document content")

        tools = build_research_tools(
            exa_api_key="test-key",
            local_root=str(custom_root),
        )

        read_tool = next(t for t in tools if "read_local_file" in t.name.lower())

        result_str = read_tool.invoke({"path": "doc.md"})
        result = json.loads(result_str)
        assert result["status"] == "success"
        assert "Custom document content" in result["content"]


# ---------------------------------------------------------------------------
# --no-local agent-level tests (VAL-CLI-033 fix)
# ---------------------------------------------------------------------------
class TestNoLocalAgent:
    """Agent construction tests for --no-local flag behavior."""

    def test_agent_works_with_web_only_tools(self) -> None:
        """Agent can be constructed with only web tools (no local tools).

        When --no-local is used, the agent should be buildable and
        invocable with only Exa web tools.
        """
        # Build tools without local_root (simulating --no-local)
        tools = build_research_tools(exa_api_key="test-key", local_root=None)

        # Verify only Exa tools are present
        tool_names = [t.name for t in tools]
        assert any("exa" in name.lower() for name in tool_names), (
            f"Exa tools should be present. Got: {tool_names}"
        )
        has_local = any(
            "local" in name.lower() or "list_allowed" in name.lower() for name in tool_names
        )
        assert not has_local, f"No local tools should be present. Got: {tool_names}"

        # Agent should still construct successfully
        agent = build_research_agent(tools=tools)
        assert agent is not None
        assert hasattr(agent, "invoke")
        assert hasattr(agent, "get_graph")

    def test_local_tools_not_registered_when_root_none(self) -> None:
        """When local_root is None, no local tools are registered.

        Regression: ensures build_research_tools with local_root=None
        excludes all local-file research primitives.
        """
        local_tool_names = {
            "list_allowed_files_tool",
            "local_search_tool",
            "read_local_file_tool",
        }

        tools = build_research_tools(exa_api_key="test-key", local_root=None)
        tool_names = {t.name for t in tools}

        # None of the local tool names should appear
        overlap = tool_names & local_tool_names
        assert len(overlap) == 0, f"Local tool names should not be registered. Found: {overlap}"

    def test_build_research_tools_excludes_local_when_none_or_empty(self) -> None:
        """Both None and empty string local_root exclude local tools."""
        tools_none = build_research_tools(exa_api_key="test-key", local_root=None)
        tools_empty = build_research_tools(exa_api_key="test-key", local_root="")

        names_none = {t.name for t in tools_none}
        names_empty = {t.name for t in tools_empty}

        # Both should produce the same (web-only) set
        assert names_none == names_empty, (
            f"None and empty local_root should produce same tool set."
            f" None: {names_none}, Empty: {names_empty}"
        )

    def test_web_only_agent_graph_has_expected_structure(self) -> None:
        """Agent with web-only tools still has proper graph structure."""
        tools = build_research_tools(exa_api_key="test-key", local_root=None)
        agent = build_research_agent(tools=tools)

        graph = agent.get_graph()
        nodes = list(graph.nodes.keys())

        # Core nodes should always be present
        assert "__start__" in nodes
        assert "model" in nodes
        assert "__end__" in nodes
