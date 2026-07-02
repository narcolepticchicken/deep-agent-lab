"""Deep Agents / LangGraph research coordinator.

Constructs a research agent with web, local-file, and synthesis subagents.
Uses the OpenRouter model configured via ``OPENROUTER_MODEL`` (default
``openai/gpt-4o-mini``).

Fulfills:
    VAL-CORE-007  - Real OpenRouter LLM use
    VAL-CORE-013  - Deep Agents and LangGraph orchestration are used
    VAL-CORE-022  - Deep Agents planning and role delegation are exercised
    VAL-CORE-023  - OpenRouter request contract is bounded and correct
"""

from __future__ import annotations

from typing import Any

from deepagents import SubAgent, create_deep_agent

from deep_agent_lab.config import DEFAULT_OPENROUTER_MODEL

# ---------------------------------------------------------------------------
# Agent system prompt
# ---------------------------------------------------------------------------
RESEARCH_COORDINATOR_PROMPT: str = """\
You are a thorough research coordinator. Your job is to research a query using
both web search and local file search, then produce a well-cited synthesis.

## Process
1. **Plan**: First, use `write_todos` to plan your research steps.
2. **Delegate**: Use the `task` tool to delegate work to subagents:
   - `web-researcher`: for web search and retrieval
   - `local-researcher`: for searching local files
   - `synthesis-checker`: for verifying citations and cross-referencing sources
3. **Synthesize**: After gathering evidence, compile a comprehensive answer.

## Output Requirements
After your research is complete, provide your final output in this exact format:

### BRIEF ANSWER
[A concise answer in 1-3 sentences, citing source IDs like [web-1], [local-1]]

### FINDINGS
- [Finding 1 with source citations]
- [Finding 2 with source citations]

### SOURCES
- List each source by its ID (web-1, local-1, etc.) with a brief description

### GAPS AND UNCERTAINTIES
- [Any gaps or limitations in the research]

### METHODOLOGY
[Brief description of how the research was conducted]

## Rules
- Always cite sources using their normalized IDs like [web-1] or [local-1].
- Never fabricate citations or sources. If you don't know, say so.
- Prioritize factual accuracy over comprehensiveness.
- Keep responses focused and relevant to the query.
"""

# ---------------------------------------------------------------------------
# Subagent definitions
# ---------------------------------------------------------------------------
WEB_RESEARCHER_PROMPT: str = """\
You are a web research specialist. Your job is to search the web for information
relevant to the user's query.

## Tools
- Use `exa_web_search` to find relevant web pages.
- Use `exa_get_contents` to retrieve full text of promising pages.

## Output Format
Return your findings as structured text:
```
WEB FINDINGS
- [Title of finding] (source: [URL])
  Key details...
```
Always include URLs for every piece of information you provide.
"""

LOCAL_RESEARCHER_PROMPT: str = """\
You are a local file research specialist. Your job is to search local documents
for information relevant to the user's query.

## Tools
- Use `list_allowed_files` to see what files are available.
- Use `local_search` to find information in local files.
- Use `read_local_file` to read specific files.

## Output Format
Return your findings as structured text:
```
LOCAL FINDINGS
- [Title of finding] (source: [file path])
  Key details...
```
Always cite the specific file and provide relevant snippets.
"""

SYNTHESIS_CHECKER_PROMPT: str = """\
You are a synthesis and verification specialist. Your job is to:

1. Review the findings from web and local research
2. Cross-reference and verify consistency
3. Check that all citations are valid
4. Identify any gaps or contradictions

## Output Format
```
SYNTHESIS CHECK
- Verified citations: [list of verified source IDs]
- Gaps identified: [list]
- Contradictions: [list]
- Overall confidence: [high/medium/low with explanation]
```
"""


# ---------------------------------------------------------------------------
# Agent construction
# ---------------------------------------------------------------------------
def build_research_agent(
    model: Any | None = None,
    tools: list[Any] | None = None,
) -> Any:
    """Build the Deep Agents research coordinator.

    Args:
        model: Optional pre-configured model. If None, falls back to
               ``openrouter:{DEFAULT_OPENROUTER_MODEL}``. Callers should pass
               the configured model so the agent uses ``OPENROUTER_MODEL``.
        tools: Optional list of tools. If None, no tools are registered
               (caller must pass them).

    Returns:
        A compiled LangGraph ``CompiledStateGraph`` ready for invocation.
    """
    model_spec: Any = model if model is not None else f"openrouter:{DEFAULT_OPENROUTER_MODEL}"

    # Define subagents for role-specific delegation (VAL-CORE-022)
    subagents: list[SubAgent] = [
        SubAgent(
            name="web-researcher",
            description=(
                "Search the web for information using Exa. Use for factual"
                " questions, current events, or topics requiring external knowledge."
            ),
            system_prompt=WEB_RESEARCHER_PROMPT,
        ),
        SubAgent(
            name="local-researcher",
            description=(
                "Search local files and documents. Use for questions that may be"
                " answered by the local corpus or fixture files."
            ),
            system_prompt=LOCAL_RESEARCHER_PROMPT,
        ),
        SubAgent(
            name="synthesis-checker",
            description=(
                "Verify research findings, cross-reference sources, check"
                " citation validity, and identify gaps. Use after research is complete."
            ),
            system_prompt=SYNTHESIS_CHECKER_PROMPT,
        ),
    ]

    agent = create_deep_agent(
        model=model_spec,
        tools=tools or [],
        subagents=subagents,
        system_prompt=RESEARCH_COORDINATOR_PROMPT,
    )

    return agent


def build_research_tools(
    exa_api_key: str,
    local_root: str | None = None,
) -> list[Any]:
    """Build the complete tool set for the research agent.

    Args:
        exa_api_key: Exa API key for web search tools.
        local_root: Optional local root path. Local tools are added only if set.

    Returns:
        List of LangChain tools.
    """
    from deep_agent_lab.tools.exa_tools import (
        create_exa_get_contents_tool,
        create_exa_search_tool,
    )

    tools: list[Any] = [
        create_exa_search_tool(exa_api_key),
        create_exa_get_contents_tool(exa_api_key),
    ]

    if local_root:
        tools.extend(_build_local_tools(local_root))

    return tools


def _build_local_tools(local_root: str) -> list[Any]:
    """Build local-file research tools as LangChain tools.

    Args:
        local_root: Absolute path to the local research root directory.
    """
    from langchain_core.tools import tool

    from deep_agent_lab.tools.local_files import (
        list_allowed_files,
        local_search,
        read_local_file,
    )

    # Capture root_path in closure so each tool instance uses the
    # correct root (respecting --local-root CLI overrides).
    root_path = local_root

    @tool
    def list_allowed_files_tool() -> str:
        """List all available local files that can be searched.

        Returns a list of file paths (root-relative) that are safe to read.
        """
        import json
        from pathlib import Path

        try:
            files = list_allowed_files(Path(root_path))
            return json.dumps(
                {
                    "status": "success",
                    "count": len(files),
                    "files": files[:50],  # bounded output
                }
            )
        except Exception as exc:
            return json.dumps(
                {
                    "status": "error",
                    "error": f"Failed to list files: {type(exc).__name__}",
                }
            )

    @tool
    def local_search_tool(query: str) -> str:
        """Search local files for a query string.

        Searches all allowed local files under the research root and returns
        matching snippets with file paths.

        Args:
            query: The search string to look for in local files.
        """
        import json
        from pathlib import Path

        try:
            results = local_search(Path(root_path), query)
            return json.dumps(
                {
                    "status": "success",
                    "query": query,
                    "count": len(results),
                    "results": [
                        {
                            "path": r.path,
                            "snippet": r.snippet[:500],
                        }
                        for r in results
                    ],
                }
            )
        except Exception as exc:
            return json.dumps(
                {
                    "status": "error",
                    "query": query,
                    "error": f"Local search failed: {type(exc).__name__}",
                }
            )

    @tool
    def read_local_file_tool(path: str) -> str:
        """Read a specific local file.

        Returns the contents of a file under the research root.

        Args:
            path: The root-relative path to the file to read.
        """
        import json
        from pathlib import Path

        try:
            result = read_local_file(Path(root_path), path)
            return json.dumps(
                {
                    "status": "success",
                    "path": result.path,
                    "content": result.content[:2000],
                    "snippet": result.snippet[:1000],
                }
            )
        except Exception as exc:
            return json.dumps(
                {
                    "status": "error",
                    "path": path,
                    "error": f"Failed to read file: {type(exc).__name__}",
                }
            )

    return [
        list_allowed_files_tool,
        local_search_tool,
        read_local_file_tool,
    ]
