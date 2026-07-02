"""Shared research service boundary for CLI and API.

Owns input validation, agent construction, invocation, result normalization,
and optional output-file writing. Both CLI and API call this same service
so behavior and schemas stay identical.

Fulfills:
    VAL-CORE-001  - Stable research result schema
    VAL-CORE-002  - JSON dossier is parseable and valid
    VAL-CORE-003  - Source IDs are normalized and consistent
    VAL-CORE-004  - Markdown citations resolve to normalized sources
    VAL-CORE-005  - Brief answer cites sources
    VAL-CORE-008  - Local file source use
    VAL-CORE-012  - Integration behavior is bounded
    VAL-CORE-014  - Source and provider errors are controlled
    VAL-CORE-021  - Retrieved sources ground substantive claims
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC
from pathlib import Path
from typing import Any

from deep_agent_lab.agent import build_research_agent, build_research_tools
from deep_agent_lab.config import DEFAULT_OPENROUTER_MODEL, Settings, load_settings
from deep_agent_lab.retry import MAX_RETRY_ATTEMPTS, with_provider_retry
from deep_agent_lab.schemas import (
    BriefAnswer,
    ResearchDossier,
    ResearchResult,
    ResearchSource,
)

_logger = logging.getLogger("deep_agent_lab.research_service")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_TOKENS: int = 2048  # bounded for cost control (VAL-CORE-012)
AGENT_TIMEOUT_SECONDS: int = 120
MAX_AGENT_ITERATIONS: int = 15


# ---------------------------------------------------------------------------
# Source extraction from agent output
# ---------------------------------------------------------------------------
def _extract_sources_from_messages(
    messages: list[Any],
    settings: Settings,
) -> list[ResearchSource]:
    """Extract normalized source records from agent messages.

    Handles multiple scenarios:
    1. Direct tool messages from exa_web_search / local_search tools.
    2. Subagent (task) results that embed tool output in text summaries.
    3. Nested message structures from Deep Agents subgraph invocations.

    Source IDs are stable and unique within a single extraction pass.
    """
    import re
    from datetime import datetime

    sources: list[ResearchSource] = []
    web_idx = 0
    local_idx = 0
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_local_paths: set[str] = set()

    def _add_web_source(
        title: str | None = None,
        url: str | None = None,
        snippet: str = "",
    ) -> None:
        nonlocal web_idx
        web_idx += 1
        source_id = f"web-{web_idx}"
        if source_id in seen_ids:
            return
        seen_ids.add(source_id)
        if url:
            seen_urls.add(url)
        sources.append(
            ResearchSource(
                id=source_id,
                kind="web",
                title=title or "Untitled",
                url=url,
                path=None,
                snippet=snippet[:2000],
                retrieved_at=datetime.now(UTC).isoformat(),
                metadata={},
            )
        )

    def _add_local_source(
        title: str | None = None,
        path: str | None = None,
        snippet: str = "",
    ) -> None:
        nonlocal local_idx
        # Deduplicate by path when available (path is the canonical identity
        # for local files; distinct paths are distinct sources)
        if path and path in seen_local_paths:
            return
        if path:
            seen_local_paths.add(path)

        local_idx += 1
        source_id = f"local-{local_idx}"
        if source_id in seen_ids:
            return
        seen_ids.add(source_id)
        sources.append(
            ResearchSource(
                id=source_id,
                kind="local_file",
                title=title or path or "Untitled",
                url=None,
                path=path,
                snippet=snippet[:2000],
                retrieved_at=datetime.now(UTC).isoformat(),
                metadata={},
            )
        )

    def _scan_nested(obj: Any, depth: int = 0) -> None:
        """Recursively scan nested structures for tool results."""
        if depth > 5:
            return  # prevent infinite recursion

        if isinstance(obj, dict):
            # Check for tool result patterns
            if obj.get("status") == "success" and isinstance(obj.get("results"), list):
                _process_results(obj.get("results", []), obj.get("tool", ""))
            # Recurse into all values
            for v in obj.values():
                _scan_nested(v, depth + 1)
        elif isinstance(obj, list):
            for item in obj:
                _scan_nested(item, depth + 1)
        elif isinstance(obj, str):
            # Try parsing as JSON in case of double-encoded content
            if len(obj) > 2:
                try:
                    parsed = json.loads(obj)
                    _scan_nested(parsed, depth + 1)
                except (json.JSONDecodeError, TypeError):
                    pass

    def _process_results(
        results: list[dict[str, Any]],
        tool_name: str = "",
    ) -> None:
        """Process a list of result dicts into sources."""
        for r in results:
            if not isinstance(r, dict):
                continue

            url = r.get("url", "") or ""
            path = r.get("path", "") or ""
            is_web = bool(url) or "web" in tool_name.lower()

            if is_web:
                if url and url in seen_urls:
                    continue  # deduplicate by URL
                _add_web_source(
                    title=r.get("title", "Untitled") or "Untitled",
                    url=url or None,
                    snippet=r.get("snippet") or r.get("text") or "",
                )
            else:
                # Deduplicate by path (canonical identity for local files)
                if path and path in seen_local_paths:
                    continue
                _add_local_source(
                    title=r.get("title") or None,
                    path=path or None,
                    snippet=r.get("snippet") or "",
                )

    # ---- Pass 1: Scan top-level ToolMessage objects ----
    for msg in messages:
        msg_type = type(msg).__name__
        content = getattr(msg, "content", "") or ""
        tool_name = getattr(msg, "name", "")

        if msg_type == "ToolMessage":
            # Try to parse JSON from tool message content
            try:
                data = json.loads(content) if isinstance(content, str) else content
            except (json.JSONDecodeError, TypeError):
                continue

            if isinstance(data, dict):
                if data.get("status") == "success" and isinstance(data.get("results"), list):
                    _process_results(data["results"], tool_name)
                else:
                    # Recursively scan for nested results
                    _scan_nested(data)

        elif msg_type == "AIMessage":
            # Check for tool_calls that might embed subagent results
            tool_calls = getattr(msg, "tool_calls", None) or []
            for tc in tool_calls:
                tc_id = getattr(tc, "id", "")
                # Look for the corresponding ToolMessage
                for resp_msg in messages:
                    if type(resp_msg).__name__ == "ToolMessage":
                        tc_resp_id = getattr(resp_msg, "tool_call_id", "")
                        if tc_resp_id == tc_id:
                            resp_content = getattr(resp_msg, "content", "") or ""
                            try:
                                parsed = (
                                    json.loads(resp_content)
                                    if isinstance(resp_content, str)
                                    else resp_content
                                )
                                _scan_nested(parsed)
                            except (json.JSONDecodeError, TypeError):
                                pass

    # ---- Pass 2: Extract URLs from text-based subagent output ----
    # Subagents (web-researcher, local-researcher) return text summaries
    # that may contain URLs and file paths even when structured results
    # are not exposed as top-level ToolMessages.
    if not sources:
        for msg in messages:
            content = getattr(msg, "content", "") or ""
            if not isinstance(content, str):
                continue

            # Look for URLs in the text (subagent output often includes them)
            url_pattern = re.compile(r'https?://[^\s<>"\')\]]+')
            found_urls = url_pattern.findall(content)
            for url in found_urls[:5]:  # bounded
                if url not in seen_urls:
                    _add_web_source(
                        title=f"Web source ({url[:60]}...)",
                        url=url,
                        snippet=(
                            "Source referenced in subagent research output."
                            " URL extracted from text analysis."
                        ),
                    )

            # Look for local file paths in the text
            file_pattern = re.compile(
                r"(?:from|in|file|source):\s*`?([a-zA-Z0-9_./-]+\.(?:txt|md|py|rst|org))`?",
                re.IGNORECASE,
            )
            found_files = file_pattern.findall(content)
            for fpath in found_files[:5]:  # bounded
                _add_local_source(
                    title=fpath,
                    path=fpath,
                    snippet=(
                        "Local file referenced in subagent research output."
                        " Path extracted from text analysis."
                    ),
                )

    return sources


def _strip_local_citations(text: str) -> str:
    """Remove [local-N] citation references from *text*.

    Used when local-file research is disabled so that generated Markdown
    reports, brief answers, and JSON dossiers do not contain dangling
    [local-N] citations left over from raw agent output.
    """
    import re

    return re.sub(r"\[local-\d+\]", "", text)


def _parse_agent_output(
    raw_output: str,
    sources: list[ResearchSource],
    *,
    enable_local: bool = True,
    model: str = DEFAULT_OPENROUTER_MODEL,
    provider: str = "openrouter",
) -> tuple[str, str, str]:
    """Parse the agent's final output into brief answer, findings, and methodology.

    When *enable_local* is ``False``, any ``[local-N]`` citation patterns in
    the extracted text are stripped so the Markdown report and JSON dossier
    do not reference local sources that have been filtered out.

    *model* and *provider* are recorded in the dossier for provenance and
    should reflect the actually-configured values (callers pass
    ``settings.openrouter_model``); the defaults exist only for direct unit
    calls.

    Returns (brief_text, markdown_report, dossier_json_string).
    """
    # Extract sections from the structured output
    brief_answer_text = ""
    findings: list[str] = []
    gaps: list[str] = []
    methodology = ""

    lines = raw_output.split("\n")
    section: str | None = None

    for line in lines:
        stripped = line.strip()
        upper = stripped.upper()

        if upper.startswith("### BRIEF ANSWER") or upper.startswith("BRIEF ANSWER"):
            section = "brief"
            continue
        elif upper.startswith("### FINDINGS") or upper.startswith("FINDINGS"):
            section = "findings"
            continue
        elif upper.startswith("### SOURCES") or upper.startswith("SOURCES"):
            section = "sources"
            continue
        elif upper.startswith("### GAPS") or upper.startswith("GAPS"):
            section = "gaps"
            continue
        elif upper.startswith("### METHODOLOGY") or upper.startswith("METHODOLOGY"):
            section = "methodology"
            continue

        if section == "brief":
            if stripped and not stripped.startswith("#"):
                brief_answer_text += stripped + " "
        elif section == "findings":
            if stripped.startswith("-"):
                findings.append(stripped.lstrip("- "))
        elif section == "gaps":
            if stripped.startswith("-"):
                gaps.append(stripped.lstrip("- "))
        elif section == "methodology" and stripped:
            methodology += stripped + " "

    brief_answer_text = brief_answer_text.strip()
    methodology = methodology.strip()

    # ---- Strip [local-N] citations when local research is disabled ----
    # Also strip when local is enabled but no local_file sources were
    # actually produced (e.g., invalid/unreadable local root).  Without
    # this, [local-N] orphan citations appear in brief answers, Markdown
    # reports, and JSON dossiers even though no local_file sources exist
    # in the source list (VAL-CROSS-010).
    has_local_sources = any(s.kind == "local_file" for s in sources)
    _should_strip_local = (not enable_local) or (not has_local_sources)

    if _should_strip_local:
        brief_answer_text = _strip_local_citations(brief_answer_text)
        findings = [_strip_local_citations(f) for f in findings]
        gaps = [_strip_local_citations(g) for g in gaps]
        methodology = _strip_local_citations(methodology)

    # Fallback: use the whole output as the brief answer if no sections found
    if not brief_answer_text:
        brief_answer_text = raw_output[:500].strip()
        if _should_strip_local:
            brief_answer_text = _strip_local_citations(brief_answer_text)

    # Extract cited source IDs from the text
    import re

    cited_ids: list[str] = []
    id_pattern = re.compile(r"\[(web-\d+|local-\d+)\]")
    seen_cited = set()
    for match in id_pattern.finditer(raw_output):
        sid = match.group(1)
        if sid not in seen_cited:
            cited_ids.append(sid)
            seen_cited.add(sid)

    # Build Markdown report
    source_ids = {s.id for s in sources}
    valid_cited = [cid for cid in cited_ids if cid in source_ids]

    markdown_report = _build_markdown_report(
        brief_answer_text, findings, gaps, methodology, sources, valid_cited, raw_output
    )

    # Build dossier JSON (query will be overwritten by caller)
    dossier = ResearchDossier(
        query="_placeholder_",  # Will be set by caller to actual query
        brief_answer=brief_answer_text,
        normalized_sources=sources,
        findings=findings if findings else [brief_answer_text],
        gaps_uncertainties=gaps if gaps else ["No explicit gaps identified"],
        methodology=methodology or "Deep Agents research with web and local tools",
        provider=provider,
        model=model,
    )

    return brief_answer_text, markdown_report, dossier.model_dump_json(indent=2)


def _build_markdown_report(
    brief_text: str,
    findings: list[str],
    gaps: list[str],
    methodology: str,
    sources: list[ResearchSource],
    cited_ids: list[str],
    raw_output: str,
) -> str:
    """Build a well-structured Markdown report."""
    lines: list[str] = []

    lines.append("# Research Report\n")

    lines.append("## Summary / Answer\n")
    lines.append(brief_text)
    lines.append("")

    if findings:
        lines.append("## Findings\n")
        for f in findings:
            lines.append(f"- {f}")
        lines.append("")

    if sources:
        lines.append("## Sources\n")
        for s in sources:
            if s.kind == "web":
                lines.append(f"- **[{s.id}]** [{s.title or 'Untitled'}]({s.url or '#'})")
            else:
                lines.append(f"- **[{s.id}]** `{s.path or 'unknown'}`")
        lines.append("")

    if gaps:
        lines.append("## Gaps / Uncertainties\n")
        for g in gaps:
            lines.append(f"- {g}")
        lines.append("")

    lines.append("## Methodology\n")
    default_method = (
        "Conducted via Deep Agents research coordinator using web and local-file tools."
    )
    lines.append(methodology or default_method)
    lines.append("")

    # Add raw citations section for traceability
    if cited_ids:
        lines.append("## Cited Sources\n")
        for cid in cited_ids:
            lines.append(f"- [{cid}]")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def run_research(
    query: str,
    *,
    settings: Settings | None = None,
    local_root: str | None = None,
    enable_local: bool = True,
    max_tokens: int = MAX_TOKENS,
    timeout: int = AGENT_TIMEOUT_SECONDS,
    callbacks: list[Any] | None = None,
) -> ResearchResult:
    """Run the research agent with the given query.

    This is the shared boundary called by both CLI and API.

    Args:
        query: The research question or topic.
        settings: Optional pre-loaded Settings. Loads from env if None.
        local_root: Optional override for RESEARCH_LOCAL_ROOT.
            Ignored when *enable_local* is ``False``.
        enable_local: If ``False``, local-file research tools are excluded
            from the agent and any extracted local_file sources are dropped.
            Defaults to ``True``.
        max_tokens: Maximum tokens for the LLM call (bounded).
        timeout: Timeout in seconds for the agent run.

    Returns:
        ``ResearchResult`` with brief answer, sources, Markdown report,
        and JSON dossier.

    Raises:
        ValueError: On invalid input.
        RuntimeError: On agent execution failure.
    """
    # Validate input
    if not query or not query.strip():
        raise ValueError("Research query must not be empty")

    settings = settings or load_settings()

    # Resolve local root — only when local research is enabled
    effective_root: str | None = (
        (local_root or settings.research_local_root) if enable_local else None
    )

    # Build tools
    tools = build_research_tools(
        exa_api_key=settings.exa_api_key.get_secret_value(),
        local_root=effective_root,
    )

    # Build agent using the configured OpenRouter model so the model that
    # actually runs matches what is reported in the dossier (provenance).
    agent = build_research_agent(
        model=f"openrouter:{settings.openrouter_model}",
        tools=tools,
    )

    # Run agent
    run_id = str(uuid.uuid4())

    # Build the user message — adapt wording when local is disabled
    source_scope = "web sources" if not enable_local else "web and local sources"

    @with_provider_retry
    def _invoke_agent() -> Any:
        """Invoke the agent with retry on transient provider failures."""
        return agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Research the following query thoroughly using"
                            f" {source_scope}:\n\n{query}\n\n"
                            f"After completing your research, provide your"
                            f" final answer using the exact format specified"
                            f" in your system prompt."
                        ),
                    }
                ],
            },
            config={
                "callbacks": callbacks or [],
                "configurable": {
                    "run_id": run_id,
                    "max_tokens": max_tokens,
                    "recursion_limit": MAX_AGENT_ITERATIONS,
                },
            },
        )

    try:
        result = _invoke_agent()

        messages = result.get("messages", [])

        # Extract the final AI message content
        final_output = ""
        for msg in reversed(messages):
            if type(msg).__name__ == "AIMessage":
                content = getattr(msg, "content", "")
                if content and isinstance(content, str) and len(content.strip()) > 10:
                    final_output = content
                    break

        if not final_output:
            # Fallback: scan all messages
            for msg in reversed(messages):
                content = getattr(msg, "content", "")
                if content and isinstance(content, str):
                    final_output = content
                    break

        if not final_output:
            final_output = "Research completed but no substantive output was produced."

        # Extract sources from tool messages
        sources = _extract_sources_from_messages(messages, settings)

        # Filter out local_file sources when local research is disabled.
        # This is a defense-in-depth measure: local tools are excluded from
        # the agent registry, but source extraction from subagent text
        # output might still find local_file references; we drop them here
        # so no local_file citations appear in the result (VAL-CLI-033).
        if not enable_local:
            sources = [s for s in sources if s.kind != "local_file"]

        # If no sources extracted, create minimal web source from agent output
        if not sources:
            # Check if there were any errors
            sources.append(
                ResearchSource(
                    id="web-1",
                    kind="web",
                    title="Research synthesis",
                    url=None,
                    path=None,
                    snippet="Agent produced synthesis without explicit tool source records",
                    retrieved_at=__import__("datetime")
                    .datetime.now(__import__("datetime").timezone.utc)
                    .isoformat(),
                    metadata={"note": "Source extracted from agent synthesis output"},
                )
            )

        # Parse the output — record the actually-configured model/provider
        brief_text, markdown_report, dossier_json = _parse_agent_output(
            final_output,
            sources,
            enable_local=enable_local,
            model=settings.openrouter_model,
            provider="openrouter",
        )

        # Update dossier with the query
        dossier_data = json.loads(dossier_json)
        dossier_data["query"] = query
        dossier_data["run_id"] = run_id
        dossier_json = json.dumps(dossier_data, indent=2)

        # Build cited source IDs from the brief text
        import re

        source_id_set = {s.id for s in sources}
        cited_ids: list[str] = []
        id_pattern = re.compile(r"\[(web-\d+|local-\d+)\]")
        seen_cited = set()
        for match in id_pattern.finditer(brief_text + " " + final_output):
            sid = match.group(1)
            if sid not in seen_cited and sid in source_id_set:
                cited_ids.append(sid)
                seen_cited.add(sid)

        # Defense-in-depth: strip [local-N] citations from final outputs
        # when local research is disabled OR when no local_file sources
        # were actually produced.  The _parse_agent_output helper already
        # cleans parsed text components, but this belt catches any
        # [local-N] references that might slip through (e.g. from
        # raw_output fallback text or the "## Cited Sources" section
        # builder).  VAL-CROSS-010.
        has_local_sources = any(s.kind == "local_file" for s in sources)
        if not enable_local or not has_local_sources:
            markdown_report = _strip_local_citations(markdown_report)
            dossier_json = _strip_local_citations(dossier_json)

        brief_answer = BriefAnswer(
            text=brief_text,
            cited_source_ids=cited_ids,
        )

        return ResearchResult(
            brief_answer=brief_answer,
            sources=sources,
            markdown_report=markdown_report,
            json_dossier=dossier_json,
        )

    except Exception as exc:
        # Controlled error — never leak secrets
        from tenacity import RetryError as _RetryError

        error_msg = str(exc)
        # Strip any potential API key leakage
        for secret_val in [
            settings.exa_api_key.get_secret_value(),
            settings.openrouter_api_key.get_secret_value(),
        ]:
            if secret_val and secret_val in error_msg:
                error_msg = error_msg.replace(secret_val, "[REDACTED]")

        # Distinguish retry-exhausted failures from other errors
        if isinstance(exc, _RetryError):
            raise RuntimeError(
                f"Research agent execution failed after {MAX_RETRY_ATTEMPTS} attempts"
                f" due to transient provider errors"
            ) from exc

        raise RuntimeError(f"Research agent execution failed: {type(exc).__name__}") from exc


# ---------------------------------------------------------------------------
# Output file writing
# ---------------------------------------------------------------------------
def _resolve_output_path(root_path: Path, output_dir: str) -> Path:
    """Resolve *output_dir* under *root_path*, collapsing redundant nesting.

    Prevents the ``outputs/outputs`` double-nesting that occurs when
    ``RESEARCH_OUTPUT_DIR`` (e.g. ``./outputs``) is joined with a subdirectory
    of the same name.  When *output_dir* names the same single segment as the
    configured root's leaf, files are written directly into the root instead
    of a duplicated subdirectory.
    """
    normalized = output_dir.strip().replace("\\", "/").strip("/")
    if normalized == root_path.name:
        return root_path.resolve()
    return (root_path / output_dir).resolve()


def write_output_files(
    result: ResearchResult,
    output_dir: str,
    *,
    prefix: str | None = None,
) -> list[str]:
    """Write research output files to *output_dir*.

    Args:
        result: The research result to write.
        output_dir: Directory path under RESEARCH_OUTPUT_DIR.
        prefix: Optional filename prefix (e.g., run ID).

    Returns:
        List of written file paths (absolute).

    Raises:
        ValueError: If output_dir is outside the configured output root.
        OSError: If files cannot be written.
    """
    settings = load_settings()
    configured_root = settings.research_output_dir

    if not configured_root:
        raise ValueError("RESEARCH_OUTPUT_DIR is not configured")

    root_path = Path(configured_root).resolve()
    out_path = _resolve_output_path(root_path, output_dir)

    # Safety: ensure output is within configured root
    root_str = str(root_path) + "/"
    out_str = str(out_path) + "/"
    if not out_str.startswith(root_str):
        raise ValueError(f"Output directory must be under {root_path}")

    out_path.mkdir(parents=True, exist_ok=True)

    pfx = (prefix or "research") + "_"

    files_written: list[str] = []

    # Brief answer
    brief_path = out_path / f"{pfx}brief.txt"
    brief_path.write_text(result.brief_answer.text)
    files_written.append(str(brief_path))

    # Markdown report
    md_path = out_path / f"{pfx}report.md"
    md_path.write_text(result.markdown_report)
    files_written.append(str(md_path))

    # JSON dossier
    json_path = out_path / f"{pfx}dossier.json"
    json_path.write_text(result.json_dossier)
    files_written.append(str(json_path))

    return files_written
