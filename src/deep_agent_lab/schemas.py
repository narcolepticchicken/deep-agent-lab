"""Stable Pydantic output schemas shared by CLI, API, tests, and validators."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


# ---------------------------------------------------------------------------
# ResearchSource
# ---------------------------------------------------------------------------
class ResearchSource(BaseModel):
    """A single research source (web page or local file).

    VAL-CORE-003: Source IDs are normalized, stable, and unique within a result.
    """

    id: str = Field(
        ...,
        description="Normalized source identifier, e.g. 'web-1' or 'local-3'",
        pattern=r"^(web|local)-\d+$",
    )
    kind: Literal["web", "local_file"] = Field(
        ...,
        description="Source kind: web or local_file",
    )
    title: str | None = Field(
        default=None,
        description="Source title (or None as safe fallback)",
    )
    url: str | None = Field(
        default=None,
        description="URL for web sources",
    )
    path: str | None = Field(
        default=None,
        description="Root-relative path for local_file sources",
    )
    snippet: str = Field(
        ...,
        description="Relevant text snippet from the source",
    )
    retrieved_at: str = Field(
        ...,
        description="ISO-8601 timestamp of retrieval",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional retrieval metadata (scores, tokens, etc.)",
    )


# ---------------------------------------------------------------------------
# BriefAnswer
# ---------------------------------------------------------------------------
class BriefAnswer(BaseModel):
    """Concise answer with explicit source citations.

    VAL-CORE-005: The brief answer cites sources by normalized source ID.
    """

    text: str = Field(
        ...,
        description="Concise answer text",
        min_length=1,
    )
    cited_source_ids: list[str] = Field(
        default_factory=list,
        description="Normalized source IDs that support this answer",
    )


# ---------------------------------------------------------------------------
# ResearchDossier
# ---------------------------------------------------------------------------
class ResearchDossier(BaseModel):
    """Structured JSON research dossier.

    VAL-CORE-019: Contains query, brief answer, normalized sources, findings,
    gaps/uncertainties, methodology/provenance, and provider/model metadata.
    """

    query: str = Field(..., description="The research query", min_length=1)
    brief_answer: str = Field(..., description="Concise answer text")
    normalized_sources: list[ResearchSource] = Field(
        default_factory=list,
        description="All normalized sources used in the research",
    )
    findings: list[str] = Field(
        default_factory=list,
        description="Evidence-backed findings from the research",
    )
    gaps_uncertainties: list[str] = Field(
        default_factory=list,
        description="Identified gaps or uncertainties in the research",
    )
    methodology: str = Field(
        ...,
        description="Description of research methodology",
    )
    provider: str = Field(
        ...,
        description="LLM provider used (e.g. 'openrouter')",
    )
    model: str = Field(
        ...,
        description="Model identifier used (e.g. 'openai/gpt-4o-mini')",
    )


# ---------------------------------------------------------------------------
# ResearchResult
# ---------------------------------------------------------------------------
class ResearchResult(BaseModel):
    """Top-level research result returned by CLI, API, and integration tests.

    VAL-CORE-001: Stable schema with brief_answer, sources, markdown_report,
    and json_dossier.
    VAL-CORE-026: json_dossier is a JSON string that can be parsed exactly once.
    """

    brief_answer: BriefAnswer = Field(
        ...,
        description="Concise answer with source citations",
    )
    sources: list[ResearchSource] = Field(
        default_factory=list,
        description="All normalized source records",
    )
    markdown_report: str = Field(
        ...,
        description="Full cited Markdown research report",
        min_length=1,
    )
    json_dossier: str = Field(
        ...,
        description=(
            "JSON-serialized ResearchDossier string. Parse once with json.loads() "
            "to obtain the structured dossier dict."
        ),
        min_length=1,
    )


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def validate_source_ids_consistent(result: ResearchResult) -> list[str]:
    """Check that all cited source IDs exist in the source list.

    Returns a list of orphan citation IDs (empty = consistent).

    VAL-CORE-003 / VAL-CORE-005: citations must reference existing normalized
    source IDs.
    """
    source_id_set = {s.id for s in result.sources}
    orphans: list[str] = []
    # brief answer citations
    for cid in result.brief_answer.cited_source_ids:
        if cid not in source_id_set:
            orphans.append(cid)
    # dossier citations (parsed from json_dossier)
    import json

    try:
        dossier = json.loads(result.json_dossier)
        for src in dossier.get("normalized_sources", []):
            sid = src.get("id", "")
            if sid and sid not in source_id_set:
                # dossier contains sources not in result.sources
                orphans.append(f"dossier:{sid}")
    except (json.JSONDecodeError, TypeError):
        orphans.append("dossier:invalid-json")
    return orphans


def markdown_has_required_sections(report: str) -> dict[str, bool]:
    """Check that a Markdown report contains the five required sections.

    VAL-CORE-020: concise answer/summary, evidence-backed findings,
    sources/references, gaps/uncertainties, methodology/provenance.
    """
    report_lower = report.lower()
    return {
        "answer_summary": any(
            tag in report_lower for tag in ("## summary", "## answer", "## concise answer")
        )
        or "answer" in report_lower,
        "findings": any(
            tag in report_lower for tag in ("## findings", "## evidence", "## evidence-backed")
        ),
        "sources_references": any(tag in report_lower for tag in ("## sources", "## references")),
        "gaps_uncertainties": any(tag in report_lower for tag in ("## gaps", "## uncertainties")),
        "methodology": any(tag in report_lower for tag in ("## methodology", "## provenance")),
    }


# ---------------------------------------------------------------------------
# API request / response schemas
# ---------------------------------------------------------------------------


class ResearchRequest(BaseModel):
    """Public API request schema for ``POST /research``.

    VAL-API-003: rejects missing, empty, non-string, or invalid queries.
    VAL-API-012: unknown/unsafe fields are rejected (``extra = "forbid"``).
    VAL-API-013: request size and limits are enforced.
    VAL-API-020: public contract is documented and validatable.
    VAL-API-021: security-sensitive unknown fields are rejected.
    """

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        description="The research query or topic",
        min_length=1,
        max_length=10000,
    )
    local_root: str | None = Field(
        default=None,
        description="Optional override for RESEARCH_LOCAL_ROOT",
        max_length=1024,
    )
    enable_local: bool = Field(
        default=True,
        description="Whether to enable local-file research",
    )
    max_tokens: int = Field(
        default=2048,
        description="Maximum LLM tokens per request",
        ge=16,
        le=8192,
    )
    timeout: int = Field(
        default=120,
        description="Request timeout in seconds",
        ge=5,
        le=300,
    )

    @model_validator(mode="after")
    def _validate_safe_local_root(self) -> ResearchRequest:
        """Reject traversal/unsafe local_root values (VAL-CROSS-013).

        Matches CLI local-root safety: absolute paths and traversal
        patterns (``..``) are rejected with a controlled 4xx validation
        error before any research is performed.
        """
        root = self.local_root
        if root is None:
            return self

        # Normalize path separators for consistent traversal detection
        cleaned = root.replace("\\", "/")

        # Reject traversal in path components
        parts = cleaned.split("/")
        if ".." in parts:
            raise ValueError(
                "local_root must not contain path traversal ('..')."
            )

        # Reject absolute paths (they bypass the configured root)
        if cleaned.startswith("/") or (
            len(root) >= 2 and root[1] == ":" and root[2] in ("\\", "/")
        ):
            raise ValueError(
                "local_root must be relative to RESEARCH_LOCAL_ROOT,"
                " not an absolute path."
            )

        # Reject empty path components that could resolve to root
        if "" in parts:
            raise ValueError("local_root must not contain empty path components.")

        return self


class HealthResponse(BaseModel):
    """Response schema for ``GET /health``.

    VAL-API-001: non-secret, stable JSON shape.
    VAL-API-010: lightweight and side-effect free.
    """

    status: str = Field(default="ok", description="Service health status")
    version: str = Field(..., description="Service version string")
    timestamp: str = Field(
        ...,
        description="ISO-8601 timestamp of the health check",
    )


class ErrorDetail(BaseModel):
    """Structured error detail returned by the API.

    VAL-API-007: safe, redacted diagnostics.
    VAL-API-016: stable shape with code, message, request_id.
    """

    code: str = Field(..., description="Machine-readable error code")
    message: str = Field(..., description="Human-readable error message (redacted)")
    request_id: str | None = Field(
        default=None,
        description="Request correlation ID for debugging",
    )


class ErrorResponse(BaseModel):
    """Top-level error response envelope."""

    error: ErrorDetail = Field(..., description="Error details")
