"""Typer CLI for Deep Agent Lab research.

Non-interactive by default and automation-friendly:
- JSON mode emits parseable JSON without banners or logs.
- all-formats mode has deterministic delimiters.
- File outputs stay under ``RESEARCH_OUTPUT_DIR``.
- Every run emits a stable run ID for traceability.

Fulfills:
    VAL-CLI-001 through VAL-CLI-034 (CLI surface assertions)
    VAL-CROSS-004 - CLI runs create local Langfuse traces
    VAL-CLI-020  - CLI creates local Langfuse trace evidence
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any

import typer

from deep_agent_lab.config import SecretStr, Settings, load_settings
from deep_agent_lab.research_service import (
    _resolve_output_path,
    run_research,
    write_output_files,
)
from deep_agent_lab.schemas import ResearchResult
from deep_agent_lab.tracing import build_trace_metadata, create_langfuse_callback

_logger = logging.getLogger("deep_agent_lab.cli")

app = typer.Typer(
    name="deep-agent-lab",
    help="Deep Agent Lab — Web + Local Research Agent",
    no_args_is_help=True,
)

# ---------------------------------------------------------------------------
# Output format enum
# ---------------------------------------------------------------------------
OUTPUT_FORMATS = {"brief", "markdown", "json", "all"}

# Delimiter for all-formats mode
ALL_FORMATS_DELIMITER = "\n---\n"

# Validation mode defaults (bounded for cost control)
VALIDATION_MAX_TOKENS: int = 128
VALIDATION_TIMEOUT: int = 60


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _redact_error(error_msg: str, settings: Settings) -> str:
    """Remove any potential secret values from an error message.

    Iterates over known SecretStr fields on *settings* and replaces their
    plain-text values with ``[REDACTED]``.
    """
    redacted = error_msg
    try:
        for name in Settings.model_fields:
            val = getattr(settings, name, None)
            if isinstance(val, SecretStr):
                secret_text = val.get_secret_value()
                if secret_text and len(secret_text) > 4 and secret_text in redacted:
                    redacted = redacted.replace(secret_text, "[REDACTED]")
    except Exception:
        pass
    return redacted


def _validate_output_dir(output_dir: str, settings: Settings) -> str:
    """Validate and resolve the output directory, returning the validated name.

    Raises typer.Exit on invalid output directory.
    """
    configured_root = settings.research_output_dir
    if not configured_root:
        typer.echo(
            "Error: RESEARCH_OUTPUT_DIR is not configured. Cannot write files.",
            err=True,
        )
        raise typer.Exit(code=6)

    root_path = Path(configured_root).resolve()
    # Collapse redundant same-name nesting (e.g. RESEARCH_OUTPUT_DIR=./outputs
    # with --output-dir outputs) so files never land in outputs/outputs.
    out_path = _resolve_output_path(root_path, output_dir)

    # Ensure output_dir resolves under RESEARCH_OUTPUT_DIR (VAL-CLI-028)
    try:
        out_path.relative_to(root_path)
    except ValueError:
        typer.echo(
            "Error: Output directory must be a subdirectory of RESEARCH_OUTPUT_DIR.",
            err=True,
        )
        raise typer.Exit(code=6) from None

    # Reject traversal attempts in output_dir name before resolution
    cleaned = output_dir.replace("\\", "/")
    if ".." in cleaned.split("/") or cleaned.startswith("/"):
        typer.echo(
            "Error: Output directory must be a simple subdirectory name,"
            " not an absolute path or traversal.",
            err=True,
        )
        raise typer.Exit(code=6) from None

    return output_dir


def _setup_cli_langfuse_tracing(
    settings: Settings,
    query: str,
    run_id: str,
    local_root: str | None = None,
) -> Any | None:
    """Create a Langfuse callback handler for this CLI run (best-effort).

    VAL-CROSS-004: CLI runs create local Langfuse traces.
    Tracing failures must not fail the research run.
    """
    try:
        pk = settings.langfuse_public_key.get_secret_value()
        sk = settings.langfuse_secret_key.get_secret_value()
        if not pk or not sk:
            _logger.debug("Langfuse keys not configured — skipping CLI tracing")
            return None

        local_root_basename = os.path.basename(local_root) if local_root else None

        metadata = build_trace_metadata(
            interface="cli",
            query=query,
            request_id=run_id,
            local_root=local_root_basename,
            model=settings.openrouter_model,
        )

        return create_langfuse_callback(
            public_key=pk,
            secret_key=sk,
            host=settings.langfuse_host,
            user_id="cli",
            session_id=run_id,
            tags=["cli", "research"],
            trace_name=f"cli-research-{run_id[:8]}",
            metadata=metadata,
        )
    except Exception:
        _logger.warning(
            "Failed to create Langfuse callback — tracing will be skipped",
            exc_info=True,
        )
        return None


def _flush_langfuse_safely(handler: Any) -> None:
    """Flush Langfuse traces with best-effort safety."""
    try:
        flush_fn = getattr(handler, "flush", None)
        if flush_fn is not None:
            flush_fn()
    except Exception:
        _logger.warning("Failed to flush Langfuse traces", exc_info=True)


def _validate_local_root(local_root: str) -> None:
    """Validate the local-root override. Exits on failure."""
    root_path = Path(local_root).resolve()
    if not root_path.exists() or not root_path.is_dir():
        typer.echo(
            f"Error: Local root does not exist or is not a directory: {local_root}",
            err=True,
        )
        raise typer.Exit(code=4)

    # Reject if the path contains traversals in its specification
    cleaned = local_root.replace("\\", "/")
    if ".." in cleaned.split("/"):
        typer.echo(
            "Error: Local root override must not contain path traversal.",
            err=True,
        )
        raise typer.Exit(code=4)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
@app.command(name="research")
def research_command(
    query: str = typer.Argument(..., help="The research query or topic"),
    output_format: str = typer.Option(
        "all",
        "--format",
        "-f",
        help="Output format: brief, markdown, json, or all",
    ),
    output_dir: str | None = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Write output files to a subdirectory under RESEARCH_OUTPUT_DIR",
    ),
    local_root: str | None = typer.Option(
        None,
        "--local-root",
        help="Override RESEARCH_LOCAL_ROOT for this run",
    ),
    no_web: bool = typer.Option(
        False,
        "--no-web",
        help="Disable web research (local only)",
    ),
    no_local: bool = typer.Option(
        False,
        "--no-local",
        help="Disable local-file research (web only)",
    ),
    timeout: int = typer.Option(
        120,
        "--timeout",
        "-t",
        help="Agent timeout in seconds",
    ),
    validation: bool = typer.Option(
        False,
        "--validation",
        help="Bounded noninteractive validation mode for automated testing",
    ),
) -> None:
    """Run a research query using web and local sources.

    Generates a stable run ID for every invocation (VAL-CLI-031).
    Output and errors are always secret-safe (VAL-CLI-017).
    """
    run_id = str(uuid.uuid4())

    # ---- Phase 1: Input validation (all checks before any API calls) ----

    # VAL-CLI-032: Empty or whitespace query fails clearly
    if not query or not query.strip():
        typer.echo(
            "Error: Research query is required and must not be empty.",
            err=True,
        )
        raise typer.Exit(code=1)

    # VAL-CLI-004: Invalid output format fails before research
    fmt = output_format.lower()
    if fmt not in OUTPUT_FORMATS:
        typer.echo(
            f"Invalid output format: '{output_format}'."
            f" Valid formats: {', '.join(sorted(OUTPUT_FORMATS))}",
            err=True,
        )
        raise typer.Exit(code=1)

    # VAL-CLI-030: Conflicting flags fail before research
    if no_web and no_local:
        typer.echo(
            "Error: --no-web and --no-local cannot both be set."
            " At least one research source must be enabled.",
            err=True,
        )
        raise typer.Exit(code=5)

    # Load settings (may fail if .env missing)
    try:
        settings = load_settings()
    except Exception as exc:
        typer.echo(
            f"Configuration error: Failed to load settings ({type(exc).__name__})."
            " Check that required environment variables are set.",
            err=True,
        )
        raise typer.Exit(code=4) from exc

    # VAL-CLI-016: Missing credentials fail without leaking secrets
    _check_credentials(settings)

    # Validate local root (VAL-CLI-013, VAL-CLI-014)
    effective_root = local_root or settings.research_local_root
    if local_root:
        _validate_local_root(local_root)

    # Validate output dir upfront (VAL-CLI-028, VAL-CLI-030)
    if fmt not in ("brief", "markdown", "json", "all"):
        pass  # already caught above
    if output_dir:
        _validate_output_dir(output_dir, settings)

    # ---- Phase 2: Research execution ----

    # VAL-CLI-021: Bounded noninteractive validation mode
    effective_timeout = min(timeout, VALIDATION_TIMEOUT) if validation else timeout

    local_root_for_agent = effective_root if not no_local else None

    # VAL-CROSS-004 / VAL-CLI-020: Set up Langfuse tracing for this CLI run
    langfuse_handler = _setup_cli_langfuse_tracing(
        settings=settings,
        query=query,
        run_id=run_id,
        local_root=effective_root,
    )

    try:
        result = run_research(
            query=query,
            settings=settings,
            local_root=local_root_for_agent,
            enable_local=not no_local,
            timeout=effective_timeout,
            callbacks=[langfuse_handler] if langfuse_handler is not None else None,
        )
    except ValueError as exc:
        # Input/configuration errors (VAL-CLI-022)
        typer.echo(
            f"Validation error: {_redact_error(str(exc), settings)}",
            err=True,
        )
        # Still emit the run ID for traceability (VAL-CLI-031)
        typer.echo(f"Run ID: {run_id}", err=True)
        # Flush Langfuse traces even on failure
        if langfuse_handler is not None:
            _flush_langfuse_safely(langfuse_handler)
        raise typer.Exit(code=1) from exc
    except RuntimeError as exc:
        # Controlled agent/provider/tool failures (VAL-CLI-022, VAL-CLI-034)
        typer.echo(
            f"Research error: {_redact_error(str(exc), settings)}",
            err=True,
        )
        typer.echo(f"Run ID: {run_id}", err=True)
        # Flush Langfuse traces even on failure
        if langfuse_handler is not None:
            _flush_langfuse_safely(langfuse_handler)
        raise typer.Exit(code=2) from exc
    except Exception as exc:
        # Unexpected errors — still controlled (VAL-CLI-022)
        typer.echo(
            f"Unexpected error: {type(exc).__name__}",
            err=True,
        )
        typer.echo(f"Run ID: {run_id}", err=True)
        # Flush Langfuse traces even on failure
        if langfuse_handler is not None:
            _flush_langfuse_safely(langfuse_handler)
        raise typer.Exit(code=2) from exc

    # Flush Langfuse traces on success (VAL-CLI-020)
    if langfuse_handler is not None:
        _flush_langfuse_safely(langfuse_handler)

    # ---- Phase 3: Output ----

    # VAL-CLI-017: Verify no secrets in output before printing
    _verify_no_secrets_in_output(result, settings)

    # Print output based on format (VAL-CLI-026)
    _print_result(result, fmt, run_id, settings)

    # Write files if requested (VAL-CLI-010, VAL-CLI-027)
    if output_dir:
        try:
            files = write_output_files(result, output_dir, prefix=run_id[:8])
            # VAL-CLI-027: Clear manifest of written paths
            typer.echo(f"\nOutput files written (run {run_id[:8]}):")
            for f in files:
                typer.echo(f"  {f}")
        except (ValueError, OSError) as exc:
            # VAL-CLI-023: controlled file output errors
            typer.echo(
                f"File output error: {_redact_error(str(exc), settings)}",
                err=True,
            )
            raise typer.Exit(code=3) from exc


@app.command(name="version")
def version_command() -> None:
    """Print the version."""
    from deep_agent_lab import __version__

    typer.echo(f"deep-agent-lab {__version__}")


# ---------------------------------------------------------------------------
# Credential check
# ---------------------------------------------------------------------------
def _check_credentials(settings: Settings) -> None:
    """Check that required credentials are present without printing them.

    VAL-CLI-016: Missing credentials fail without leaking secrets.
    """
    missing: list[str] = []
    try:
        or_key = settings.openrouter_api_key.get_secret_value()
        if not or_key.strip():
            missing.append("OPENROUTER_API_KEY")
    except Exception:
        missing.append("OPENROUTER_API_KEY")

    try:
        exa_key = settings.exa_api_key.get_secret_value()
        if not exa_key.strip():
            missing.append("EXA_API_KEY")
    except Exception:
        missing.append("EXA_API_KEY")

    if missing:
        typer.echo(
            f"Configuration error: Missing required credentials ({', '.join(missing)})."
            " Check your .env file.",
            err=True,
        )
        raise typer.Exit(code=4)


# ---------------------------------------------------------------------------
# Secret safety
# ---------------------------------------------------------------------------
def _verify_no_secrets_in_output(result: ResearchResult, settings: Settings) -> None:
    """Scan output for accidentally leaked secrets and fail closed if found.

    VAL-CLI-017: Successful runs do not leak secrets.
    This is a defense-in-depth check — the research service should already
    prevent leaks, but this provides an additional safety net. If secrets
    are detected in output, the CLI fails immediately without printing
    any result content, so the secrets are never displayed to the user.

    Raises:
        typer.Exit(code=2): If any secret value is found in the output.
    """
    try:
        secret_values = {
            settings.openrouter_api_key.get_secret_value(),
            settings.exa_api_key.get_secret_value(),
            settings.langfuse_public_key.get_secret_value(),
            settings.langfuse_secret_key.get_secret_value(),
        }
    except Exception:
        return

    # Collect all output text
    output_texts = [result.brief_answer.text, result.markdown_report, result.json_dossier]
    for source in result.sources:
        output_texts.extend([source.snippet, source.title or "", source.url or ""])

    combined = "\n".join(output_texts)

    for secret in secret_values:
        if secret and len(secret) > 6 and secret in combined:
            # Fail closed: never print output containing detected secrets.
            # The research service should have prevented this, but if it
            # didn't, we refuse to display compromised output.
            typer.echo(
                "Error: Secret detection triggered — refusing to print output"
                " that contains credential material."
                " This is a safety guardrail; the research result will not"
                " be displayed.",
                err=True,
            )
            raise typer.Exit(code=2)


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------
def _print_result(result: ResearchResult, fmt: str, run_id: str, settings: Settings | None) -> None:
    """Print the research result in the requested format.

    VAL-CLI-026: Output modes control stdout shape.
    VAL-CLI-031: Every format emits or includes the run ID.
    """
    source_ids = [s.model_dump() for s in result.sources]

    if fmt == "brief":
        # VAL-CLI-005: Brief format with answer, sources, run ID
        typer.echo(f"[Run ID: {run_id[:8]}]")
        typer.echo(result.brief_answer.text)
        if result.brief_answer.cited_source_ids:
            typer.echo(f"Sourced from: {', '.join(result.brief_answer.cited_source_ids)}")

    elif fmt == "markdown":
        # VAL-CLI-006: Markdown with run ID header, cited report
        typer.echo(f"> Run ID: {run_id[:8]}")
        typer.echo("")
        typer.echo(result.markdown_report)

    elif fmt == "json":
        # VAL-CLI-007: Parseable JSON only, no banners or logs
        output = {
            "run_id": run_id,
            "brief_answer": result.brief_answer.model_dump(),
            "sources": source_ids,
            "markdown_report": result.markdown_report,
            "json_dossier": json.loads(result.json_dossier),
        }
        typer.echo(json.dumps(output, indent=2))

    elif fmt == "all":
        # VAL-CLI-008: All formats with deterministic delimiters
        typer.echo(f"Request ID: {run_id}")
        typer.echo(ALL_FORMATS_DELIMITER)

        typer.echo("=== BRIEF ANSWER ===")
        typer.echo(result.brief_answer.text)
        if result.brief_answer.cited_source_ids:
            typer.echo(f"Sourced from: {', '.join(result.brief_answer.cited_source_ids)}")

        typer.echo(ALL_FORMATS_DELIMITER)

        typer.echo("=== MARKDOWN REPORT ===")
        typer.echo(result.markdown_report)

        typer.echo(ALL_FORMATS_DELIMITER)

        typer.echo("=== JSON DOSSIER ===")
        output = {
            "run_id": run_id,
            "brief_answer": result.brief_answer.model_dump(),
            "sources": source_ids,
            "markdown_report": result.markdown_report,
            "json_dossier": json.loads(result.json_dossier),
        }
        typer.echo(json.dumps(output, indent=2))


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    """Entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()
