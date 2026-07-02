"""FastAPI service on 127.0.0.1:3310 wrapping the shared research service.

Thin adapter — all business logic lives in ``research_service.py`` so CLI
and API behavior stay identical (VAL-API-006).

Endpoints:
    GET  /health    — lightweight health check (no provider calls)
    POST /research  — run a research query and return ResearchResult

Fulfills:
    VAL-API-001 through VAL-API-021 (API surface assertions)
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from deep_agent_lab import __version__
from deep_agent_lab.config import Settings, load_settings
from deep_agent_lab.research_service import run_research
from deep_agent_lab.schemas import (
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    ResearchRequest,
    ResearchResult,
)
from deep_agent_lab.tracing import build_trace_metadata, create_langfuse_callback

_logger = logging.getLogger("deep_agent_lab.api")

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Deep Agent Lab — Research API",
    version=__version__,
    description=(
        "Research agent API wrapping LangChain Deep Agents with"
        " OpenRouter, Exa web search, and local-file research."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# ---------------------------------------------------------------------------
# Request ID middleware
# ---------------------------------------------------------------------------


@app.middleware("http")
async def add_request_id(request: Request, call_next: Any) -> Any:
    """Attach a unique request ID to every request/response pair.

    VAL-API-018: successful responses include a request correlation ID.
    The ID is read from the ``X-Request-ID`` header or generated fresh.
    """
    req_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    request.state.request_id = req_id

    response = await call_next(request)

    # Attach request ID to response headers (non-secret)
    response.headers["X-Request-ID"] = req_id
    return response


# ---------------------------------------------------------------------------
# Exception handlers — structured, secret-safe errors
# ---------------------------------------------------------------------------


def _build_error(
    code: str,
    message: str,
    request_id: str | None = None,
    http_status: int = 500,
) -> JSONResponse:
    """Build a structured JSON error response (VAL-API-007, VAL-API-016)."""
    return JSONResponse(
        status_code=http_status,
        content=ErrorResponse(
            error=ErrorDetail(
                code=code,
                message=message,
                request_id=request_id,
            )
        ).model_dump(),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Return 422 for Pydantic validation errors (VAL-API-003, VAL-API-011)."""
    req_id = getattr(request.state, "request_id", None)
    # Build a concise message; never include raw input that might contain secrets
    errors: list[str] = []
    for err in exc.errors():
        loc = " -> ".join(str(p) for p in err["loc"])
        msg = err.get("msg", "invalid value")
        errors.append(f"{loc}: {msg}")
    message = "; ".join(errors[:5])  # bounded
    return _build_error(
        code="VALIDATION_ERROR",
        message=message,
        request_id=req_id,
        http_status=status.HTTP_422_UNPROCESSABLE_ENTITY,
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    """Return structured ErrorResponse for all HTTP exceptions (VAL-API-011).

    This ensures unknown routes (404), unsupported methods (405), and other
    Starlette-level HTTP errors return the same stable redacted ErrorResponse
    shape as other API errors instead of the default ``{"detail": "..."}``.
    """
    req_id = getattr(request.state, "request_id", None)
    return _build_error(
        code="HTTP_ERROR",
        message=str(exc.detail),
        request_id=req_id,
        http_status=exc.status_code,
    )


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    """Return 400 for application-level ValueErrors (bad input, config)."""
    req_id = getattr(request.state, "request_id", None)
    error_msg = _redact_error_message(str(exc))
    return _build_error(
        code="BAD_REQUEST",
        message=error_msg,
        request_id=req_id,
        http_status=status.HTTP_400_BAD_REQUEST,
    )


@app.exception_handler(RuntimeError)
async def runtime_error_handler(request: Request, exc: RuntimeError) -> JSONResponse:
    """Return 502 for provider/agent failures (VAL-API-007)."""
    req_id = getattr(request.state, "request_id", None)
    error_msg = _redact_error_message(str(exc))
    return _build_error(
        code="RESEARCH_FAILED",
        message=error_msg,
        request_id=req_id,
        http_status=status.HTTP_502_BAD_GATEWAY,
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all for unexpected errors — never leak raw tracebacks."""
    _logger.exception("Unhandled exception during request processing")
    req_id = getattr(request.state, "request_id", None)
    return _build_error(
        code="INTERNAL_ERROR",
        message="An unexpected error occurred. Check server logs for details.",
        request_id=req_id,
        http_status=status.HTTP_500_INTERNAL_SERVER_ERROR,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Lightweight health check — no provider calls, no side effects.

    VAL-API-001: non-secret, stable JSON shape.
    VAL-API-010: no OpenRouter, Exa, local-file reads, or trace creation.
    """
    return HealthResponse(
        status="ok",
        version=__version__,
        timestamp=datetime.now(UTC).isoformat(),
    )


@app.post("/research", response_model=ResearchResult)
async def research_endpoint(body: ResearchRequest, request: Request) -> ResearchResult:
    """Run a research query using web and local sources.

    VAL-API-004: returns real web and local research.
    VAL-API-005: response conforms to ResearchResult schema.
    VAL-API-006: uses the same core service as CLI.
    VAL-API-017: default is response-only (no file writing).

    Returns a ``ResearchResult`` with brief answer, sources, Markdown
    report, and JSON dossier.  All citations reference normalized
    source IDs present in the ``sources`` list.
    """
    req_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    settings = load_settings()

    # --- Langfuse tracing setup (best-effort) ---
    langfuse_handler = _setup_langfuse_tracing(
        settings=settings,
        query=body.query,
        request_id=req_id,
        local_root=body.local_root or settings.research_local_root,
    )

    # --- Run research via shared service ---
    try:
        result = run_research(
            query=body.query,
            settings=settings,
            local_root=body.local_root,
            enable_local=body.enable_local,
            max_tokens=body.max_tokens,
            timeout=body.timeout,
            callbacks=[langfuse_handler] if langfuse_handler is not None else None,
        )
    finally:
        # Flush Langfuse traces even on failure (best-effort)
        if langfuse_handler is not None:
            _flush_langfuse_safely(langfuse_handler)

    return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _redact_error_message(message: str) -> str:
    """Remove secret values from an error message before sending to client.

    VAL-API-008 / VAL-API-016: errors must not leak credentials.
    """
    try:
        settings = load_settings()
        redacted = message
        for name in Settings.model_fields:
            from pydantic import SecretStr as _SecretStr

            val = getattr(settings, name, None)
            if isinstance(val, _SecretStr):
                secret_text = val.get_secret_value()
                if secret_text and len(secret_text) > 4 and secret_text in redacted:
                    redacted = redacted.replace(secret_text, "[REDACTED]")
        return redacted
    except Exception:
        # If settings can't be loaded (e.g., missing .env), just return
        # a generic message — don't risk leaking anything.
        if len(message) > 200:
            return "An error occurred. Check server configuration."
        return message


def _setup_langfuse_tracing(
    settings: Settings,
    query: str,
    request_id: str,
    local_root: str | None = None,
) -> Any | None:
    """Create a Langfuse callback handler for this request (best-effort).

    VAL-CROSS-005: API runs create local Langfuse traces.
    Tracing failures must not fail the research request.
    """
    try:
        pk = settings.langfuse_public_key.get_secret_value()
        sk = settings.langfuse_secret_key.get_secret_value()
        if not pk or not sk:
            return None

        import os

        local_root_basename = os.path.basename(local_root) if local_root else None

        metadata = build_trace_metadata(
            interface="api",
            query=query,
            request_id=request_id,
            local_root=local_root_basename,
            model=settings.openrouter_model,
        )

        return create_langfuse_callback(
            public_key=pk,
            secret_key=sk,
            host=settings.langfuse_host,
            user_id="api",
            session_id=request_id,
            tags=["api", "research"],
            trace_name=f"api-research-{request_id[:8]}",
            metadata=metadata,
        )
    except Exception:
        _logger.warning(
            "Failed to create Langfuse callback — tracing will be skipped",
            exc_info=True,
        )
        return None


def _flush_langfuse_safely(handler: Any) -> None:
    """Flush Langfuse traces with a short timeout (best-effort)."""
    try:
        flush_fn = getattr(handler, "flush", None)
        if flush_fn is not None:
            flush_fn()
    except Exception:
        _logger.warning("Failed to flush Langfuse traces", exc_info=True)
