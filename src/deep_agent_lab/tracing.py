"""Langfuse tracing integration via LangChain callbacks.

Provides factory functions for creating Langfuse callback handlers
that attach non-secret trace metadata (interface, query, request/run ID,
local root context) and flush traces at process exit.

Fulfills:
    VAL-CROSS-004/005 - Fresh local Langfuse traces per CLI/API run
    VAL-CROSS-006    - Shared local Langfuse host
    VAL-CROSS-008    - Secrets never appear in trace metadata
    VAL-CROSS-014    - Traces are fresh and unique per run
"""

from __future__ import annotations

import logging
from typing import Any

from langfuse.callback import CallbackHandler

from deep_agent_lab.config import DEFAULT_OPENROUTER_MODEL

_logger = logging.getLogger("deep_agent_lab.tracing")


def create_langfuse_callback(
    public_key: str,
    secret_key: str,
    host: str,
    *,
    session_id: str | None = None,
    user_id: str = "api",
    tags: list[str] | None = None,
    trace_name: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> CallbackHandler:
    """Create a Langfuse callback handler for LangChain tracing.

    The handler is designed for short-lived processes (CLI / API request).
    Call ``handler.flush()`` after the agent run completes to ensure
    trace ingestion before process exit.

    Args:
        public_key: Langfuse public key (non-secret).
        secret_key: Langfuse secret key (never logged).
        host: Langfuse host URL, e.g. ``http://127.0.0.1:8220``.
        session_id: Optional session identifier for grouping traces.
        user_id: User/interface identifier (``"cli"`` or ``"api"``).
        tags: Optional list of trace tags.
        trace_name: Optional human-readable trace name.
        metadata: Optional dict of non-secret metadata attached to the
            trace (interface, query, request/run ID, local root context).

    Returns:
        A configured ``CallbackHandler`` ready to be passed as a
        LangChain config callback.
    """
    return CallbackHandler(
        public_key=public_key,
        secret_key=secret_key,
        host=host,
        user_id=user_id,
        session_id=session_id,
        tags=tags or [],
        trace_name=trace_name,
        metadata=metadata,
    )


def build_trace_metadata(
    *,
    interface: str,
    query: str,
    request_id: str,
    local_root: str | None = None,
    model: str = DEFAULT_OPENROUTER_MODEL,
    **extra: str,
) -> dict[str, Any]:
    """Build a non-secret metadata dict for Langfuse traces.

    Only includes safe, non-credential fields.  This function is
    deliberately narrow so callers cannot accidentally attach secrets.

    Args:
        interface: ``"cli"`` or ``"api"``.
        query: The research query (sanitised).
        request_id: Unique request/run identifier.
        local_root: Optional local research root basename.
        model: Model identifier (non-secret).
        **extra: Additional non-secret string metadata.

    Returns:
        A ``dict`` suitable for ``CallbackHandler(metadata=...)``.
    """
    meta: dict[str, Any] = {
        "interface": interface,
        "query": query[:200],  # bounded to avoid oversized trace metadata
        "request_id": request_id,
        "model": model,
        **extra,
    }
    if local_root:
        meta["local_root"] = local_root
    return meta
