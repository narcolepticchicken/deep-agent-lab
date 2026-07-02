"""Exa web research tools with result normalization and controlled errors.

Fulfills:
    VAL-CORE-006  - Real Exa source use
    VAL-CORE-014  - Source and provider errors are controlled
    VAL-CORE-024  - Exa normalization handles edge cases
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

from langchain_core.tools import tool
from pydantic import SecretStr

from deep_agent_lab.retry import MAX_RETRY_ATTEMPTS, with_provider_retry
from deep_agent_lab.schemas import ResearchSource

_logger = logging.getLogger("deep_agent_lab.tools.exa")

# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------
DEFAULT_EXA_NUM_RESULTS: int = 3  # bounded for cost
DEFAULT_EXA_MAX_CHARACTERS: int = 5000
MAX_SNIPPET_LENGTH: int = 2000


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------
def _now_iso() -> str:
    """Return current UTC timestamp as ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _normalize_exa_result(
    result: Any,
    index: int,
) -> ResearchSource:
    """Convert a single Exa search result into a normalized ``ResearchSource``.

    Handles edge cases (VAL-CORE-024):
    - Missing titles → fallback to "Untitled" with URL hint
    - Missing snippets → uses summary or text prefix
    - Duplicate URLs → called with unique index per deduplication pass
    """
    url = getattr(result, "url", "") or ""
    title = getattr(result, "title", None)
    snippet_raw = getattr(result, "text", None)
    summary = getattr(result, "summary", None)

    # Title fallback (VAL-CORE-024)
    if not title:
        if url:
            title = f"Web page ({url[:60]}...)" if len(url) > 60 else f"Web page ({url})"
        else:
            title = "Untitled"

    # Snippet fallback: prefer text, then summary, then empty
    snippet = ""
    if snippet_raw:
        snippet = snippet_raw[:MAX_SNIPPET_LENGTH]
    elif summary:
        snippet = summary[:MAX_SNIPPET_LENGTH]

    return ResearchSource(
        id=f"web-{index + 1}",
        kind="web",
        title=title,
        url=url,
        path=None,
        snippet=snippet,
        retrieved_at=_now_iso(),
        metadata={
            "exa_score": getattr(result, "score", None),
            "published_date": getattr(result, "published_date", None),
            "author": getattr(result, "author", None),
        },
    )


def normalize_exa_results(
    raw_results: list[Any],
) -> list[ResearchSource]:
    """Normalize a list of Exa results, deduplicating by URL.

    VAL-CORE-024: Deduplicates duplicate sources and handles edge cases.
    """
    seen_urls: set[str] = set()
    sources: list[ResearchSource] = []
    idx = 0

    for result in raw_results:
        url = getattr(result, "url", "") or ""
        # Deduplicate by URL
        if url in seen_urls:
            continue
        seen_urls.add(url)
        sources.append(_normalize_exa_result(result, idx))
        idx += 1

    return sources


# ---------------------------------------------------------------------------
# Tool factory (avoids capturing SecretStr in closures)
# ---------------------------------------------------------------------------
def create_exa_search_tool(api_key: str | SecretStr) -> Any:
    """Create an Exa web search LangChain tool.

    The tool is a standard ``@tool``-decorated function that calls the Exa
    API, normalizes results, and returns JSON so the agent can parse them.
    Controlled errors surface as structured text without leaking secrets
    (VAL-CORE-014).

    Transient 5xx, network, and timeout failures from Exa are automatically
    retried with bounded exponential backoff (max 3 attempts).
    """
    # Resolve SecretStr → plain str once at factory time
    key: str = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key

    @tool
    def exa_web_search(query: str) -> str:
        """Search the web using Exa for information on a topic.

        Use this tool to find factual information from the internet.
        Returns JSON with search results including URLs, titles, and snippets.

        Args:
            query: The search query string.
        """

        # ---- inner callable that is retried on transient failures ----
        @with_provider_retry
        def _call_exa_search() -> Any:
            """Call the Exa search API with retry on transient failures."""
            from exa_py import Exa

            client = Exa(api_key=key)
            return client.search(
                query,
                num_results=DEFAULT_EXA_NUM_RESULTS,
                contents={  # type: ignore[arg-type]
                    "text": {
                        "maxCharacters": DEFAULT_EXA_MAX_CHARACTERS,
                    }
                },
            )

        try:
            response = _call_exa_search()

            raw_results = getattr(response, "results", []) or []
            if not raw_results:
                return json.dumps(
                    {
                        "status": "no_results",
                        "query": query,
                        "results": [],
                    }
                )

            sources = normalize_exa_results(raw_results)

            return json.dumps(
                {
                    "status": "success",
                    "query": query,
                    "count": len(sources),
                    "results": [
                        {
                            "id": s.id,
                            "title": s.title,
                            "url": s.url,
                            "snippet": s.snippet[:500],
                        }
                        for s in sources
                    ],
                }
            )

        except Exception as exc:
            # Controlled error — never include API key or raw traceback
            from tenacity import RetryError as _RetryError

            error_msg = str(exc)
            # Sanitize: remove anything that looks like an API key
            if key and key in error_msg:
                error_msg = error_msg.replace(key, "[REDACTED]")

            # If retries were exhausted, surface a clear message
            if isinstance(exc, _RetryError):
                return json.dumps(
                    {
                        "status": "error",
                        "query": query,
                        "error": (f"Exa search failed after {MAX_RETRY_ATTEMPTS} attempts"),
                    }
                )

            return json.dumps(
                {
                    "status": "error",
                    "query": query,
                    "error": f"Exa search failed: {type(exc).__name__}",
                }
            )

    # Attach the normalize function for use by the research service
    exa_web_search._normalize_results = normalize_exa_results  # type: ignore[attr-defined]

    return exa_web_search


def create_exa_get_contents_tool(api_key: str | SecretStr) -> Any:
    """Create an Exa content retrieval LangChain tool.

    Fetches full text of specific URLs via Exa's ``get_contents``.

    Transient 5xx, network, and timeout failures from Exa are automatically
    retried with bounded exponential backoff (max 3 attempts).
    """
    key: str = api_key.get_secret_value() if isinstance(api_key, SecretStr) else api_key

    @tool
    def exa_get_contents(urls: str) -> str:
        """Get the full contents of web pages by their URLs.

        Use this tool to retrieve the full text of specific web pages.
        Provide a JSON list of URL strings.

        Args:
            urls: A JSON-encoded list of URL strings, e.g. '[\"https://example.com\"]'
        """
        try:
            import json as _json

            url_list: list[str] = _json.loads(urls)
            if not isinstance(url_list, list):
                return _json.dumps(
                    {
                        "status": "error",
                        "error": "urls must be a JSON list of strings",
                    }
                )

            # ---- inner callable that is retried on transient failures ----
            @with_provider_retry
            def _call_exa_contents() -> Any:
                """Call the Exa get_contents API with retry on transient failures."""
                from exa_py import Exa

                client = Exa(api_key=key)
                return client.get_contents(url_list, text=True)

            response = _call_exa_contents()

            raw_results = getattr(response, "results", []) or []
            if not raw_results:
                return _json.dumps(
                    {
                        "status": "no_results",
                        "results": [],
                    }
                )

            output = []
            for r in raw_results:
                output.append(
                    {
                        "url": getattr(r, "url", ""),
                        "title": getattr(r, "title", "Untitled"),
                        "text": (getattr(r, "text", "") or "")[:MAX_SNIPPET_LENGTH],
                    }
                )

            return _json.dumps(
                {
                    "status": "success",
                    "results": output,
                }
            )

        except Exception as exc:
            from tenacity import RetryError as _RetryError

            error_msg = str(exc)
            if key and key in error_msg:
                error_msg = error_msg.replace(key, "[REDACTED]")

            if isinstance(exc, _RetryError):
                return json.dumps(
                    {
                        "status": "error",
                        "error": (
                            f"Exa content retrieval failed after {MAX_RETRY_ATTEMPTS} attempts"
                        ),
                    }
                )

            return json.dumps(
                {
                    "status": "error",
                    "error": f"Exa content retrieval failed: {type(exc).__name__}",
                }
            )

    return exa_get_contents
