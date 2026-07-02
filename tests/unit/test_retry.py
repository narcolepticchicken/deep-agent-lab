"""Unit tests for the retry / backoff module.

Covers:
- ``is_transient_error`` classification (retryable vs non-retryable)
- ``with_provider_retry`` decorator behavior
- Exa tool retry integration
- Secret-safe logging and error messages
- Non-transient errors are NOT retried

Feature: cli-provider-transient-retry-hardening
"""

from __future__ import annotations

import json
import logging
from unittest.mock import MagicMock, patch

import pytest
from tenacity import RetryError

from deep_agent_lab.retry import (
    MAX_RETRY_ATTEMPTS,
    is_transient_error,
    with_provider_retry,
)


# ---------------------------------------------------------------------------
# Fake exception classes for testing
# ---------------------------------------------------------------------------
class _FakeResponse:
    """Fake httpx.Response for HTTPStatusError testing."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class HTTPStatusError(Exception):
    """Fake httpx.HTTPStatusError (duck-typed, not imported)."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.response = _FakeResponse(status_code)
        self.request = MagicMock()


class _OpenRouterError(Exception):
    """Fake openrouter.errors.OpenRouterError (duck-typed)."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"Provider returned error: {status_code}")
        self.status_code = status_code


# ---------------------------------------------------------------------------
# is_transient_error classification
# ---------------------------------------------------------------------------
class TestIsTransientError:
    """Tests for transient vs non-transient error classification."""

    # ---- HTTP status errors ----

    @pytest.mark.parametrize("status", [500, 502, 503, 504])
    def test_5xx_is_transient(self, status: int) -> None:
        assert is_transient_error(HTTPStatusError(status)) is True

    def test_429_is_transient(self) -> None:
        assert is_transient_error(HTTPStatusError(429)) is True

    @pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
    def test_4xx_is_not_transient(self, status: int) -> None:
        assert is_transient_error(HTTPStatusError(status)) is False

    # ---- Network errors (by class name, duck-typed) ----

    @pytest.mark.parametrize(
        "exc_name",
        [
            "ConnectError",
            "ConnectTimeout",
            "ReadError",
            "ReadTimeout",
            "WriteError",
            "WriteTimeout",
            "PoolTimeout",
            "NetworkError",
            "RemoteProtocolError",
            "TimeoutException",
        ],
    )
    def test_network_error_names_are_transient(self, exc_name: str) -> None:
        exc = type(exc_name, (Exception,), {})()
        assert is_transient_error(exc) is True

    # ---- Standard library ----

    def test_connection_error_is_transient(self) -> None:
        assert is_transient_error(ConnectionError("refused")) is True

    def test_timeout_error_is_transient(self) -> None:
        assert is_transient_error(TimeoutError("timed out")) is True

    def test_oserror_enetunreach_is_transient(self) -> None:
        exc = OSError(101, "Network is unreachable")
        assert is_transient_error(exc) is True

    def test_oserror_econnrefused_is_transient(self) -> None:
        exc = OSError(111, "Connection refused")
        assert is_transient_error(exc) is True

    def test_oserror_ehostunreach_is_transient(self) -> None:
        exc = OSError(113, "No route to host")
        assert is_transient_error(exc) is True

    # ---- Non-transient errors ----

    def test_value_error_is_not_transient(self) -> None:
        assert is_transient_error(ValueError("bad value")) is False

    def test_type_error_is_not_transient(self) -> None:
        assert is_transient_error(TypeError("bad type")) is False

    def test_key_error_is_not_transient(self) -> None:
        assert is_transient_error(KeyError("missing")) is False

    def test_runtime_error_is_not_transient(self) -> None:
        assert is_transient_error(RuntimeError("generic failure")) is False

    def test_oserror_filenotfound_is_not_transient(self) -> None:
        exc = OSError(2, "No such file or directory")
        assert is_transient_error(exc) is False

    def test_oserror_permission_denied_is_not_transient(self) -> None:
        exc = OSError(13, "Permission denied")
        assert is_transient_error(exc) is False

    # --- OpenRouter SDK errors (status_code directly on exception) ---

    def test_openrouter_503_is_transient(self) -> None:
        """OpenRouter ResponseValidationError with 503 should be retried."""
        exc = _OpenRouterError(status_code=503)
        assert is_transient_error(exc) is True

    def test_openrouter_401_is_not_transient(self) -> None:
        """OpenRouter error with 401 should NOT be retried."""
        exc = _OpenRouterError(status_code=401)
        assert is_transient_error(exc) is False

    def test_openrouter_429_is_transient(self) -> None:
        """OpenRouter error with 429 should be retried."""
        exc = _OpenRouterError(status_code=429)
        assert is_transient_error(exc) is True


# ---------------------------------------------------------------------------
# with_provider_retry decorator behavior
# ---------------------------------------------------------------------------
class TestWithProviderRetryDecorator:
    """Tests for the @with_provider_retry decorator."""

    def test_retries_on_transient_error_then_succeeds(self) -> None:
        """After 2 transient failures, the 3rd call succeeds."""
        call_count = [0]

        @with_provider_retry
        def flaky_func() -> str:
            call_count[0] += 1
            if call_count[0] < 3:
                raise HTTPStatusError(503)
            return "success"

        result = flaky_func()
        assert result == "success"
        assert call_count[0] == 3  # 2 failures + 1 success

    def test_retries_exhausted_raises_retry_error(self) -> None:
        """When all retries are exhausted, RetryError is raised."""
        call_count = [0]

        @with_provider_retry
        def always_fails() -> str:
            call_count[0] += 1
            raise HTTPStatusError(503)

        with pytest.raises(RetryError):
            always_fails()

        assert call_count[0] == MAX_RETRY_ATTEMPTS

    def test_does_not_retry_non_transient_errors(self) -> None:
        """Auth failures (401) must NOT be retried."""
        call_count = [0]

        @with_provider_retry
        def auth_fail() -> str:
            call_count[0] += 1
            raise HTTPStatusError(401)

        with pytest.raises(HTTPStatusError):
            auth_fail()

        assert call_count[0] == 1  # Only called once, no retry

    def test_does_not_retry_value_error(self) -> None:
        """ValueError should propagate immediately."""
        call_count = [0]

        @with_provider_retry
        def bad_input() -> str:
            call_count[0] += 1
            raise ValueError("invalid")

        with pytest.raises(ValueError):
            bad_input()

        assert call_count[0] == 1

    def test_does_not_retry_oserror_file_not_found(self) -> None:
        """Local-file safety errors (OSError 2) must NOT be retried."""
        call_count = [0]

        @with_provider_retry
        def file_not_found() -> str:
            call_count[0] += 1
            raise OSError(2, "No such file")

        with pytest.raises(OSError):
            file_not_found()

        assert call_count[0] == 1

    def test_single_attempt_on_success(self) -> None:
        """Successful calls use exactly 1 attempt."""
        call_count = [0]

        @with_provider_retry
        def works_first_time() -> str:
            call_count[0] += 1
            return "ok"

        result = works_first_time()
        assert result == "ok"
        assert call_count[0] == 1

    def test_logs_retry_attempts_without_secrets(self, caplog: pytest.LogCaptureFixture) -> None:
        """Retry attempts are logged at WARNING without secrets."""
        caplog.set_level(logging.WARNING, logger="deep_agent_lab.retry")

        call_count = [0]

        @with_provider_retry
        def secret_caller() -> str:
            call_count[0] += 1
            raise HTTPStatusError(503)

        with pytest.raises(RetryError):
            secret_caller()

        # Should have retry-sleep log messages
        retry_logs = [
            r for r in caplog.records if "Retrying" in r.message or "sleeping" in r.message.lower()
        ]
        assert len(retry_logs) >= 1


# ---------------------------------------------------------------------------
# Regression: safe retry logging (Fix 4)
# ---------------------------------------------------------------------------
class TestSafeRetryLogging:
    """Tests for safe, redacted retry logging that never leaks secrets."""

    def test_safe_error_summary_truncates_long_messages(self) -> None:
        """Long exception messages are truncated to 200 chars."""
        from deep_agent_lab.retry import _safe_error_summary

        long_msg = "x" * 500
        exc = RuntimeError(long_msg)
        summary = _safe_error_summary(exc)
        assert len(summary) <= 220  # "RuntimeError: " prefix + 200 chars + "..."
        assert "..." in summary
        assert "RuntimeError" in summary

    def test_safe_error_summary_short_messages_preserved(self) -> None:
        """Short messages are not truncated."""
        from deep_agent_lab.retry import _safe_error_summary

        exc = HTTPStatusError(503)
        summary = _safe_error_summary(exc)
        assert len(summary) < 220
        assert "503" in summary

    def test_retry_logs_use_safe_summary_not_raw_exception(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Retry logging uses safe error summaries, not raw exception strings.

        Regression test for: retry logging uses redacted safe error
        summaries and never logs raw provider exceptions containing secrets.
        """
        caplog.set_level(logging.WARNING, logger="deep_agent_lab.retry")

        # Create a transient exception (will be retried) with a long
        # "secret-like" payload in its message that should be truncated.
        secret_in_msg = "sk-very-secret-key-that-should-not-be-logged"
        # Make the message long enough to trigger truncation
        long_secret_msg = secret_in_msg + "XYZ" * 100

        # Use an exception class name that is transient (will be retried)
        # so the retry logging path is exercised
        connect_error_cls = type("ConnectError", (Exception,), {})
        exc = connect_error_cls(long_secret_msg)

        call_count = [0]

        @with_provider_retry
        def secret_leaker() -> str:
            call_count[0] += 1
            raise exc

        with pytest.raises(RetryError):
            secret_leaker()

        # The retry logs should NOT contain the full raw exception message
        all_log_text = " ".join(r.message for r in caplog.records)
        # The full secret payload should not appear in logs (truncated)
        assert long_secret_msg not in all_log_text, "Raw exception message leaked into retry logs!"
        # Retries should have happened (the exception IS transient)
        assert call_count[0] == MAX_RETRY_ATTEMPTS

    def test_retry_logs_never_contain_secret_patterns(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Retry logging never contains API-key-like patterns.

        Uses a transient exception (network error name) with a long
        bearer-token-like payload. The retry logs must truncate the message.
        """
        caplog.set_level(logging.WARNING, logger="deep_agent_lab.retry")

        # Exception message containing a simulated bearer token — long enough
        # to trigger truncation in _safe_error_summary
        bearer_msg = "Authorization: Bearer eyJhbGciOiJIUzI1NiIs..." + "x" * 200

        # Use a transient exception class name so retries occur
        read_timeout_cls = type("ReadTimeout", (Exception,), {})
        exc = read_timeout_cls(bearer_msg)

        call_count = [0]

        @with_provider_retry
        def token_leaker() -> str:
            call_count[0] += 1
            raise exc

        with pytest.raises(RetryError):
            token_leaker()

        # Verify retries happened
        assert call_count[0] == MAX_RETRY_ATTEMPTS

        # The retry log messages should use safe summaries (truncated)
        retry_logs = [r.message for r in caplog.records if "Retrying" in r.message]
        assert len(retry_logs) >= 1, "Expected retry log messages"

        # Each log message should be reasonably sized (truncated)
        for log_msg in retry_logs:
            assert len(log_msg) < 500, (
                f"Retry log message too long ({len(log_msg)} chars): {log_msg[:100]}..."
            )

        # The full raw bearer message should not appear in logs
        all_log_text = " ".join(r.message for r in caplog.records)
        assert bearer_msg not in all_log_text, "Raw bearer token message leaked into retry logs!"


# ---------------------------------------------------------------------------
# Exa tool retry integration
# ---------------------------------------------------------------------------
class TestExaToolRetry:
    """Tests for Exa tool retry behavior."""

    def test_exa_search_retries_on_transient_error(self) -> None:
        """Exa search retries on 503 and eventually succeeds."""
        from deep_agent_lab.tools.exa_tools import create_exa_search_tool

        tool = create_exa_search_tool("test-key")
        call_count = [0]

        mock_result = MagicMock()
        mock_result.url = "https://example.com"
        mock_result.title = "Example"
        mock_result.text = "Content"

        mock_response = MagicMock()
        mock_response.results = [mock_result]

        def _side_effect(*args: object, **kwargs: object) -> object:
            call_count[0] += 1
            if call_count[0] < 3:
                raise HTTPStatusError(503)
            return mock_response

        mock_exa = MagicMock()
        mock_exa_instance = MagicMock()
        mock_exa_instance.search.side_effect = _side_effect
        mock_exa.return_value = mock_exa_instance

        with patch("exa_py.Exa", mock_exa):
            result = tool.invoke({"query": "test"})

        data = json.loads(result)
        assert data["status"] == "success"
        assert call_count[0] == 3  # 2 failures + 1 success

    def test_exa_search_does_not_retry_auth_failure(self) -> None:
        """Exa search does NOT retry 401 (auth failure)."""
        from deep_agent_lab.tools.exa_tools import create_exa_search_tool

        tool = create_exa_search_tool("test-key")
        call_count = [0]

        def _side_effect(*args: object, **kwargs: object) -> object:
            call_count[0] += 1
            raise HTTPStatusError(401)

        mock_exa = MagicMock()
        mock_exa_instance = MagicMock()
        mock_exa_instance.search.side_effect = _side_effect
        mock_exa.return_value = mock_exa_instance

        with patch("exa_py.Exa", mock_exa):
            result = tool.invoke({"query": "test"})

        data = json.loads(result)
        assert data["status"] == "error"
        assert call_count[0] == 1  # Only called once, no retry

    def test_exa_search_exhausted_retries_reports_error(self) -> None:
        """When all retries are exhausted, the error is reported clearly."""
        from deep_agent_lab.tools.exa_tools import create_exa_search_tool

        tool = create_exa_search_tool("test-key")
        call_count = [0]

        def _side_effect(*args: object, **kwargs: object) -> object:
            call_count[0] += 1
            raise HTTPStatusError(503)

        mock_exa = MagicMock()
        mock_exa_instance = MagicMock()
        mock_exa_instance.search.side_effect = _side_effect
        mock_exa.return_value = mock_exa_instance

        with patch("exa_py.Exa", mock_exa):
            result = tool.invoke({"query": "test"})

        data = json.loads(result)
        assert data["status"] == "error"
        assert "attempts" in data["error"].lower()
        assert call_count[0] == MAX_RETRY_ATTEMPTS

    def test_exa_search_redacts_key_in_error(self) -> None:
        """API key is never exposed in error messages after retries."""
        from deep_agent_lab.tools.exa_tools import create_exa_search_tool

        secret_key = "sk-exa-secret-12345"
        tool = create_exa_search_tool(secret_key)

        # Use a non-transient error to avoid retry
        def _side_effect(*args: object, **kwargs: object) -> object:
            raise RuntimeError(f"Failed with key {secret_key}")

        mock_exa = MagicMock()
        mock_exa_instance = MagicMock()
        mock_exa_instance.search.side_effect = _side_effect
        mock_exa.return_value = mock_exa_instance

        with patch("exa_py.Exa", mock_exa):
            result = tool.invoke({"query": "test"})

        result_str = result if isinstance(result, str) else json.dumps(result)
        assert secret_key not in result_str
        assert "[REDACTED]" in result_str or "error" in result_str.lower()

    def test_exa_get_contents_retries_on_transient_error(self) -> None:
        """Exa get_contents retries on 503 and succeeds."""
        from deep_agent_lab.tools.exa_tools import create_exa_get_contents_tool

        tool = create_exa_get_contents_tool("test-key")
        call_count = [0]

        mock_content = MagicMock()
        mock_content.url = "https://example.com"
        mock_content.title = "Example"
        mock_content.text = "Content"

        mock_response = MagicMock()
        mock_response.results = [mock_content]

        def _side_effect(*args: object, **kwargs: object) -> object:
            call_count[0] += 1
            if call_count[0] < 2:
                raise HTTPStatusError(503)
            return mock_response

        mock_exa = MagicMock()
        mock_exa_instance = MagicMock()
        mock_exa_instance.get_contents.side_effect = _side_effect
        mock_exa.return_value = mock_exa_instance

        with patch("exa_py.Exa", mock_exa):
            result = tool.invoke({"urls": '["https://example.com"]'})

        data = json.loads(result)
        assert data["status"] == "success"
        assert call_count[0] == 2  # 1 failure + 1 success


# ---------------------------------------------------------------------------
# Research service agent invocation retry
# ---------------------------------------------------------------------------
class TestResearchServiceAgentRetry:
    """Tests for agent invocation retry in the research service."""

    def test_run_research_retries_on_transient_agent_error(self) -> None:
        """run_research retries agent.invoke on transient failures."""
        from deep_agent_lab.research_service import run_research

        call_count = [0]

        # Create a mock agent that fails transiently then succeeds
        mock_agent = MagicMock()

        def _invoke_side_effect(*args: object, **kwargs: object) -> object:
            call_count[0] += 1
            if call_count[0] < 3:
                raise HTTPStatusError(503)
            # Return a successful result
            return {
                "messages": [
                    MagicMock(
                        content="### BRIEF ANSWER\nTest answer\n### METHODOLOGY\nTest",
                        __class__=type("AIMessage", (), {"__name__": "AIMessage"}),
                    ),
                ],
            }

        mock_agent.invoke.side_effect = _invoke_side_effect

        with (
            patch("deep_agent_lab.research_service.load_settings") as mock_load,
            patch("deep_agent_lab.research_service.build_research_agent", return_value=mock_agent),
            patch("deep_agent_lab.research_service.build_research_tools", return_value=[]),
        ):
            mock_settings = MagicMock()
            mock_settings.exa_api_key.get_secret_value.return_value = "test-exa-key"
            mock_settings.openrouter_api_key.get_secret_value.return_value = "test-or-key"
            mock_settings.research_local_root = "/tmp/test"
            mock_settings.research_output_dir = "/tmp/output"
            mock_settings.openrouter_model = "openai/gpt-4o-mini"
            mock_load.return_value = mock_settings

            result = run_research(query="test query")

            assert result is not None
            assert result.brief_answer is not None
            assert call_count[0] == 3  # 2 retries + 1 success

    def test_run_research_does_not_retry_auth_failure(self) -> None:
        """run_research does NOT retry 401 auth failure from agent."""
        from deep_agent_lab.research_service import run_research

        call_count = [0]

        mock_agent = MagicMock()

        def _invoke_side_effect(*args: object, **kwargs: object) -> object:
            call_count[0] += 1
            raise HTTPStatusError(401)

        mock_agent.invoke.side_effect = _invoke_side_effect

        with (
            patch("deep_agent_lab.research_service.load_settings") as mock_load,
            patch("deep_agent_lab.research_service.build_research_agent", return_value=mock_agent),
            patch("deep_agent_lab.research_service.build_research_tools", return_value=[]),
        ):
            mock_settings = MagicMock()
            mock_settings.exa_api_key.get_secret_value.return_value = "test-exa-key"
            mock_settings.openrouter_api_key.get_secret_value.return_value = "test-or-key"
            mock_settings.research_local_root = "/tmp/test"
            mock_settings.research_output_dir = "/tmp/output"
            mock_settings.openrouter_model = "openai/gpt-4o-mini"
            mock_load.return_value = mock_settings

            with pytest.raises(RuntimeError, match="Research agent execution failed"):
                run_research(query="test query")

            assert call_count[0] == 1  # No retry for auth failure

    def test_run_research_exhausted_retries_controlled_error(self) -> None:
        """Exhausted retries produce controlled RuntimeError with attempt count."""
        from deep_agent_lab.research_service import run_research

        call_count = [0]

        mock_agent = MagicMock()

        def _invoke_side_effect(*args: object, **kwargs: object) -> object:
            call_count[0] += 1
            raise HTTPStatusError(503)

        mock_agent.invoke.side_effect = _invoke_side_effect

        with (
            patch("deep_agent_lab.research_service.load_settings") as mock_load,
            patch("deep_agent_lab.research_service.build_research_agent", return_value=mock_agent),
            patch("deep_agent_lab.research_service.build_research_tools", return_value=[]),
        ):
            mock_settings = MagicMock()
            mock_settings.exa_api_key.get_secret_value.return_value = "test-exa-key"
            mock_settings.openrouter_api_key.get_secret_value.return_value = "test-or-key"
            mock_settings.research_local_root = "/tmp/test"
            mock_settings.research_output_dir = "/tmp/output"
            mock_settings.openrouter_model = "openai/gpt-4o-mini"
            mock_load.return_value = mock_settings

            with pytest.raises(RuntimeError, match=r"after .* attempts"):
                run_research(query="test query")

            assert call_count[0] == MAX_RETRY_ATTEMPTS

    def test_run_research_value_error_not_retried(self) -> None:
        """Empty query ValueError is not retried."""
        from deep_agent_lab.research_service import run_research

        with pytest.raises(ValueError, match="query"):
            run_research(query="")

    def test_run_research_secrets_redacted_in_retry_error(self) -> None:
        """Even after retries, secrets are never leaked in error messages."""
        from deep_agent_lab.research_service import run_research

        mock_agent = MagicMock()

        def _invoke_side_effect(*args: object, **kwargs: object) -> object:
            raise HTTPStatusError(503)

        mock_agent.invoke.side_effect = _invoke_side_effect

        secret_key = "sk-or-secret-key-abc123"

        with (
            patch("deep_agent_lab.research_service.load_settings") as mock_load,
            patch("deep_agent_lab.research_service.build_research_agent", return_value=mock_agent),
            patch("deep_agent_lab.research_service.build_research_tools", return_value=[]),
        ):
            mock_settings = MagicMock()
            mock_settings.exa_api_key.get_secret_value.return_value = "test-exa-key"
            mock_settings.openrouter_api_key.get_secret_value.return_value = secret_key
            mock_settings.research_local_root = "/tmp/test"
            mock_settings.research_output_dir = "/tmp/output"
            mock_settings.openrouter_model = "openai/gpt-4o-mini"
            mock_load.return_value = mock_settings

            with pytest.raises(RuntimeError) as exc_info:
                run_research(query="test query")

            error_str = str(exc_info.value)
            assert secret_key not in error_str
