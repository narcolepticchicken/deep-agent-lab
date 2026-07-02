"""Unit tests for the FastAPI research API — no provider calls needed.

Covers health, request validation, error handling, safe headers,
OpenAPI schema, and response safety.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from deep_agent_lab.api import app
from deep_agent_lab.config import load_settings

# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    """VAL-API-001, VAL-API-010: health is lightweight, non-secret, stable."""

    def test_health_returns_200(self) -> None:
        """GET /health returns 200 with valid JSON."""
        client = TestClient(app)
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data
        assert "timestamp" in data

    def test_health_is_stable_json(self) -> None:
        """Health response has stable, documented shape."""
        client = TestClient(app)
        response = client.get("/health")
        data = response.json()
        assert set(data.keys()) == {"status", "version", "timestamp"}
        # No secrets in JSON keys/values
        body_str = json.dumps(data)
        assert "api_key" not in body_str.lower()
        assert "secret" not in body_str.lower()

    def test_health_has_request_id_header(self) -> None:
        """Health response includes X-Request-ID header."""
        client = TestClient(app)
        response = client.get("/health")
        assert "x-request-id" in response.headers


# ---------------------------------------------------------------------------
# Research validation
# ---------------------------------------------------------------------------


class TestResearchValidation:
    """VAL-API-003, VAL-API-011, VAL-API-012, VAL-API-013, VAL-API-021."""

    def test_missing_query_rejected(self) -> None:
        """POST /research without query returns 422."""
        client = TestClient(app)
        response = client.post("/research", json={})
        assert response.status_code == 422
        data = response.json()
        assert "error" in data
        assert data["error"]["code"] == "VALIDATION_ERROR"

    def test_empty_query_rejected(self) -> None:
        """POST /research with empty query returns 422."""
        client = TestClient(app)
        response = client.post("/research", json={"query": ""})
        assert response.status_code == 422

    def test_non_string_query_rejected(self) -> None:
        """POST /research with numeric query returns 422."""
        client = TestClient(app)
        response = client.post("/research", json={"query": 123})
        assert response.status_code == 422

    def test_unknown_fields_rejected(self) -> None:
        """Unknown fields are rejected (extra=forbid)."""
        client = TestClient(app)
        response = client.post(
            "/research",
            json={
                "query": "test",
                "model_override": "gpt-5",
                "api_key": "secret",
            },
        )
        assert response.status_code == 422

    def test_malformed_json_rejected(self) -> None:
        """Malformed JSON body returns 4xx."""
        client = TestClient(app)
        response = client.post(
            "/research",
            content=b"not json",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code in (400, 422)

    def test_wrong_content_type(self) -> None:
        """Wrong content type returns 4xx."""
        client = TestClient(app)
        response = client.post(
            "/research",
            content=b"query=test",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        assert response.status_code in (400, 415, 422)

    def test_unknown_route(self) -> None:
        """Unknown route returns 404 with ErrorResponse shape (VAL-API-011)."""
        client = TestClient(app)
        response = client.get("/nonexistent")
        assert response.status_code == 404
        data = response.json()
        assert "error" in data
        assert data["error"]["code"] == "HTTP_ERROR"
        assert "message" in data["error"]

    def test_unsupported_method(self) -> None:
        """Unsupported HTTP method returns 405."""
        client = TestClient(app)
        response = client.put("/research", json={"query": "test"})
        assert response.status_code == 405

    def test_oversized_query_rejected(self) -> None:
        """Oversized query (>10000 chars) is rejected."""
        client = TestClient(app)
        response = client.post("/research", json={"query": "x" * 10001})
        assert response.status_code == 422

    def test_invalid_max_tokens_rejected(self) -> None:
        """max_tokens below 16 is rejected."""
        client = TestClient(app)
        response = client.post(
            "/research", json={"query": "test", "max_tokens": 1}
        )
        assert response.status_code == 422

    def test_invalid_timeout_rejected(self) -> None:
        """timeout above 300 is rejected."""
        client = TestClient(app)
        response = client.post(
            "/research", json={"query": "test", "timeout": 1000}
        )
        assert response.status_code == 422

    def test_unsafe_fields_rejected(self) -> None:
        """Security-sensitive fields are rejected."""
        client = TestClient(app)
        for unsafe_field in [
            "output_dir",
            "output_path",
            "model",
            "provider",
            "disable_tracing",
            "api_key",
            "secret",
        ]:
            response = client.post(
                "/research",
                json={"query": "test", unsafe_field: "malicious"},
            )
            assert response.status_code == 422, (
                f"Field '{unsafe_field}' should be rejected"
            )

    # ------------------------------------------------------------------
    # VAL-CROSS-013: API local_root traversal validation
    # ------------------------------------------------------------------

    @pytest.mark.parametrize(
        "bad_root",
        [
            "../",
            "..",
            "../../etc",
            "foo/../bar",
            "/etc/passwd",
        ],
    )
    def test_local_root_traversal_rejected(self, bad_root: str) -> None:
        """API rejects local_root values containing path traversal (VAL-CROSS-013)."""
        client = TestClient(app)
        response = client.post(
            "/research",
            json={"query": "test", "local_root": bad_root},
        )
        assert response.status_code == 422, (
            f"local_root='{bad_root}' should be rejected, got"
            f" {response.status_code}: {response.text[:200]}"
        )
        data = response.json()
        assert "error" in data


# ---------------------------------------------------------------------------
# Response safety
# ---------------------------------------------------------------------------


class TestResponseSafety:
    """VAL-API-008, VAL-API-015, VAL-API-016."""

    def test_response_content_type_json(self) -> None:
        """All JSON responses use Content-Type: application/json."""
        client = TestClient(app)

        resp = client.get("/health")
        assert "application/json" in resp.headers.get("content-type", "")

        resp = client.post("/research", json={})
        assert "application/json" in resp.headers.get("content-type", "")

    def test_no_secrets_in_health(self) -> None:
        """Health response contains no secrets."""
        settings = load_settings()
        client = TestClient(app)

        resp = client.get("/health")
        body = resp.text

        exa_key = settings.exa_api_key.get_secret_value()
        or_key = settings.openrouter_api_key.get_secret_value()
        if exa_key and len(exa_key) > 4:
            assert exa_key not in body, "Exa key leaked in health response"
        if or_key and len(or_key) > 4:
            assert or_key not in body, "OpenRouter key leaked in health response"

    def test_no_secrets_in_validation_error(self) -> None:
        """Validation errors contain no secrets."""
        settings = load_settings()
        client = TestClient(app)

        resp = client.post(
            "/research",
            json={"query": "test", "secret_field": "value"},
        )
        body = resp.text

        exa_key = settings.exa_api_key.get_secret_value()
        or_key = settings.openrouter_api_key.get_secret_value()
        if exa_key and len(exa_key) > 4:
            assert exa_key not in body, "Exa key leaked in error response"
        if or_key and len(or_key) > 4:
            assert or_key not in body, "OpenRouter key leaked in error response"

    def test_no_server_header_leaks(self) -> None:
        """Response headers should not expose sensitive server info."""
        client = TestClient(app)
        resp = client.get("/health")

        for header_name in resp.headers:
            header_lower = header_name.lower()
            assert "api-key" not in header_lower, f"Sensitive header: {header_name}"
            assert "secret" not in header_lower, f"Sensitive header: {header_name}"
            assert "auth" not in header_lower, f"Sensitive header: {header_name}"

    def test_error_shape_stable(self) -> None:
        """Error responses have stable shape."""
        client = TestClient(app)

        # Validation error
        resp = client.post("/research", json={})
        data = resp.json()
        assert "error" in data
        error = data["error"]
        assert "code" in error
        assert "message" in error
        assert isinstance(error["code"], str)
        assert isinstance(error["message"], str)

        # 404 error — now returns same ErrorResponse shape (VAL-API-011)
        resp = client.get("/nonexistent")
        data = resp.json()
        assert "error" in data
        error = data["error"]
        assert "code" in error
        assert "message" in error
        assert error["code"] == "HTTP_ERROR"
        assert "Not Found" in error["message"]


# ---------------------------------------------------------------------------
# OpenAPI schema
# ---------------------------------------------------------------------------


class TestOpenAPISchema:
    """VAL-API-015, VAL-API-020: documented schema, safe OpenAPI."""

    def test_openapi_schema_available(self) -> None:
        """OpenAPI schema is available."""
        client = TestClient(app)
        resp = client.get("/openapi.json")
        assert resp.status_code == 200
        schema = resp.json()

        paths = schema.get("paths", {})
        assert "/health" in paths
        assert "/research" in paths

        # No actual credential values in schema (the word "secret" itself
        # may appear in auto-generated error descriptions — that's fine)
        schema_str = json.dumps(schema)
        assert "api_key" not in schema_str.lower()

    def test_request_schema_documented(self) -> None:
        """OpenAPI schema documents the ResearchRequest model."""
        client = TestClient(app)
        resp = client.get("/openapi.json")
        schema = resp.json()

        post_path = schema["paths"]["/research"]["post"]
        request_body = post_path.get("requestBody", {})
        assert request_body.get("required") is True

        content = request_body.get("content", {})
        assert "application/json" in content

        json_schema = content["application/json"].get("schema", {})
        ref = json_schema.get("$ref", "")
        assert "ResearchRequest" in ref

    def test_request_properties_documented(self) -> None:
        """ResearchRequest properties are documented in OpenAPI."""
        client = TestClient(app)
        resp = client.get("/openapi.json")
        schema = resp.json()

        schemas = schema.get("components", {}).get("schemas", {})
        request_schema = schemas.get("ResearchRequest", {})
        assert request_schema, "ResearchRequest should be in component schemas"

        props = request_schema.get("properties", {})
        required_fields = {"query"}
        actual_required = set(request_schema.get("required", []))
        assert required_fields.issubset(actual_required)

        assert "query" in props
        assert props["query"]["type"] == "string"


# ---------------------------------------------------------------------------
# CLI/API parity (structural)
# ---------------------------------------------------------------------------


class TestCliApiParity:
    """VAL-API-006: API uses same core service as CLI."""

    def test_api_research_uses_shared_service(self) -> None:
        """API research invokes the shared run_research function."""
        import inspect

        from deep_agent_lab import api as api_mod

        source = inspect.getsource(api_mod.research_endpoint)
        assert "run_research" in source, (
            "API research endpoint must use shared run_research"
        )
