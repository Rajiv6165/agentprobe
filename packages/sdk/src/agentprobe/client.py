"""Lightweight REST client for querying runs, spans, cassettes, and posting suite results."""

from __future__ import annotations

from typing import Any

import httpx


class AgentProbeClient:
    """Synchronous HTTP client for the AgentProbe REST API (or inert no-op when unconfigured)."""

    def __init__(
        self,
        endpoint: str | None = None,
        api_key: str | None = None,
        timeout: float = 10.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.endpoint = endpoint.rstrip("/") if endpoint else None
        self.api_key = api_key
        self.timeout = timeout
        self._external_client = http_client is not None
        self._client: httpx.Client | None = http_client

        if self._client is None and self.endpoint:
            headers: dict[str, str] = {
                "Content-Type": "application/json",
                "User-Agent": "agentprobe-python-sdk/0.1.0",
            }
            if self.api_key:
                headers["X-AgentProbe-Key"] = self.api_key
            self._client = httpx.Client(
                base_url=self.endpoint,
                headers=headers,
                timeout=self.timeout,
            )

    @property
    def is_configured(self) -> bool:
        """True if an API endpoint or custom HTTP client is configured."""
        return self._client is not None

    def _require_client(self) -> httpx.Client:
        if self._client is None:
            raise RuntimeError(
                "AgentProbeClient is not configured with an endpoint. "
                "Pass endpoint=... or set AGENTPROBE_ENDPOINT."
            )
        return self._client

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        """Perform an HTTP GET request and return parsed JSON."""
        client = self._require_client()
        resp = client.get(path, params=params)
        resp.raise_for_status()
        return resp.json()

    def post(self, path: str, json_body: dict[str, Any] | None = None) -> Any:
        """Perform an HTTP POST request and return parsed JSON."""
        client = self._require_client()
        resp = client.post(path, json=json_body or {})
        resp.raise_for_status()
        return resp.json()

    def patch(self, path: str, json_body: dict[str, Any] | None = None) -> Any:
        """Perform an HTTP PATCH request and return parsed JSON."""
        client = self._require_client()
        resp = client.patch(path, json=json_body or {})
        resp.raise_for_status()
        return resp.json()

    def get_run(self, run_id: str) -> dict[str, Any]:
        """Fetch run summary by ID."""
        data = self.get(f"/v1/runs/{run_id}")
        return dict(data)

    def get_run_spans(self, run_id: str) -> list[dict[str, Any]]:
        """Fetch flat list of spans belonging to a run."""
        data = self.get(f"/v1/runs/{run_id}/spans")
        return list(data)

    def create_suite_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Register a new pytest suite run with the API."""
        data = self.post("/v1/suite-runs", payload)
        return dict(data)

    def post_suite_results(
        self, suite_run_id: str, results: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Upload batched test case results to a suite run."""
        data = self.post(f"/v1/suite-runs/{suite_run_id}/results", {"results": results})
        return dict(data)

    def finalize_suite_run(
        self, suite_run_id: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Mark a suite run completed and trigger server-side totals recomputation."""
        data = self.patch(f"/v1/suite-runs/{suite_run_id}", payload or {})
        return dict(data)

    def close(self) -> None:
        """Close underlying HTTP client if owned by this instance."""
        if self._client is not None and not self._external_client:
            self._client.close()
            self._client = None

    def __enter__(self) -> AgentProbeClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
