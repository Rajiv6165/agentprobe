"""Tests for AgentProbeConfig environment parsing, edge-case serialization, and transport resilience."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx
import pytest

import agentprobe as ap
from agentprobe.config import AgentProbeConfig
from agentprobe.models import Run, Span, SpanType
from agentprobe.transport import (
    HttpExporter,
    JsonlExporter,
    NullExporter,
    create_exporter,
    redact_secrets,
    sanitize_and_truncate,
)


def test_config_from_env_all_fields_and_invalid_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTPROBE_ENDPOINT", "http://api.example.com:9000/")
    monkeypatch.setenv("AGENTPROBE_PROJECT", "prod-agents")
    monkeypatch.setenv("AGENTPROBE_API_KEY", "secret-token-123")
    monkeypatch.setenv("AGENTPROBE_EXPORTER", "JSONL")
    monkeypatch.setenv("AGENTPROBE_JSONL_PATH", "custom/traces.jsonl")
    monkeypatch.setenv("AGENTPROBE_MAX_QUEUE_SIZE", "500")
    monkeypatch.setenv("AGENTPROBE_BATCH_SIZE", "25")
    monkeypatch.setenv("AGENTPROBE_FLUSH_INTERVAL", "2.5")
    monkeypatch.setenv("AGENTPROBE_MAX_PAYLOAD_SIZE", "131072")

    cfg = AgentProbeConfig.from_env()
    assert cfg.endpoint == "http://api.example.com:9000"
    assert cfg.project == "prod-agents"
    assert cfg.api_key == "secret-token-123"
    assert cfg.exporter == "jsonl"
    assert cfg.jsonl_path == "custom/traces.jsonl"
    assert cfg.max_queue_size == 500
    assert cfg.batch_size == 25
    assert cfg.flush_interval_seconds == 2.5
    assert cfg.max_payload_size_bytes == 131072

    # Explicit overrides win over env vars
    cfg_override = AgentProbeConfig.from_env(project="override-proj", batch_size=10)
    assert cfg_override.project == "override-proj"
    assert cfg_override.batch_size == 10

    # Invalid numeric env vars gracefully fall back to defaults
    monkeypatch.setenv("AGENTPROBE_MAX_QUEUE_SIZE", "not-an-int")
    monkeypatch.setenv("AGENTPROBE_BATCH_SIZE", "bad")
    monkeypatch.setenv("AGENTPROBE_FLUSH_INTERVAL", "nan_float_bad")
    monkeypatch.setenv("AGENTPROBE_MAX_PAYLOAD_SIZE", "invalid")

    cfg_fallback = AgentProbeConfig.from_env()
    assert cfg_fallback.max_queue_size == 10000
    assert cfg_fallback.batch_size == 100
    assert cfg_fallback.flush_interval_seconds == 1.0
    assert cfg_fallback.max_payload_size_bytes == 65536


def test_redact_secrets_disabled_and_broken_custom_redactor() -> None:
    cfg_off = AgentProbeConfig(redact_secrets=False, custom_redactors=[])
    raw = {"api_key": "sk-1234567890abcdefghij12345"}
    assert redact_secrets(raw, cfg_off) == raw

    def failing_redactor(v: Any) -> Any:
        raise RuntimeError("boom")

    cfg_custom_only = AgentProbeConfig(redact_secrets=False, custom_redactors=[failing_redactor])
    assert redact_secrets({"x": "safe"}, cfg_custom_only) == {"x": "safe"}


def test_sanitize_string_truncation_and_str_error_fallback() -> None:
    class UnprintableObj:
        def __str__(self) -> str:
            raise ValueError("cannot stringify")

        def __repr__(self) -> str:
            return "<UnprintableObj at 0xDEADBEEF>"

    cfg = AgentProbeConfig(max_payload_size_bytes=50)
    truncated_str = sanitize_and_truncate("a" * 600, cfg)
    assert isinstance(truncated_str, dict)
    assert truncated_str["_agentprobe_truncated"] is True
    assert truncated_str["preview"].endswith("...")

    cfg_large = AgentProbeConfig(max_payload_size_bytes=65536)
    res = sanitize_and_truncate(UnprintableObj(), cfg_large)
    assert res == "<UnprintableObj>"


def test_jsonl_exporter_write_error_swallowed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Point jsonl_path to an existing directory so open(..., "a") raises IsADirectoryError/PermissionError
    dir_path = tmp_path / "is_a_dir"
    dir_path.mkdir()
    exporter = JsonlExporter(AgentProbeConfig(exporter="jsonl", jsonl_path=str(dir_path)))
    with caplog.at_level(logging.WARNING, logger="agentprobe"):
        exporter.enqueue_run(Run(agent_name="fail_write"))
    assert "JsonlExporter write failed" in caplog.text


def test_http_exporter_api_key_batch_wake_and_error_status(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = AgentProbeConfig(
        endpoint="http://localhost:8000",
        api_key="test-secret-key",
        batch_size=2,
        flush_interval_seconds=100.0,
    )
    exporter = create_exporter(cfg)
    assert isinstance(exporter, HttpExporter)
    assert exporter._client.headers.get("X-AgentProbe-Key") == "test-secret-key"

    def mock_post_500(*args: object, **kwargs: object) -> httpx.Response:
        return httpx.Response(status_code=500, text="Internal Error")

    monkeypatch.setattr(exporter._client, "post", mock_post_500)
    try:
        with caplog.at_level(logging.WARNING, logger="agentprobe"):
            run = Run(agent_name="http_500_agent")
            exporter.enqueue_run(run)
            # Second item reaches batch_size=2 and wakes worker immediately
            exporter.enqueue_span(Span(run_id=run.id, type=SpanType.TOOL, name="t"))
            exporter.flush(timeout=2.0)
        assert "ingest returned status 500" in caplog.text
    finally:
        exporter.close()
        # Closing twice is idempotent
        exporter.close()


def test_init_flush_shutdown_lifecycle() -> None:
    ap.shutdown()
    tracer = ap.init(project="lifecycle", exporter="none")
    assert isinstance(tracer.exporter, NullExporter)
    ap.flush(timeout=1.0)
    ap.shutdown()
