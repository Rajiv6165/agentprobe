"""Tests for AgentProbe Trace query layer, ToolCall/LLMCall views, rendering, and constructors."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pytest

import agentprobe as ap
from agentprobe.cassette import Cassette
from agentprobe.client import AgentProbeClient
from agentprobe.models import ErrorDetails, Run, RunStatus, RunTotals, Span, SpanType
from agentprobe.replay.trace import LLMCall, ToolCall, Trace


def _sample_spans() -> tuple[Run, list[Span]]:
    run_id = str(uuid.uuid4())
    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    root = Span(
        run_id=run_id,
        type=SpanType.AGENT,
        name="support_agent",
        input={"args": ["Order issue"], "kwargs": {}},
        output="Order resolved.",
        started_at=t0,
        ended_at=t0 + timedelta(milliseconds=120),
        duration_ms=120.0,
    )
    llm1 = Span(
        run_id=run_id,
        parent_id=root.id,
        type=SpanType.LLM,
        name="generate_completion",
        input={
            "args": [],
            "kwargs": {"messages": [{"role": "user", "content": "hi"}], "tools": []},
        },
        output={
            "content": None,
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 25,
                "total_tokens": 125,
                "cost": 0.001,
            },
        },
        started_at=t0 + timedelta(milliseconds=10),
        ended_at=t0 + timedelta(milliseconds=40),
        duration_ms=30.0,
        metadata={"model": "gpt-4o"},
    )
    tool1 = Span(
        run_id=run_id,
        parent_id=root.id,
        type=SpanType.TOOL,
        name="get_order_status",
        input={"args": [], "kwargs": {"order_id": "ORD-123"}},
        output={"found": True, "status": "Delivered"},
        started_at=t0 + timedelta(milliseconds=45),
        ended_at=t0 + timedelta(milliseconds=95),
        duration_ms=50.0,
    )
    cap1 = Span(
        run_id=run_id,
        parent_id=tool1.id,
        type=SpanType.AGENT,
        name="gen_id",
        input={"args": [], "kwargs": {}},
        output="id-999",
        started_at=t0 + timedelta(milliseconds=50),
        duration_ms=1.0,
        metadata={"kind": "capture"},
    )
    tool_err = Span(
        run_id=run_id,
        parent_id=root.id,
        type=SpanType.TOOL,
        name="send_email",
        input={"args": [], "kwargs": {"recipient": "a@b.com"}},
        error=ErrorDetails(type="RuntimeError", message="SMTP down"),
        started_at=t0 + timedelta(milliseconds=100),
        duration_ms=15.0,
    )
    run = Run(
        id=run_id,
        agent_name="support_agent",
        status=RunStatus.ERROR,
        started_at=t0,
        ended_at=t0 + timedelta(milliseconds=120),
        totals=RunTotals(prompt_tokens=100, completion_tokens=25, total_tokens=125, cost=0.001),
    )
    return run, [tool_err, cap1, llm1, root, tool1]  # intentionally unsorted


def test_trace_accessors_and_views() -> None:
    run, spans = _sample_spans()
    trace = Trace.from_run(run, spans)

    assert trace.step_count == 4
    assert len(trace.steps) == 4
    assert trace.tool_names() == ["get_order_status", "send_email"]
    assert trace.final_output == "Order resolved."
    assert trace.total_tokens == 125
    assert trace.total_cost == pytest.approx(0.001)
    assert trace.duration_ms == pytest.approx(120.0)

    llms = trace.llm_calls()
    assert len(llms) == 1
    assert isinstance(llms[0], LLMCall)
    assert llms[0].model == "gpt-4o"
    assert llms[0].tokens == 125
    assert llms[0].prompt_tokens == 100
    assert llms[0].completion_tokens == 25
    assert llms[0].cost == pytest.approx(0.001)
    assert llms[0].index == 0

    tools = trace.tool_calls()
    assert len(tools) == 2
    assert isinstance(tools[0], ToolCall)
    assert tools[0].name == "get_order_status"
    assert tools[0].args == {"order_id": "ORD-123"}
    assert tools[0].result == {"found": True, "status": "Delivered"}
    assert tools[0].error is None
    assert tools[0].index == 1

    # Capture step has ToolCall parent linked
    cap_step = trace.steps[2]
    assert cap_step.kind == "capture"
    assert cap_step.parent is tools[0]

    # Filtering with name and where predicate
    filtered = trace.tool_calls(
        name="get_order_status",
        where=lambda c: c.args.get("order_id") == "ORD-123",
    )
    assert len(filtered) == 1
    assert filtered[0].name == "get_order_status"
    assert trace.tool_calls(where=lambda c: c.args.get("order_id") == "NOPE") == []

    errs = trace.errors()
    assert len(errs) == 1
    assert errs[0].name == "send_email"
    assert errs[0].error is not None and errs[0].error.message == "SMTP down"

    # Verify StepView backward-compatible span properties
    step = tools[0]
    assert step.span.name == "get_order_status"
    assert step.id == step.span.id
    assert step.run_id == run.id
    assert step.type == SpanType.TOOL
    assert step.input == step.raw_args
    assert step.output == step.result
    assert step.metadata == step.span.metadata
    assert step.started_at == step.span.started_at
    assert step.ended_at == step.span.ended_at
    assert "ToolCall(" in repr(step)
    assert llms[0].args["messages"] == [{"role": "user", "content": "hi"}]
    assert trace.find_spans(span_type=SpanType.TOOL) and trace.find_spans(name="get_order_status")


def test_trace_render_and_highlighting() -> None:
    run, spans = _sample_spans()
    # Inject a realistic LLM client arg list to ensure <LLMClient> is omitted
    for sp in spans:
        if sp.type == SpanType.LLM:
            sp.input = {
                "args": [
                    "<LLMClient>",
                    [
                        {"role": "system", "content": "Be helpful."},
                        {"role": "user", "content": "Order ORD-123 damaged in transit"},
                    ],
                    [{"type": "function", "function": {"name": "get_order_status"}}],
                ],
                "kwargs": {},
            }

    trace = Trace.from_run(run, spans)
    rendered = trace.render(highlight_steps={3})

    assert "generate_completion" in rendered
    assert "<LLMClient>" not in rendered
    assert "gpt-4o | user: Order ORD-123" in rendered
    assert "order_id='ORD-123'" in rendered
    assert "get_order_status" in rendered
    assert "send_email" in rendered
    assert ">>>   3" in rendered
    assert "<--" in rendered
    assert "ERR" in rendered
    assert str(trace) == trace.render()
    assert "(empty trace: 0 steps)" in Trace([]).render()


def test_trace_from_replay_result_and_from_run_id() -> None:
    @ap.trace_tool(name="double")
    def double(x: int) -> int:
        return x * 2

    @ap.trace_agent(name="math_agent")
    def run_math(val: int) -> int:
        return double(val)

    _, cassette = Cassette.record(run_math, 21)
    replay_res = ap.replay(run_math, cassette)
    trace = Trace.from_replay_result(replay_res)
    assert trace.final_output == 42
    assert trace.tool_names() == ["double"]

    # Test Trace.from_run_id using a mock httpx transport
    run_id = str(uuid.uuid4())
    now_iso = datetime.now(timezone.utc).isoformat()
    mock_run: dict[str, Any] = {
        "id": run_id,
        "project_name": "demo",
        "agent_name": "remote_agent",
        "status": "success",
        "started_at": now_iso,
        "ended_at": now_iso,
        "totals": {"total_tokens": 50, "cost": 0.002},
    }
    mock_spans: list[dict[str, Any]] = [
        {
            "id": str(uuid.uuid4()),
            "run_id": run_id,
            "type": "tool",
            "name": "remote_tool",
            "input": {"q": "hello"},
            "output": "world",
            "started_at": now_iso,
            "ended_at": now_iso,
            "duration_ms": 12.5,
            "metadata": {},
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/v1/runs/{run_id}":
            return httpx.Response(200, json=mock_run)
        if request.url.path == f"/v1/runs/{run_id}/spans":
            return httpx.Response(200, json=mock_spans)
        return httpx.Response(404)

    http_client = httpx.Client(base_url="http://testserver", transport=httpx.MockTransport(handler))
    api_client = AgentProbeClient(endpoint="http://testserver", http_client=http_client)
    remote_trace = Trace.from_run_id(api_client, run_id)

    assert remote_trace.tool_names() == ["remote_tool"]
    assert remote_trace.final_output == "world"
    assert remote_trace.total_tokens == 50
    assert remote_trace.total_cost == pytest.approx(0.002)

    # Also cover unconfigured error + lifecycle methods on AgentProbeClient + raw httpx client fallback
    unconfigured = AgentProbeClient()
    assert not unconfigured.is_configured
    with pytest.raises(RuntimeError, match="not configured"):
        unconfigured.get_run(run_id)

    live_style = AgentProbeClient(endpoint="http://localhost:8000", api_key="secret-k")
    assert live_style.is_configured
    with live_style as entered:
        assert entered is live_style
    assert not live_style.is_configured

    raw_trace = Trace.from_run_id(http_client, run_id)
    assert raw_trace.tool_names() == ["remote_tool"]
