"""Tests for AgentProbe Tracer, context managers, and decorators."""

import asyncio
from typing import Any

import pytest

import agentprobe as ap
from agentprobe.models import Run, RunStatus, Span, SpanType
from agentprobe.transport import BaseExporter


class RecordingExporter(BaseExporter):
    """Test exporter that stores runs and spans in memory for assertions."""

    def __init__(self) -> None:
        self.runs: list[Run] = []
        self.spans: list[Span] = []

    def enqueue_run(self, run: Run) -> None:
        self.runs.append(run.model_copy(deep=True))

    def enqueue_span(self, span: Span) -> None:
        self.spans.append(span.model_copy(deep=True))

    def flush(self, timeout: float = 5.0) -> None:
        pass

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def setup_recording_tracer() -> RecordingExporter:
    exporter = RecordingExporter()
    tracer = ap.init(project="test-project", exporter="none")
    tracer.exporter = exporter
    return exporter


def test_span_context_manager_basic(setup_recording_tracer: RecordingExporter) -> None:
    exporter = setup_recording_tracer

    with ap.span("custom_operation", type="tool", model="gpt-4o") as s:
        s.set_input({"query": "hello"})
        s.set_output({"status": "ok"})
        s.set_usage(prompt_tokens=10, completion_tokens=20, cost=0.001)

    assert len(exporter.spans) == 1
    span = exporter.spans[0]
    assert span.name == "custom_operation"
    assert span.type == SpanType.TOOL
    assert span.input == {"query": "hello"}
    assert span.output == {"status": "ok"}
    assert span.duration_ms is not None and span.duration_ms >= 0
    assert span.metadata["model"] == "gpt-4o"
    assert span.metadata["usage"]["total_tokens"] == 30

    # An auto-run was created because no outer run was open
    assert len(exporter.runs) >= 1
    final_run = exporter.runs[-1]
    assert final_run.status == RunStatus.SUCCESS
    assert final_run.totals.step_count == 1
    assert final_run.totals.prompt_tokens == 10
    assert final_run.totals.completion_tokens == 20
    assert final_run.totals.total_tokens == 30
    assert final_run.totals.cost == 0.001


def test_agent_and_tool_nesting(setup_recording_tracer: RecordingExporter) -> None:
    exporter = setup_recording_tracer

    @ap.trace_tool(name="search_database")
    def search_db(q: str) -> list[str]:
        with ap.span("embedding_model", type="llm", model="text-embedding-3-small") as s:
            s.set_usage(prompt_tokens=5, completion_tokens=0, cost=0.0001)
        return [f"result for {q}"]

    @ap.trace_agent(name="customer_agent", version="2.1", tags=["prod", "v2"])
    def run_agent(question: str) -> str:
        results = search_db(question)
        with ap.span("chat_completion", type="llm", model="gpt-4o") as s:
            s.set_output("Here is your answer")
            s.set_usage(prompt_tokens=50, completion_tokens=25, cost=0.002)
        return f"Answer based on {results[0]}"

    out = run_agent("test query")
    assert "Answer based on result for test query" in out

    # We expect 4 spans:
    # 1. embedding_model (child of search_database)
    # 2. search_database (child of customer_agent)
    # 3. chat_completion (child of customer_agent)
    # 4. customer_agent (root, no parent)
    assert len(exporter.spans) == 4

    agent_span = next(s for s in exporter.spans if s.name == "customer_agent")
    tool_span = next(s for s in exporter.spans if s.name == "search_database")
    embed_span = next(s for s in exporter.spans if s.name == "embedding_model")
    llm_span = next(s for s in exporter.spans if s.name == "chat_completion")

    assert agent_span.parent_id is None
    assert tool_span.parent_id == agent_span.id
    assert embed_span.parent_id == tool_span.id
    assert llm_span.parent_id == agent_span.id

    assert all(s.run_id == agent_span.run_id for s in exporter.spans)

    final_run = exporter.runs[-1]
    assert final_run.status == RunStatus.SUCCESS
    assert final_run.agent_name == "customer_agent"
    assert final_run.agent_version == "2.1"
    assert final_run.tags == ["prod", "v2"]
    assert final_run.totals.step_count == 4
    assert final_run.totals.prompt_tokens == 55
    assert final_run.totals.completion_tokens == 25
    assert final_run.totals.total_tokens == 80


@pytest.mark.asyncio
async def test_async_agent_and_tool_nesting(setup_recording_tracer: RecordingExporter) -> None:
    exporter = setup_recording_tracer

    @ap.trace_tool(name="async_calculator")
    async def async_calc(x: int, y: int) -> int:
        await asyncio.sleep(0.01)
        return x + y

    @ap.trace_agent(name="async_support_agent")
    async def async_agent() -> int:
        async with ap.span("async_prep", type="llm"):
            await asyncio.sleep(0.01)
        res = await async_calc(10, 20)
        return res

    result = await async_agent()
    assert result == 30

    assert len(exporter.spans) == 3
    root_span = next(s for s in exporter.spans if s.name == "async_support_agent")
    prep_span = next(s for s in exporter.spans if s.name == "async_prep")
    calc_span = next(s for s in exporter.spans if s.name == "async_calculator")

    assert prep_span.parent_id == root_span.id
    assert calc_span.parent_id == root_span.id
    assert root_span.parent_id is None


def test_exception_capture_and_reraise(setup_recording_tracer: RecordingExporter) -> None:
    exporter = setup_recording_tracer

    @ap.trace_tool(name="failing_tool")
    def failing_tool() -> None:
        raise ValueError("Simulated tool crash")

    @ap.trace_agent(name="resilient_agent")
    def run_agent() -> None:
        failing_tool()

    with pytest.raises(ValueError, match="Simulated tool crash"):
        run_agent()

    # The exception must be captured on the failing span AND parent agent span
    assert len(exporter.spans) == 2
    tool_span = next(s for s in exporter.spans if s.name == "failing_tool")
    agent_span = next(s for s in exporter.spans if s.name == "resilient_agent")

    assert tool_span.error is not None
    assert tool_span.error.type == "ValueError"
    assert "Simulated tool crash" in tool_span.error.message
    assert tool_span.error.traceback is not None

    assert agent_span.error is not None
    assert agent_span.error.type == "ValueError"

    # Run status must be set to ERROR
    final_run = exporter.runs[-1]
    assert final_run.status == RunStatus.ERROR


def test_timing_monotonicity_and_bounds(setup_recording_tracer: RecordingExporter) -> None:
    exporter = setup_recording_tracer

    @ap.trace_agent(name="timed_agent")
    def timed_agent() -> str:
        with ap.span("inner_op", type=SpanType.TOOL):
            import time

            time.sleep(0.01)
        return "done"

    timed_agent()

    assert len(exporter.spans) == 2
    for s in exporter.spans:
        assert s.started_at is not None
        assert s.ended_at is not None
        assert s.ended_at >= s.started_at
        assert s.duration_ms is not None
        assert s.duration_ms >= 5.0  # monotonic counter captured sleep duration

    run = exporter.runs[-1]
    assert run.started_at is not None
    assert run.ended_at is not None
    assert run.ended_at >= run.started_at
    assert run.totals.latency_ms >= 5.0


def test_span_metadata_update_and_explicit_run_id(
    setup_recording_tracer: RecordingExporter,
) -> None:
    exporter = setup_recording_tracer
    with ap.span("manual_span", type="tool", run_id="custom-run-123") as s:
        s.update_metadata({"region": "us-east", "retry": 1})
        s.set_error_details(ap.ErrorDetails(type="CustomErr", message="manual err", traceback=None))

    assert len(exporter.spans) == 1
    sp = exporter.spans[0]
    assert sp.run_id == "custom-run-123"
    assert sp.metadata["region"] == "us-east"
    assert sp.metadata["retry"] == 1
    assert sp.error is not None and sp.error.type == "CustomErr"


@pytest.mark.asyncio
async def test_async_agent_exception_sets_run_error(
    setup_recording_tracer: RecordingExporter,
) -> None:
    exporter = setup_recording_tracer

    @ap.trace_agent(name="async_fail_agent")
    async def fail_async() -> str:
        await asyncio.sleep(0.001)
        raise RuntimeError("async agent crash")

    with pytest.raises(RuntimeError, match="async agent crash"):
        await fail_async()

    assert exporter.runs[-1].status == RunStatus.ERROR
    assert exporter.spans[-1].error is not None
    assert exporter.spans[-1].error.type == "RuntimeError"


@pytest.mark.asyncio
async def test_replay_error_mock_and_skip_branches() -> None:
    from agentprobe.cassette import Cassette, Interaction
    from agentprobe.replay import Mock, areplay, replay

    # Build cassette with recorded errors on tool and llm
    err_details = ap.ErrorDetails(type="ValueError", message="recorded failure")
    cas = Cassette(
        name="err_cas",
        agent_name="err_agent",
        interactions=[
            Interaction(
                index=0,
                kind="tool",
                name="t_err",
                request={"args": [], "kwargs": {}},
                error=err_details,
                request_fingerprint=ap.cassette.compute_fingerprint({"args": [], "kwargs": {}}),
            ),
            Interaction(
                index=1,
                kind="llm",
                name="l_err",
                request={"args": [], "kwargs": {}},
                error=err_details,
                request_fingerprint=ap.cassette.compute_fingerprint({"args": [], "kwargs": {}}),
            ),
        ],
    )

    @ap.trace_tool(name="t_err")
    def t_err() -> str:
        return "ok"

    @ap.trace_llm(name="l_err")
    def l_err() -> str:
        return "ok"

    @ap.trace_tool(name="t_skip")
    def t_skip() -> str:
        return "should_skip"

    @ap.trace_llm(name="l_skip")
    def l_skip() -> str:
        return "should_skip"

    with pytest.raises(RuntimeError, match="Replayed tool error: recorded failure"):
        replay(t_err, cas)

    with pytest.raises(RuntimeError, match="Replayed LLM error: recorded failure"):
        replay(l_err, cas)

    # Test Mock override (error & value) + capture mock + skip
    def run_overrides() -> tuple[Any, Any, Any]:
        c1 = ap.capture("cap_mock", lambda: "live_cap")
        res_skip = t_skip()
        res_llm_skip = l_skip()
        return c1, res_skip, res_llm_skip

    r_res = replay(
        run_overrides,
        Cassette(name="empty", agent_name="empty", interactions=[]),
        overrides={"cap_mock": Mock(value="mocked_cap")},
        on_miss="skip",
    )
    assert r_res.output == ("mocked_cap", None, None)

    # Test Mock error
    def run_mock_err() -> str:
        return t_skip()

    with pytest.raises(ZeroDivisionError, match="mock div"):
        replay(
            run_mock_err,
            Cassette(name="empty", agent_name="empty", interactions=[]),
            overrides={"t_skip": Mock(error=ZeroDivisionError("mock div"))},
        )

    # Async error, mock, skip
    @ap.trace_tool(name="t_err")
    async def async_t_err() -> str:
        return "ok"

    @ap.trace_llm(name="l_err")
    async def async_l_err() -> str:
        return "ok"

    @ap.trace_tool(name="t_mock")
    async def async_t_mock() -> str:
        return "ok"

    @ap.trace_llm(name="l_mock")
    async def async_l_mock() -> str:
        return "ok"

    with pytest.raises(RuntimeError, match="Replayed tool error: recorded failure"):
        await areplay(async_t_err, cas)

    with pytest.raises(RuntimeError, match="Replayed LLM error: recorded failure"):
        await areplay(async_l_err, cas)

    res_async = await areplay(
        async_t_mock,
        Cassette(name="empty", agent_name="empty", interactions=[]),
        overrides={"t_mock": Mock(value="async_mock_val")},
    )
    assert res_async.output == "async_mock_val"

    res_async_llm_skip = await areplay(
        async_l_mock,
        Cassette(name="empty", agent_name="empty", interactions=[]),
        on_miss="skip",
    )
    assert res_async_llm_skip.output is None
