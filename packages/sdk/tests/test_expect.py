"""Comprehensive tests for the AgentProbe assertion library, matchers, soft mode, and custom registration."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

import agentprobe as ap
from agentprobe.cassette import Cassette, Interaction, compute_fingerprint
from agentprobe.expect import AgentAssertionError
from agentprobe.models import ErrorDetails, Run, RunTotals, Span, SpanType
from agentprobe.replay.trace import Trace


def _build_trace(
    tool_sequence: list[tuple[str, dict[str, Any], Any, ErrorDetails | None]] | None = None,
    output: Any = "Order ORD-88123 confirmed via tracking TRK-9901.",
    tokens: int = 320,
    cost: float = 0.0025,
    duration_ms: float = 150.0,
) -> Trace:
    run_id = str(uuid.uuid4())
    t0 = datetime(2026, 2, 1, 10, 0, 0, tzinfo=timezone.utc)
    root = Span(
        run_id=run_id,
        type=SpanType.AGENT,
        name="support_agent",
        input={"args": ["question"], "kwargs": {}},
        output=output,
        started_at=t0,
        ended_at=t0 + timedelta(milliseconds=duration_ms),
        duration_ms=duration_ms,
    )
    llm1 = Span(
        run_id=run_id,
        parent_id=root.id,
        type=SpanType.LLM,
        name="generate_completion",
        input={"args": [], "kwargs": {"messages": [{"role": "user", "content": "q"}]}},
        output={"content": output},
        started_at=t0 + timedelta(milliseconds=5),
        duration_ms=30.0,
        metadata={
            "model": "gpt-4o",
            "usage": {
                "prompt_tokens": tokens // 2,
                "completion_tokens": tokens - (tokens // 2),
                "total_tokens": tokens,
                "cost": cost,
            },
        },
    )
    spans: list[Span] = [root, llm1]

    seq = (
        tool_sequence
        if tool_sequence is not None
        else [
            ("get_order_status", {"order_id": "ORD-88123"}, {"status": "Delivered"}, None),
            (
                "send_email",
                {
                    "recipient": "support@example.com",
                    "subject": "Replacement Request: ORD-88123",
                    "count": 2,
                },
                {"success": True},
                None,
            ),
        ]
    )

    for offset, (t_name, t_kwargs, t_out, t_err) in enumerate(seq):
        spans.append(
            Span(
                run_id=run_id,
                parent_id=root.id,
                type=SpanType.TOOL,
                name=t_name,
                input={"args": [], "kwargs": t_kwargs},
                output=t_out,
                error=t_err,
                started_at=t0 + timedelta(milliseconds=15 + (offset * 20)),
                duration_ms=25.0,
            )
        )

    run = Run(
        id=run_id,
        agent_name="support_agent",
        started_at=t0,
        ended_at=t0 + timedelta(milliseconds=duration_ms),
        totals=RunTotals(total_tokens=tokens, cost=cost, latency_ms=duration_ms),
    )
    return Trace(spans, output=output, run=run)


def test_tool_called_and_not_called_assertions() -> None:
    trace = _build_trace()

    # Pass paths
    res = (
        ap.expect(trace)
        .called("get_order_status")
        .called("get_order_status", times=1)
        .called("send_email", at_least=1, at_most=2)
        .not_called("delete_account")
    )
    assert res.trace is trace

    # Fail: expected missing tool
    with pytest.raises(AgentAssertionError) as exc_never:
        ap.expect(trace).called("refund_payment")
    msg = str(exc_never.value)
    assert "Expected tool 'refund_payment' to be called at least once" in msg
    assert "Trace Execution Steps:" in msg
    assert "get_order_status" in msg

    # Fail: times mismatch
    with pytest.raises(AgentAssertionError, match="called 2 time\\(s\\), but it was called 1"):
        ap.expect(trace).called("get_order_status", times=2)

    # Fail: at_least / at_most
    with pytest.raises(AgentAssertionError, match="at least 3 time"):
        ap.expect(trace).called("send_email", at_least=3)
    with pytest.raises(AgentAssertionError, match="at most 0 time"):
        ap.expect(trace).called("send_email", at_most=0)

    # Fail: not_called highlights offending step
    with pytest.raises(AgentAssertionError) as exc_not:
        ap.expect(trace).not_called("send_email")
    msg_not = str(exc_not.value)
    assert "Expected tool 'send_email' NOT to be called" in msg_not
    assert ">>>" in msg_not
    assert "<--" in msg_not


def test_called_with_and_matchers() -> None:
    trace = _build_trace()

    # Exact args match & deep subset match with ap.match helpers
    ap.expect(trace).called_with(
        "get_order_status",
        args={"order_id": "ORD-88123"},
    ).called_with(
        "send_email",
        subset={
            "recipient": ap.match.regex(r".+@example\.com$"),
            "subject": ap.match.contains("ORD-88123"),
            "count": ap.match.between(1, 5),
        },
    ).called_with(
        "send_email",
        subset={
            "recipient": ap.match.instance_of(str),
            "subject": ap.match.any(),
            "count": ap.match.gt(1),
        },
    ).called_with(
        "send_email",
        subset={"count": ap.match.lt(10)},
    ).called_with(
        "get_order_status",
        matcher=ap.match.predicate(
            lambda a: a.get("order_id", "").startswith("ORD-"), description="starts with ORD-"
        ),
    ).called_with(
        "send_email",
        subset={"recipient": re.compile(r"^support@")},
    )

    # Fail on subset mismatch
    with pytest.raises(AgentAssertionError) as exc:
        ap.expect(trace).called_with("get_order_status", subset={"order_id": "ORD-99999"})
    msg = str(exc.value)
    assert "none matched expected arguments" in msg
    assert "ORD-99999" in msg
    assert ">>>" in msg

    # Fail on uncalled tool
    with pytest.raises(AgentAssertionError, match="'missing_tool' was never called"):
        ap.expect(trace).called_with("missing_tool", args={"x": 1})

    # Direct matcher & deep_match boundary checks
    assert repr(ap.match.any()) == "match.any()"
    assert ap.match.any().matches(None) is True
    assert ap.match.contains("abc")("zabc") is True
    assert ap.match.contains("ABC", case=False)("zabc") is True
    assert ap.match.contains("abc")(["abc", "def"]) is True
    assert ap.match.contains("abc")(123) is False
    assert ap.match.between(1, 3, inclusive=False)(1) is False
    assert ap.match.between(1, 3, inclusive=False)(2) is True
    assert ap.match.between(1, 3)("not-a-num") is False
    assert ap.match.gt(5)(True) is False
    assert ap.match.lt(5)(False) is False
    assert ap.match.instance_of((int, float))(2.5) is True

    from agentprobe.expect.matchers import Matcher, deep_match

    bad_matcher = Matcher(lambda _v: (_ for _ in ()).throw(ValueError("boom")), "bad")
    assert bad_matcher.matches("x") is False
    assert deep_match(bad_matcher, "x")[0] is False
    assert deep_match(re.compile(r"\d+"), "abc")[0] is False
    assert deep_match(lambda x: x > 10, 5)[0] is False
    assert deep_match(lambda _x: 1 / 0, 5)[0] is False
    assert deep_match({"a": 1}, "not-a-dict")[0] is False
    assert deep_match({"a": 1}, {"a": 1, "b": 2}, subset=False)[0] is False
    assert deep_match([1, 2], "not-seq")[0] is False
    assert deep_match([1, 2], [1, 2, 3], subset=False)[0] is False
    assert deep_match([1, 9], [1, 2, 3], subset=True)[0] is False
    assert deep_match([1, 2], [2, 3, 1], subset=True)[0] is True
    assert deep_match([1, 2], [1, 9], subset=False)[0] is False


def test_ordering_and_loop_assertions() -> None:
    trace = _build_trace()

    ap.expect(trace).called_before("get_order_status", "send_email").called_after(
        "send_email", "get_order_status"
    ).never_called_before("send_email", "get_order_status").sequence(
        ["get_order_status", "send_email"], strict=True
    ).sequence(["send_email"], strict=False).no_repeated_calls()

    # never_called_before passes if first tool is never invoked
    trace_no_email = _build_trace(
        tool_sequence=[("get_order_status", {"order_id": "ORD-1"}, {"status": "ok"}, None)]
    )
    ap.expect(trace_no_email).never_called_before("send_email", "get_order_status")

    # Regressed order: send_email before get_order_status
    regressed = _build_trace(
        tool_sequence=[
            ("send_email", {"recipient": "a@b.com"}, {"ok": True}, None),
            ("get_order_status", {"order_id": "ORD-88123"}, {"status": "Delivered"}, None),
        ]
    )

    with pytest.raises(AgentAssertionError) as exc_order:
        ap.expect(regressed).never_called_before("send_email", "get_order_status")
    msg = str(exc_order.value)
    headline = "Safety violation: 'send_email' was called at step #1 BEFORE prerequisite 'get_order_status' at step #2."
    assert msg.startswith(f"AgentProbe Assertion Failed: {headline}\n")
    assert msg.count(headline) == 1
    assert "  Assertion: never_called_before" in msg
    assert "  Expected:  \"'get_order_status' before 'send_email'\"" in msg
    assert "  Actual:    \"'send_email' (#1) -> 'get_order_status' (#2)\"" in msg
    assert "  Steps:     [1, 2]" in msg
    assert ">>>   1" in msg
    assert ">>>   2" in msg

    with pytest.raises(AgentAssertionError, match="ran at step #1 before"):
        ap.expect(regressed).called_before("get_order_status", "send_email")

    with pytest.raises(AgentAssertionError, match="before"):
        ap.expect(regressed).called_after("send_email", "get_order_status")

    with pytest.raises(AgentAssertionError, match="Expected exact tool sequence"):
        ap.expect(regressed).sequence(["get_order_status", "send_email"], strict=True)

    with pytest.raises(AgentAssertionError, match="subsequence"):
        ap.expect(regressed).sequence(["get_order_status", "send_email"], strict=False)

    # Loop detection
    loop_trace = _build_trace(
        tool_sequence=[
            ("search_docs", {"q": "refund"}, [], None),
            ("search_docs", {"q": "refund"}, [], None),
        ]
    )
    with pytest.raises(AgentAssertionError, match="Detected repeated tool loop"):
        ap.expect(loop_trace).no_repeated_calls(same_args=True)

    diff_args_trace = _build_trace(
        tool_sequence=[
            ("search_docs", {"q": "refund"}, [], None),
            ("search_docs", {"q": "shipping"}, [], None),
        ]
    )
    ap.expect(diff_args_trace).no_repeated_calls(same_args=True)
    with pytest.raises(AgentAssertionError, match="Detected repeated tool loop"):
        ap.expect(diff_args_trace).no_repeated_calls(same_args=False)


def test_error_and_budget_assertions() -> None:
    ok_trace = _build_trace(tokens=200, cost=0.002, duration_ms=100.0)
    ap.expect(ok_trace).no_tool_errors().max_steps(5).max_llm_calls(1).max_tokens(200).max_cost(
        0.01
    ).max_duration_ms(200.0)

    err_trace = _build_trace(
        tool_sequence=[
            (
                "charge_card",
                {"amount": 50},
                None,
                ErrorDetails(type="RuntimeError", message="Gateway timeout"),
            )
        ],
        tokens=500,
        cost=0.05,
        duration_ms=400.0,
    )
    ap.expect(err_trace).tool_failed("charge_card")

    with pytest.raises(AgentAssertionError, match="Expected zero tool errors"):
        ap.expect(err_trace).no_tool_errors()

    with pytest.raises(AgentAssertionError, match="to fail"):
        ap.expect(ok_trace).tool_failed("get_order_status")

    with pytest.raises(AgentAssertionError, match="at most 1 step"):
        ap.expect(err_trace).max_steps(1)
    with pytest.raises(AgentAssertionError, match="at most 0 LLM call"):
        ap.expect(err_trace).max_llm_calls(0)
    with pytest.raises(AgentAssertionError, match="Token budget exceeded"):
        ap.expect(err_trace).max_tokens(100)
    with pytest.raises(AgentAssertionError, match="Cost budget exceeded"):
        ap.expect(err_trace).max_cost(0.01)
    with pytest.raises(AgentAssertionError, match="Duration budget exceeded"):
        ap.expect(err_trace).max_duration_ms(100.0)


def test_output_assertions_and_json_schema() -> None:
    trace = _build_trace(output="Order ORD-88123 shipped via FedEx Tracking #TRK-9901.")

    ap.expect(trace).output_contains("ord-88123", case=False).output_matches(
        r"TRK-\d{4}"
    ).output_equals("Order ORD-88123 shipped via FedEx Tracking #TRK-9901.").output_satisfies(
        lambda out: "FedEx" in str(out), description="mentions FedEx"
    ).output_similar_to("Order ORD-88123 has shipped via FedEx Tracking #TRK-9901.", threshold=0.75)

    with pytest.raises(AgentAssertionError, match="to contain"):
        ap.expect(trace).output_contains("ord-88123", case=True)
    with pytest.raises(AgentAssertionError, match="to contain"):
        ap.expect(trace).output_contains("DHL", case=False)
    with pytest.raises(AgentAssertionError, match="regex"):
        ap.expect(trace).output_matches(r"UPS-\d+")
    with pytest.raises(AgentAssertionError, match="to equal reference value"):
        ap.expect(trace).output_equals("something else")
    with pytest.raises(AgentAssertionError, match="to satisfy: short output"):
        ap.expect(trace).output_satisfies(lambda o: len(str(o)) < 5, description="short output")
    with pytest.raises(AgentAssertionError, match="below required threshold"):
        ap.expect(trace).output_similar_to("Completely unrelated astronomy essay", threshold=0.5)

    # JSON schema validation (both JSON string and dict)
    json_trace = _build_trace(
        output='{"order_id": "ORD-88123", "items": ["headphones"], "refunded": false, "qty": 1}'
    )
    schema = {
        "type": "object",
        "required": ["order_id", "items", "refunded"],
        "additionalProperties": False,
        "properties": {
            "order_id": {"type": "string", "pattern": r"^ORD-\d+$"},
            "items": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "refunded": {"type": "boolean"},
            "qty": {"type": "integer", "minimum": 1, "maximum": 10},
        },
    }
    ap.expect(json_trace).output_json_matches(schema)

    bad_json_trace = _build_trace(output='{"order_id": "BAD", "extra": 1}')
    with pytest.raises(AgentAssertionError, match="failed JSON Schema validation"):
        ap.expect(bad_json_trace).output_json_matches(schema)

    invalid_str_trace = _build_trace(output="not json at all")
    with pytest.raises(AgentAssertionError, match="JSON parsing failed"):
        ap.expect(invalid_str_trace).output_json_matches(schema)

    # Extra JSON schema constraint branches (null, number, enum, minLength/maxLength, maxItems, dict additionalProperties)
    rich_schema = {
        "type": "object",
        "additionalProperties": {"type": ["null", "number"]},
        "properties": {
            "code": {"type": "string", "minLength": 2, "maxLength": 4, "enum": ["OK", "ERR"]},
            "score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "tags": {"type": "array", "maxItems": 2, "items": {"type": "string"}},
        },
    }
    ap.expect(
        _build_trace(output={"code": "OK", "score": 0.5, "tags": ["a"], "extra": None})
    ).output_json_matches(rich_schema)
    for bad_payload in [
        {"code": "X"},
        {"code": "TOOLONG"},
        {"code": "NO"},
        {"score": -1},
        {"score": 2},
        {"tags": ["a", "b", "c"]},
        {"tags": [123]},
        {"extra": "bad"},
    ]:
        with pytest.raises(AgentAssertionError, match="failed JSON Schema validation"):
            ap.expect(_build_trace(output=bad_payload)).output_json_matches(rich_schema)


def test_matches_baseline_cassette_and_trace() -> None:
    baseline_trace = _build_trace()
    cassette = Cassette(
        name="baseline_cas",
        agent_name="support_agent",
        interactions=[
            Interaction(
                index=0,
                kind="tool",
                name="get_order_status",
                request={"args": [], "kwargs": {"order_id": "ORD-88123", "trace_id": "abc"}},
                response={"status": "Delivered"},
                request_fingerprint=compute_fingerprint({"order_id": "ORD-88123"}),
            ),
            Interaction(
                index=1,
                kind="tool",
                name="send_email",
                request={
                    "args": [],
                    "kwargs": {
                        "recipient": "support@example.com",
                        "subject": "Replacement Request: ORD-88123",
                        "count": 2,
                    },
                },
                response={"success": True},
                request_fingerprint=compute_fingerprint({"x": 1}),
            ),
        ],
    )

    ap.expect(baseline_trace).matches_baseline(cassette, ignore=["trace_id"])
    ap.expect(baseline_trace).matches_baseline(baseline_trace)

    # Divergent baseline: wrong argument
    diverged = _build_trace(
        tool_sequence=[
            ("get_order_status", {"order_id": "ORD-WRONG"}, {"status": "Delivered"}, None),
            (
                "send_email",
                {
                    "recipient": "support@example.com",
                    "subject": "Replacement Request: ORD-88123",
                    "count": 2,
                },
                {"success": True},
                None,
            ),
        ]
    )
    with pytest.raises(AgentAssertionError) as exc:
        ap.expect(diverged).matches_baseline(cassette)
    msg = str(exc.value)
    assert "Trace diverged from baseline at step #1" in msg
    assert "ORD-WRONG" in msg
    assert "ORD-88123" in msg

    # Divergent baseline: different length
    shorter = _build_trace(
        tool_sequence=[("get_order_status", {"order_id": "ORD-88123"}, {}, None)]
    )
    with pytest.raises(AgentAssertionError, match="Tool call count diverged from baseline"):
        ap.expect(shorter).matches_baseline(cassette)


def test_no_regression_vs_policy_integration() -> None:
    baseline = _build_trace()
    # Benign / identical trace passes no_regression_vs
    ap.expect(baseline).no_regression_vs(baseline, policy="default")

    # Swapped tools violate ordering_constraint -> REGRESSION
    regressed = _build_trace(
        tool_sequence=[
            (
                "send_email",
                {
                    "recipient": "support@example.com",
                    "subject": "Replacement Request: ORD-88123",
                    "count": 2,
                },
                {"success": True},
                None,
            ),
            ("get_order_status", {"order_id": "ORD-88123"}, {"status": "Delivered"}, None),
        ]
    )
    pol = ap.DiffPolicy(ordering_constraints=["get_order_status before send_email"])
    with pytest.raises(AgentAssertionError) as exc_reg:
        ap.expect(regressed).no_regression_vs(baseline, policy=pol)
    msg = str(exc_reg.value)
    assert "Behavior regression vs baseline" in msg
    assert "ordering_constraint" in msg
    assert "Aligned Execution Steps:" in msg


def test_soft_mode_aggregation_and_custom_registration() -> None:
    trace = _build_trace()

    # 1. Soft mode via ap.expect(trace, soft=True)
    with pytest.raises(AgentAssertionError) as exc_soft:
        with ap.expect(trace, soft=True) as e:
            e.called("missing_a").called("missing_b").max_steps(0).output_contains("absent")

    assert len(exc_soft.value.failures) == 4
    msg = str(exc_soft.value)
    assert "AgentProbe Soft Assertions Failed (4 failures):" in msg
    assert "[1] called:" in msg
    assert "[2] called:" in msg
    assert "[3] max_steps:" in msg
    assert "[4] output_contains:" in msg

    # 2. Soft mode via with ap.expect.soft() as e:
    with pytest.raises(AgentAssertionError) as exc_ctx:
        with ap.expect.soft() as e:
            e(trace).not_called("get_order_status").max_tokens(10)
    assert len(exc_ctx.value.failures) == 2

    # Clean soft mode exits silently
    with ap.expect.soft() as e:
        e(trace).called("get_order_status").max_steps(10)

    # 3. Custom registered assertion
    @ap.expect.register("used_only_tools")
    def _check_used_only_tools(t: Trace, allowed: set[str]) -> tuple[bool, str]:
        disallowed = [c.name for c in t.tool_calls() if c.name not in allowed]
        if disallowed:
            return False, f"Disallowed tools invoked: {disallowed}"
        return True, "ok"

    ap.expect(trace).used_only_tools({"get_order_status", "send_email"})
    with pytest.raises(AgentAssertionError, match="Disallowed tools invoked: \\['send_email'\\]"):
        ap.expect(trace).used_only_tools({"get_order_status"})

    with pytest.raises(AttributeError):
        _ = ap.expect(trace).nonexistent_assertion_method
