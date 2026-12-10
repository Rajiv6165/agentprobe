"""Unit tests for Phase 4 multi-run statistical comparison, distributions, and small-sample honesty."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from agentprobe.diff import (
    ComparisonVerdict,
    DiffPolicy,
    compare,
    compute_cohens_d,
    compute_metric_stats,
    jensen_shannon_divergence,
    permutation_test_means,
)
from agentprobe.models import ErrorDetails, Run, RunStatus, RunTotals, Span, SpanType
from agentprobe.replay.trace import Trace


def _synth_trace(
    tool_names: list[str],
    *,
    tokens: int = 300,
    cost: float = 0.002,
    duration_ms: float = 80.0,
    output: str = "Order verified and updated.",
    has_error: bool = False,
) -> Trace:
    run_id = str(uuid.uuid4())
    t0 = datetime(2026, 4, 1, 9, 0, 0, tzinfo=timezone.utc)
    root = Span(
        run_id=run_id,
        type=SpanType.AGENT,
        name="bot",
        input={"args": ["q"], "kwargs": {}},
        output=output,
        started_at=t0,
        ended_at=t0 + timedelta(milliseconds=duration_ms),
        duration_ms=duration_ms,
    )
    spans: list[Span] = [root]
    for i, t_name in enumerate(tool_names):
        spans.append(
            Span(
                run_id=run_id,
                parent_id=root.id,
                type=SpanType.TOOL,
                name=t_name,
                input={"args": [], "kwargs": {"step": i}},
                output="ok",
                error=ErrorDetails(type="RuntimeError", message="fail")
                if (has_error and i == 0)
                else None,
                started_at=t0 + timedelta(milliseconds=5 + i * 10),
                duration_ms=10.0,
            )
        )
    run = Run(
        id=run_id,
        agent_name="bot",
        status=RunStatus.ERROR if has_error else RunStatus.SUCCESS,
        started_at=t0,
        ended_at=t0 + timedelta(milliseconds=duration_ms),
        totals=RunTotals(total_tokens=tokens, cost=cost, latency_ms=duration_ms),
    )
    return Trace(spans=spans, output=output, run=run)


def test_hand_computed_statistics_primitives() -> None:
    # 1. MetricStats on [10, 20, 30, 40, 50]
    st = compute_metric_stats([10.0, 20.0, 30.0, 40.0, 50.0])
    assert st.n == 5
    assert st.mean == pytest.approx(30.0)
    assert st.median == pytest.approx(30.0)
    # p95 at pos = 0.95 * 4 = 3.8 -> 40 + 0.8 * 10 = 48.0
    assert st.p95 == pytest.approx(48.0)
    # sample variance = 250 -> stdev = sqrt(250) ~= 15.811388
    assert st.stdev == pytest.approx(15.811388, rel=1e-5)

    # 2. Hand-computed Cohen's d: [1,2,3] (mean=2, var=1) vs [4,5,6] (mean=5, var=1) -> pooled_sd=1 -> d=3.0
    d = compute_cohens_d([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    assert d == pytest.approx(3.0)
    assert compute_cohens_d([5.0, 5.0, 5.0], [5.0, 5.0, 5.0]) == 0.0
    assert compute_cohens_d([5.0, 5.0, 5.0], [9.0, 9.0, 9.0]) is None

    # 3. Exact permutation test for completely separated N=5 vs N=5: C(10,5)=252, only 2 splits achieve |diff|=100
    p_exact = permutation_test_means(
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [101.0, 102.0, 103.0, 104.0, 105.0],
        iterations=2000,
        seed=42,
    )
    assert p_exact == pytest.approx(2 / 252, abs=1e-5)

    # Identical distributions yield p = 1.0
    assert permutation_test_means([5.0, 5.0, 5.0], [5.0, 5.0, 5.0]) == 1.0

    # 4. Jensen-Shannon divergence: identical -> 0.0, disjoint -> 1.0
    assert jensen_shannon_divergence({"a->b": 1.0}, {"a->b": 1.0}) == 0.0
    assert jensen_shannon_divergence({"a->b": 1.0}, {"c->d": 1.0}) == pytest.approx(1.0)
    # Known 50/50 split vs pure: P={x:1}, Q={x:0.5, y:0.5} -> M={x:0.75, y:0.25} -> ~0.311278 bits
    js_half = jensen_shannon_divergence({"x": 1.0}, {"x": 0.5, "y": 0.5})
    assert js_half == pytest.approx(0.311278, abs=1e-4)


def test_compare_insufficient_data_when_n_below_three() -> None:
    grp_a = [_synth_trace(["get_order_status"]) for _ in range(2)]
    grp_b = [_synth_trace(["send_email"]) for _ in range(2)]
    res = compare(grp_a, grp_b)
    assert res.verdict == ComparisonVerdict.INSUFFICIENT_DATA
    assert res.insufficient_data is True
    assert all(ms.p_value is None for ms in res.metric_shifts)
    assert all(ts.p_value is None for ts in res.tool_shifts)
    assert "INSUFFICIENT_DATA" in res.render("text", color=False)
    assert "INSUFFICIENT DATA" in res.render("markdown")


def test_compare_determinism_significant_regression_and_no_false_alarm() -> None:
    # Identical / overlapping distribution cohorts -> NO_SIGNIFICANT_CHANGE
    base_group = [
        _synth_trace(
            ["get_order_status", "send_email"], tokens=300 + i * 5, cost=0.002 + i * 0.0001
        )
        for i in range(8)
    ]
    same_group = [
        _synth_trace(
            ["get_order_status", "send_email"], tokens=302 + i * 5, cost=0.002 + i * 0.0001
        )
        for i in range(8)
    ]
    res_clean_1 = compare(base_group, same_group, seed=123, iterations=1000)
    res_clean_2 = compare(base_group, same_group, seed=123, iterations=1000)
    assert res_clean_1.model_dump() == res_clean_2.model_dump()  # strict determinism
    assert res_clean_1.verdict == ComparisonVerdict.NO_SIGNIFICANT_CHANGE
    assert res_clean_1.transition_js_divergence == 0.0

    # Regressed cohort: double tokens/cost + ordering constraint violated (send_email before lookup)
    regressed_group = [
        _synth_trace(
            ["send_email", "get_order_status"],
            tokens=900 + i * 10,
            cost=0.008 + i * 0.0002,
            duration_ms=250.0,
        )
        for i in range(8)
    ]
    pol = DiffPolicy(ordering_constraints=["get_order_status before send_email"])
    res_reg = compare(base_group, regressed_group, policy=pol, seed=42, iterations=1000)
    assert res_reg.verdict == ComparisonVerdict.REGRESSION
    assert res_reg.transition_js_divergence > 0.5
    assert any(f.rule == "ordering_constraint_rate" for f in res_reg.findings)
    assert any(ms.metric == "tokens" and ms.significant for ms in res_reg.metric_shifts)

    # Renderers (text, markdown, json)
    txt = res_reg.render("text", color=False)
    md = res_reg.render("markdown")
    parsed = json.loads(res_reg.render("json"))
    assert "[REGRESSION]" in txt
    assert "## AgentProbe Multi-Run Comparison: 🚨 **REGRESSION**" in md
    assert parsed["verdict"] == "REGRESSION"


def test_compare_within_tolerance_duration_is_no_significant_change() -> None:
    fast = [
        _synth_trace(["get_order_status", "send_email"], duration_ms=100.0 + i) for i in range(10)
    ]
    slightly_slower = [
        _synth_trace(["get_order_status", "send_email"], duration_ms=112.0 + i) for i in range(10)
    ]
    res_default = compare(fast, slightly_slower, policy="default", seed=42, iterations=500)
    assert res_default.verdict == ComparisonVerdict.NO_SIGNIFICANT_CHANGE
    assert any(f.rule == "duration_ms_within_tolerance" for f in res_default.findings)

    res_strict = compare(fast, slightly_slower, policy="strict", seed=42, iterations=500)
    assert res_strict.verdict == ComparisonVerdict.REGRESSION
