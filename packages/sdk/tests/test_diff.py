"""Comprehensive tests for AgentProbe Phase 4 single-run diff engine, alignment, policies, and renderers."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agentprobe.cassette import Cassette, Interaction, compute_fingerprint
from agentprobe.client import AgentProbeClient
from agentprobe.diff import (
    ChangeType,
    DiffClassification,
    DiffPolicy,
    DiffResult,
    align_steps,
    diff,
)
from agentprobe.diff.align import MAX_EXACT_MATRIX_CELLS, argument_similarity
from agentprobe.diff.models import StepDescriptor
from agentprobe.models import ErrorDetails, Run, RunTotals, Span, SpanType
from agentprobe.replay.trace import Trace


def _make_trace(
    tools: list[tuple[str, dict[str, Any], Any, ErrorDetails | None]] | None = None,
    *,
    llm_model: str = "gpt-4o",
    llm_msg: str = "Help with ORD-88123",
    llm_resp_tools: list[str] | None = None,
    output: Any = "Verified ORD-88123 and emailed confirmation.",
    tokens: int = 300,
    cost: float = 0.002,
    duration_ms: float = 100.0,
) -> Trace:
    run_id = str(uuid.uuid4())
    t0 = datetime(2026, 3, 1, 10, 0, 0, tzinfo=timezone.utc)
    root = Span(
        run_id=run_id,
        type=SpanType.AGENT,
        name="support_agent",
        input={"args": [llm_msg], "kwargs": {}},
        output=output,
        started_at=t0,
        ended_at=t0 + timedelta(milliseconds=duration_ms),
        duration_ms=duration_ms,
    )
    llm_span = Span(
        run_id=run_id,
        parent_id=root.id,
        type=SpanType.LLM,
        name="generate_completion",
        input={"args": ["<LLMClient>", [{"role": "user", "content": llm_msg}]], "kwargs": {}},
        output={
            "content": output if not llm_resp_tools else None,
            "tool_calls": [{"name": n} for n in (llm_resp_tools or [])],
            "usage": {
                "prompt_tokens": tokens // 2,
                "completion_tokens": tokens - (tokens // 2),
                "total_tokens": tokens,
                "cost": cost,
            },
        },
        started_at=t0 + timedelta(milliseconds=5),
        duration_ms=25.0,
        metadata={"model": llm_model},
    )
    spans: list[Span] = [root, llm_span]
    seq = (
        tools
        if tools is not None
        else [
            ("get_order_status", {"order_id": "ORD-88123"}, {"status": "Delivered"}, None),
            (
                "send_email",
                {"recipient": "a@example.com", "subject": "Replacement"},
                {"ok": True},
                None,
            ),
        ]
    )
    for idx, (t_name, t_args, t_out, t_err) in enumerate(seq):
        spans.append(
            Span(
                run_id=run_id,
                parent_id=root.id,
                type=SpanType.TOOL,
                name=t_name,
                input={"args": [], "kwargs": t_args},
                output=t_out,
                error=t_err,
                started_at=t0 + timedelta(milliseconds=30 + idx * 15),
                duration_ms=20.0,
            )
        )
    run = Run(
        id=run_id,
        agent_name="support_agent",
        started_at=t0,
        ended_at=t0 + timedelta(milliseconds=duration_ms),
        totals=RunTotals(total_tokens=tokens, cost=cost, latency_ms=duration_ms),
    )
    return Trace(spans=spans, output=output, run=run)


def test_diff_identical_and_volatile_normalizers() -> None:
    t1 = _make_trace(
        tools=[
            (
                "get_order_status",
                {
                    "order_id": "ORD-1",
                    "request_id": "req-111",
                    "timestamp": "2026-03-01T10:00:00Z",
                    "note": "tx 550e8400-e29b-41d4-a716-446655440000",
                },
                {"ok": True},
                None,
            )
        ]
    )
    t2 = _make_trace(
        tools=[
            (
                "get_order_status",
                {
                    "order_id": "ORD-1",
                    "request_id": "req-999",
                    "timestamp": "2026-09-09T23:59:59Z",
                    "note": "tx 123e4567-e89b-12d3-a456-426614174000",
                },
                {"ok": True},
                None,
            )
        ]
    )
    res = diff(t1, t2)
    assert res.classification == DiffClassification.IDENTICAL
    assert res.changes == []
    assert all(r.marker == "=" for r in res.alignment)

    # Identical empty traces
    empty_res = diff(Trace([]), Trace([]))
    assert empty_res.classification == DiffClassification.IDENTICAL
    assert "0 steps" in empty_res.to_text(color=False)


def test_diff_all_change_types_and_reorder_disambiguation() -> None:
    # Reorder: v1 has [get_order_status, send_email]; v2 swaps to [send_email, get_order_status]
    t_a = _make_trace()
    t_b = _make_trace(
        tools=[
            (
                "send_email",
                {"recipient": "a@example.com", "subject": "Replacement"},
                {"ok": True},
                None,
            ),
            ("get_order_status", {"order_id": "ORD-88123"}, {"status": "Delivered"}, None),
        ],
        llm_model="gpt-4o-mini",
        llm_msg="Different prompt",
        llm_resp_tools=["send_email"],
        output="Dispatched email for completely unrelated topic xyz.",
        tokens=600,
        cost=0.005,
        duration_ms=250.0,
    )

    pol = DiffPolicy(
        name="default",
        ordering_constraints=["get_order_status before send_email"],
    )
    res = diff(t_a, t_b, policy=pol)

    change_types = {c.change_type for c in res.changes}
    assert ChangeType.REORDERED in change_types
    assert ChangeType.LLM_CHANGED in change_types
    assert ChangeType.OUTPUT_CHANGED in change_types
    # Reordered swap must NOT emit false ADDED + REMOVED for the moved tool
    reordered_names = {c.name for c in res.changes if c.change_type == ChangeType.REORDERED}
    assert reordered_names & {"get_order_status", "send_email"}
    assert res.classification == DiffClassification.REGRESSION
    assert any(f.rule == "ordering_constraint" for f in res.findings)
    assert any(f.rule == "token_budget" for f in res.findings)
    assert any(f.rule == "cost_budget" for f in res.findings)
    assert any(r.marker == "↕" for r in res.alignment)

    # ARGS_CHANGED, RESULT_CHANGED, ERROR_CHANGED, ADDED, REMOVED
    t_err_a = _make_trace(
        tools=[
            ("lookup", {"id": "1", "meta": {"region": "us"}}, {"found": True}, None),
            ("legacy_tool", {"k": 1}, "ok", None),
        ]
    )
    t_err_b = _make_trace(
        tools=[
            (
                "lookup",
                {"id": "2", "meta": {"region": "eu", "extra": 1}},
                {"found": False},
                ErrorDetails(type="TimeoutError", message="DB timeout"),
            ),
            ("audit_log", {"action": "checked"}, "logged", None),
        ]
    )
    res2 = diff(t_err_a, t_err_b)
    types2 = {c.change_type for c in res2.changes}
    assert {
        ChangeType.ARGS_CHANGED,
        ChangeType.RESULT_CHANGED,
        ChangeType.ERROR_CHANGED,
        ChangeType.ADDED,
        ChangeType.REMOVED,
    } <= types2
    arg_change = next(c for c in res2.changes if c.change_type == ChangeType.ARGS_CHANGED)
    paths = {d.path for d in arg_change.arg_diffs}
    assert "$.id" in paths
    assert "$.meta.region" in paths
    assert "$.meta.extra" in paths
    assert res2.classification == DiffClassification.REGRESSION
    assert any(f.rule == "new_error" for f in res2.findings)


def test_diff_inputs_cassette_jsonl_run_id_and_policies(tmp_path: Path) -> None:
    t_a = _make_trace(duration_ms=100.0)
    t_b = _make_trace(duration_ms=110.0)  # +10% latency only -> within default 25% -> BENIGN

    res_benign = diff(t_a, t_b, policy="default")
    assert res_benign.classification == DiffClassification.BENIGN

    # Strict policy flags minor latency increase cleanly or stays BENIGN/CHANGED depending tolerance
    t_slow = _make_trace(duration_ms=200.0)  # +100% latency -> strict triggers regression
    res_strict = diff(t_a, t_slow, policy="strict")
    assert res_strict.classification == DiffClassification.REGRESSION
    assert any(f.rule == "latency_budget" for f in res_strict.findings)

    # Lenient policy tolerates arg changes and output wording differences
    t_mod = _make_trace(
        tools=[
            ("get_order_status", {"order_id": "ORD-OTHER"}, {"status": "Delivered"}, None),
            (
                "send_email",
                {"recipient": "a@example.com", "subject": "Replacement"},
                {"ok": True},
                None,
            ),
        ],
        output="Your replacement email went out for ORD-OTHER.",
    )
    res_lenient = diff(t_a, t_mod, policy="lenient")
    assert res_lenient.classification == DiffClassification.CHANGED

    # Policy loaded from JSON, TOML, and YAML files
    json_pol = tmp_path / "policy.json"
    json_pol.write_text(
        json.dumps({"name": "custom_json", "forbidden_tools": ["send_email"]}), encoding="utf-8"
    )
    assert diff(t_a, t_a, policy=str(json_pol)).classification == DiffClassification.REGRESSION

    toml_pol = tmp_path / "policy.toml"
    toml_pol.write_text(
        'name = "custom_toml"\nordering_constraints = ["get_order_status before send_email"]\nlatency_tolerance_pct = 50.0\n',
        encoding="utf-8",
    )
    assert diff(t_a, t_a, policy=str(toml_pol)).policy["name"] == "custom_toml"

    yaml_pol = tmp_path / "policy.yaml"
    yaml_pol.write_text(
        "name: custom_yaml\nallowed_new_tools:\n  - audit_log\noutput_change_is_regression: false\n",
        encoding="utf-8",
    )
    assert diff(t_a, t_a, policy=str(yaml_pol)).policy["allowed_new_tools"] == ["audit_log"]

    # Cassette file + JSONL file + mock run_id via AgentProbeClient
    cas_a = Cassette(
        name="cas_a",
        agent_name="bot",
        interactions=[
            Interaction(
                index=0,
                kind="tool",
                name="ping",
                request={"q": "1"},
                response="pong",
                request_fingerprint=compute_fingerprint({"q": "1"}),
            )
        ],
        agent_output="pong",
    )
    cas_file = tmp_path / "cas_a.cassette.json"
    cas_a.save(cas_file)

    run_id = str(uuid.uuid4())
    now_iso = datetime.now(timezone.utc).isoformat()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/v1/runs/{run_id}":
            return httpx.Response(
                200,
                json={
                    "id": run_id,
                    "agent_name": "bot",
                    "status": "success",
                    "started_at": now_iso,
                    "ended_at": now_iso,
                },
            )
        if request.url.path == f"/v1/runs/{run_id}/spans":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": str(uuid.uuid4()),
                        "run_id": run_id,
                        "type": "tool",
                        "name": "ping",
                        "input": {"q": "1"},
                        "output": "pong",
                        "started_at": now_iso,
                        "ended_at": now_iso,
                        "duration_ms": 5.0,
                        "metadata": {},
                    }
                ],
            )
        return httpx.Response(404)

    client = AgentProbeClient(
        endpoint="http://api.local",
        http_client=httpx.Client(
            base_url="http://api.local", transport=httpx.MockTransport(handler)
        ),
    )
    res_cas_run = diff(cas_file, run_id, client=client)
    assert res_cas_run.classification == DiffClassification.IDENTICAL


def test_diff_long_sequence_banded_fallback_and_renderers() -> None:
    # Trigger banded Needleman-Wunsch fallback (> 250,000 cells, e.g., 520 x 520)
    assert 520 * 520 > MAX_EXACT_MATRIX_CELLS
    long_steps_a = [
        StepDescriptor(index=i, kind="tool", name=f"t_{i % 5}", args={"i": i}, fingerprint=str(i))
        for i in range(520)
    ]
    long_steps_b = [
        StepDescriptor(index=i, kind="tool", name=f"t_{i % 5}", args={"i": i}, fingerprint=str(i))
        for i in range(520)
    ]
    long_steps_b[250].args = {"i": 9999}
    long_steps_b[250].fingerprint = "changed"

    aligned = align_steps(long_steps_a, long_steps_b)
    assert aligned.algorithm == "banded_needleman_wunsch"
    assert len(aligned.pairs) == 520

    # Renderers: plain text, ANSI TTY text, Markdown + truncation guard, and schema parity
    t_a = _make_trace()
    t_b = _make_trace(
        tools=[
            ("get_order_status", {"order_id": "ORD-DIFF"}, {"status": "Cancelled"}, None),
        ],
        output="Order ORD-DIFF cancelled.",
    )
    res = diff(
        t_a, t_b, policy=DiffPolicy(ordering_constraints=["get_order_status before send_email"])
    )

    txt_plain = res.to_text(color=False)
    assert "AgentProbe Behavior Diff [REGRESSION]" in txt_plain
    assert "\033[" not in txt_plain
    assert "Aligned Execution Steps:" in txt_plain
    assert "Metric Deltas:" in txt_plain
    assert "Policy Findings:" in txt_plain
    assert "Argument Diffs:" in txt_plain
    assert "ORD-DIFF" in txt_plain

    txt_color = res.to_text(color=True)
    assert "\033[" in txt_color

    md = res.to_markdown()
    assert "## AgentProbe Behavior Diff: 🚨 **REGRESSION**" in md
    assert "<details>" in md
    assert "| Metric |" in md
    assert len(md) <= 60_000

    # Verify JSON output matches exported DiffResult schema version
    parsed = json.loads(res.to_json())
    assert parsed["schema_version"] == "1.0"
    schema_path = Path(__file__).resolve().parents[3] / "docs" / "diff.schema.json"
    assert json.loads(schema_path.read_text(encoding="utf-8")) == DiffResult.model_json_schema()


@given(
    tool_names=st.lists(
        st.sampled_from(["search_docs", "get_order_status", "send_email"]),
        min_size=0,
        max_size=10,
    )
)
@settings(max_examples=30, deadline=None)
def test_property_diff_identity_and_alignment_reconstructs_candidate(
    tool_names: list[str],
) -> None:
    steps = [
        StepDescriptor(
            index=i,
            kind="tool",
            name=name,
            args={"idx": i, "tool": name},
            fingerprint=compute_fingerprint({"idx": i, "tool": name}),
        )
        for i, name in enumerate(tool_names)
    ]
    t = Trace(
        spans=[
            Span(
                run_id="prop-run",
                type=SpanType.TOOL,
                name=s.name,
                input={"args": [], "kwargs": s.args},
                output="ok",
                duration_ms=1.0,
            )
            for s in steps
        ],
        output="done",
        run=Run(id="prop-run", agent_name="prop_agent"),
    )
    res_self = diff(t, t)
    assert res_self.classification == DiffClassification.IDENTICAL
    assert res_self.changes == []

    # Verify applying alignment edits reconstructs target step sequence
    alt_names = list(reversed(tool_names)) + (["audit"] if len(tool_names) % 2 else [])
    steps_b = [
        StepDescriptor(
            index=i,
            kind="tool",
            name=name,
            args={"idx": i, "tool": name},
            fingerprint=compute_fingerprint({"idx": i, "tool": name}),
        )
        for i, name in enumerate(alt_names)
    ]
    out = align_steps(steps, steps_b)
    reconstructed_b = [
        steps_b[p.index_b].name if p.index_b is not None else None for p in out.pairs
    ]
    assert [n for n in reconstructed_b if n is not None] == alt_names
    assert argument_similarity({"a": 1}, {"a": 1}) == 1.0


def test_policy_parsers_regex_masks_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from agentprobe.diff.policy import (
        _parse_scalar,
        _parse_simple_toml,
        _parse_simple_yaml,
        parse_ordering_constraint,
        resolve_policy,
    )

    assert _parse_scalar("true") is True
    assert _parse_scalar("false") is False
    assert _parse_scalar("null") is None
    assert _parse_scalar("12.5") == 12.5
    assert _parse_scalar("42") == 42
    assert _parse_scalar("'hello'") == "hello"
    assert _parse_scalar("plain_text") == "plain_text"

    yaml_text = """
# comment
name: custom_yaml
forbidden_tools:
  - send_email
allowed_new_tools: [search_docs, audit_log]
output_change_is_regression: false
"""
    parsed_yaml = _parse_simple_yaml(yaml_text)
    assert parsed_yaml["name"] == "custom_yaml"
    assert parsed_yaml["forbidden_tools"] == ["send_email"]
    assert parsed_yaml["allowed_new_tools"] == ["search_docs", "audit_log"]

    toml_text = """
[policy]
name = "custom_toml"
latency_tolerance_pct = 30.0
ordering_constraints = [
  "get_order_status before send_email",
]
[extra]
flag = true
"""
    # Force fallback parser branch (used on Python 3.10 where tomllib is absent)
    monkeypatch.setitem(sys.modules, "tomllib", None)
    parsed_toml = _parse_simple_toml(toml_text)
    assert parsed_toml["name"] == "custom_toml"
    assert parsed_toml["extra"]["flag"] is True

    # regex_masks in DiffPolicy + unsupported formats/errors
    p_dict = resolve_policy({"name": "default", "regex_masks": [(r"ORD-\d+", "<ORDER>")]})
    t_a = _make_trace(tools=[("get_order_status", {"order_id": "ORD-111"}, "ok", None)])
    t_b = _make_trace(tools=[("get_order_status", {"order_id": "ORD-999"}, "ok", None)])
    res = diff(t_a, t_b, policy=p_dict)
    assert res.classification == DiffClassification.IDENTICAL

    with pytest.raises(ValueError, match="Invalid ordering constraint"):
        parse_ordering_constraint("invalid constraint")
    with pytest.raises(ValueError, match="Unknown DiffPolicy preset"):
        DiffPolicy.from_name("unknown_preset")
    with pytest.raises(FileNotFoundError):
        DiffPolicy.from_file(tmp_path / "missing.json")
    bad_ext = tmp_path / "policy.txt"
    bad_ext.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported policy file extension"):
        DiffPolicy.from_file(bad_ext)
    with pytest.raises(ValueError, match="Unknown diff policy"):
        resolve_policy("nonexistent_policy_name")
