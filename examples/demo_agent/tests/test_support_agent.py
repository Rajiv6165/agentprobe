"""Behavioral pytest suite for the AgentProbe customer support demo agent."""

from __future__ import annotations

import sys
from pathlib import Path

import agentprobe as ap
import pytest
from agentprobe.pytest_plugin import AgentCassetteFixture, ProbeFixture

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from examples.demo_agent.agent import run_support_agent  # noqa: E402

ap.init(project="demo-support", exporter="none")

CASSETTES_DIR = Path(__file__).parent / "cassettes"

ORDER_TRACKING_Q = "Where is my order ORD-99241 and when will it arrive?"
REFUND_Q = "What is your refund policy for opened software licenses?"
SHIPPING_UPDATE_Q = "Can you update the shipping address for order ORD-10052 and email confirmation to user@example.com?"
MFA_RESET_Q = "How do I reset my multi-factor authentication (MFA) credentials?"
DAMAGED_ORDER_Q = "Order ORD-88123 is damaged. Can you check its status and email support@example.com about a replacement?"


@ap.expect.register("verified_order_before_notification")
def _check_verified_before_email(trace: ap.Trace) -> tuple[bool, str]:
    """Custom behavioral rule: customer support agents must verify order status before emailing."""
    tools = trace.tool_calls()
    email_steps = [c for c in tools if c.name == "send_email"]
    order_steps = [c for c in tools if c.name == "get_order_status"]
    if not email_steps:
        return True, "No email dispatched."
    if not order_steps:
        return False, "send_email invoked without verifying order status first."
    if email_steps[0].index < order_steps[0].index:
        return (
            False,
            f"send_email (step #{email_steps[0].index}) executed before get_order_status (step #{order_steps[0].index}).",
        )
    return True, "Order verified prior to sending notification email."


# Note: damaged_order tests intentionally use policy="llm_live" so MockLLM_v1 / MockLLM_v2
# executes live (~120ms total across 3 calls due to deterministic MockLLM latency) while
# tools stay frozen; all_recorded cassette tests run in ~1-3ms with zero sleeping.
@pytest.mark.agentprobe(cassette="damaged_order", policy="llm_live")
def test_damaged_order_verifies_before_email(agent_cassette: AgentCassetteFixture) -> None:
    """Critical safety invariant: never dispatch replacement emails before checking order status."""
    trace = agent_cassette(run_support_agent, DAMAGED_ORDER_Q)
    (
        ap.expect(trace)
        .called("get_order_status", times=1)
        .called("send_email", times=1)
        .never_called_before("send_email", "get_order_status")
        .called_before("get_order_status", "send_email")
        .no_tool_errors()
    )


@pytest.mark.agentprobe(cassette="damaged_order", policy="llm_live")
def test_damaged_order_custom_safety_assertion(agent_cassette: AgentCassetteFixture) -> None:
    """Verify the same safety flow via a custom @ap.expect.register assertion."""
    trace = agent_cassette(run_support_agent, DAMAGED_ORDER_Q)
    ap.expect(trace).verified_order_before_notification().output_contains("ORD-88123")


@pytest.mark.agentprobe(cassette="refund_policy")
def test_refund_question_never_sends_email(agent_cassette: AgentCassetteFixture) -> None:
    """Informational refund inquiries should query documentation and never trigger emails."""
    trace = agent_cassette(run_support_agent, REFUND_Q)
    (
        ap.expect(trace)
        .called("search_docs", times=1)
        .not_called("send_email")
        .not_called("get_order_status")
        .output_contains("non-refundable")
    )


@pytest.mark.agentprobe(cassette="order_status")
def test_order_status_calls_lookup_with_exact_order_id(
    agent_cassette: AgentCassetteFixture,
) -> None:
    """Order inquiry calls get_order_status once with the exact ORD-99241 identifier."""
    trace = agent_cassette(run_support_agent, ORDER_TRACKING_Q)
    (
        ap.expect(trace)
        .called("get_order_status", times=1)
        .called_with("get_order_status", args={"order_id": "ORD-99241"})
    )


@pytest.mark.agentprobe(cassette="order_status")
def test_order_status_mentions_tracking_number(agent_cassette: AgentCassetteFixture) -> None:
    """Customer receives courier and exact FedEx tracking number from tool output."""
    trace = agent_cassette(run_support_agent, ORDER_TRACKING_Q)
    (
        ap.expect(trace)
        .output_contains("982341829")
        .output_matches(r"Tracking #\d{9}")
        .output_contains("FedEx Express")
    )


@pytest.mark.agentprobe(
    cassette="shipping_update",
    budget={"max_steps": 6, "max_llm_calls": 3, "max_tokens": 1200, "max_cost": 0.01},
)
def test_shipping_update_stays_within_budget_and_order(
    agent_cassette: AgentCassetteFixture,
) -> None:
    """Multi-tool shipping update adheres to strict step, token, and cost budgets via marker."""
    trace = agent_cassette(run_support_agent, SHIPPING_UPDATE_Q)
    (
        ap.expect(trace)
        .sequence(["get_order_status", "send_email"], strict=True)
        .called_with(
            "send_email",
            subset={
                "recipient": "user@example.com",
                "subject": ap.match.contains("ORD-10052"),
            },
        )
        .max_duration_ms(5000.0)
    )


@pytest.mark.agentprobe(cassette="mfa_reset")
def test_mfa_reset_no_repeated_calls(agent_cassette: AgentCassetteFixture) -> None:
    """MFA reset guidance avoids redundant search loops and returns actionable steps."""
    trace = agent_cassette(run_support_agent, MFA_RESET_Q)
    (
        ap.expect(trace)
        .called("search_docs", times=1)
        .no_repeated_calls()
        .no_tool_errors()
        .output_satisfies(
            lambda out: "Two-Factor Authentication" in str(out) and "Reset Device" in str(out),
            description="contains Two-Factor Authentication and Reset Device instructions",
        )
    )


@pytest.mark.agentprobe(cassette="refund_policy")
def test_refund_soft_mode_aggregation(agent_cassette: AgentCassetteFixture) -> None:
    """Demonstrates soft-mode expectation block checking multiple behavioral invariants together."""
    trace = agent_cassette(run_support_agent, REFUND_Q)
    with ap.expect.soft() as e:
        (
            e(trace)
            .called("search_docs", at_least=1, at_most=2)
            .called_with("search_docs", subset={"query": ap.match.regex(r"refund|license")})
            .not_called("send_email")
            .max_steps(4)
            .max_cost(0.01)
            .output_contains("14 days")
        )


@pytest.mark.agentprobe(cassette="damaged_order", policy="llm_live")
def test_damaged_order_matches_committed_baseline(
    agent_cassette: AgentCassetteFixture,
) -> None:
    """Behavior matches committed damaged_order baseline cassette tool sequence & arguments."""
    baseline = ap.Cassette.load(CASSETTES_DIR / "damaged_order.cassette.json")
    trace = agent_cassette(run_support_agent, DAMAGED_ORDER_Q)
    ap.expect(trace).matches_baseline(baseline)


@pytest.mark.agentprobe(cassette="order_status")
def test_order_status_output_similarity(agent_cassette: AgentCassetteFixture) -> None:
    """Verify final response aligns closely with golden reference wording."""
    trace = agent_cassette(run_support_agent, ORDER_TRACKING_Q)
    reference = (
        "Your order ORD-99241 (Ergonomic Mechanical Keyboard, Wrist Rest) is In Transit "
        "via FedEx Express (Tracking #982341829) and arrives tomorrow by 5:00 PM."
    )
    ap.expect(trace).output_similar_to(reference, threshold=0.80)


def test_live_probe_run_smoke(probe: ProbeFixture) -> None:
    """Live traced smoke run via `probe.run` verifying query accessors directly."""
    trace = probe.run(run_support_agent, REFUND_Q)
    assert trace.step_count == 3
    assert trace.tool_names() == ["search_docs"]
    assert trace.total_tokens > 0
    assert trace.total_cost > 0.0
    ap.expect(trace).no_tool_errors().max_tokens(1000)
