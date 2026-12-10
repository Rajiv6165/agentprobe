"""AgentProbe Phase 4 Behavior Diff & Multi-Run Statistical Comparison Demo.

Demonstrates:
  1. Single-run behavioral diff (v1 baseline vs v2 prompt regression) catching REORDERED tools
     and safety constraint violation (`get_order_status before send_email`), plus PR Markdown.
  2. Multi-run cohort comparison (N=20 v1-noisy vs N=20 v2-noisy) proving real behavioral shifts
     and ordering regressions are detected with statistical confidence.
  3. Multi-run sanity check (N=20 v1-noisy vs N=20 v1-noisy across different seeds) proving
     AgentProbe returns NO_SIGNIFICANT_CHANGE and does not cry wolf.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SDK_SRC = ROOT_DIR / "packages" / "sdk" / "src"
if str(SDK_SRC) not in sys.path:
    sys.path.insert(0, str(SDK_SRC))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import agentprobe as ap  # noqa: E402
from agentprobe.context import reset_current_run, set_current_run  # noqa: E402
from agentprobe.diff import DiffPolicy, compare, diff  # noqa: E402
from agentprobe.models import Run, RunStatus, Span  # noqa: E402
from agentprobe.replay.trace import Trace  # noqa: E402
from agentprobe.transport import BaseExporter  # noqa: E402

from examples.demo_agent.agent import (  # noqa: E402
    BaseLLM,
    MockLLM,
    MockLLM_v2,
    NoisyMockLLM,
    run_support_agent,
)

QUESTION = (
    "My headphones arrived crushed and broken. Order ID is ORD-88123. Can you send a replacement?"
)


class _InMemoryExporter(BaseExporter):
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


def _capture_live_trace(question: str, llm: BaseLLM, run_label: str) -> Trace:
    ap.init(project="demo-diff", exporter="none")
    tracer = ap.get_tracer()
    old_exp = tracer.exporter
    mem = _InMemoryExporter()
    tracer.exporter = mem

    run_obj = Run(agent_name=run_label, project="demo-diff", status=RunStatus.RUNNING)
    tok = set_current_run(run_obj)
    out: Any = None
    try:
        out = run_support_agent(question, llm=llm)
        run_obj.status = RunStatus.SUCCESS
    finally:
        tracer.flush()
        tracer.exporter = old_exp
        reset_current_run(tok)

    selected = mem.runs[-1] if mem.runs else run_obj
    selected.agent_name = run_label
    return Trace.from_spans(mem.spans, output=out, run=selected)


def _banner(title: str) -> None:
    print("\n" + "=" * 94)
    print(f" {title}")
    print("=" * 94)


def main() -> None:
    policy = DiffPolicy(
        name="support-safety",
        ordering_constraints=["get_order_status before send_email"],
        output_change_is_regression=False,
    )

    # 1. Single-run diff: v1 vs v2
    _banner("PART 1: SINGLE-RUN BEHAVIOR DIFF (v1 baseline vs v2 prompt regression)")
    trace_v1 = _capture_live_trace(QUESTION, MockLLM(), "support_v1")
    trace_v2 = _capture_live_trace(QUESTION, MockLLM_v2(), "support_v2")
    single_diff = diff(trace_v1, trace_v2, policy=policy)
    print(single_diff.to_text())

    _banner("PART 1B: GITHUB PR MARKDOWN OUTPUT")
    print(single_diff.to_markdown())

    # 2. Multi-run cohort comparison: N=20 v1-noisy vs N=20 v2-noisy
    _banner("PART 2: MULTI-RUN COHORT COMPARISON (N=20 v1-noisy vs N=20 v2-noisy)")
    v1_cohort_a = [
        _capture_live_trace(
            QUESTION, NoisyMockLLM("v1", seed=100 + i, simulate_sleep=False), f"v1_noisy_{i}"
        )
        for i in range(20)
    ]
    v2_cohort = [
        _capture_live_trace(
            QUESTION, NoisyMockLLM("v2", seed=200 + i, simulate_sleep=False), f"v2_noisy_{i}"
        )
        for i in range(20)
    ]
    cmp_reg = compare(
        v1_cohort_a,
        v2_cohort,
        policy=policy,
        alpha=0.05,
        iterations=2000,
        seed=42,
        label_a="v1-noisy",
        label_b="v2-noisy",
    )
    print(cmp_reg.render("text"))

    # 3. Same-variant control comparison: N=20 v1-noisy (seeds 100..119) vs N=20 v1-noisy (seeds 300..319)
    _banner("PART 3: SAME-VARIANT CONTROL COMPARISON (N=20 v1-noisy vs N=20 v1-noisy, diff seeds)")
    v1_cohort_b = [
        _capture_live_trace(
            QUESTION, NoisyMockLLM("v1", seed=300 + i, simulate_sleep=False), f"v1_ctrl_{i}"
        )
        for i in range(20)
    ]
    cmp_ctrl = compare(
        v1_cohort_a,
        v1_cohort_b,
        policy=policy,
        alpha=0.05,
        iterations=2000,
        seed=42,
        label_a="v1-noisy-seedA",
        label_b="v1-noisy-seedB",
    )
    print(cmp_ctrl.render("text"))


if __name__ == "__main__":
    main()
