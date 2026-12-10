# AgentProbe 🕵️

> **"Selenium for AI Agents"** — Deterministic testing, tracing, cassette recording, and regression detection framework for autonomous LLM agents.

*Status: **Phase 4 of 8: Behavior Diff Engine & Statistical Comparison (Work in progress)***

---

## What is AgentProbe?

AgentProbe instruments autonomous AI agents to record every step, tool invocation, and LLM reasoning call, replay them deterministically, diff behavioral shifts, and assert on agent **behavior** inside ordinary `pytest` suites.

- **Behavior Diff & Multi-Run Comparison (`ap.diff`, `ap.compare`)**: Align execution steps (Needleman-Wunsch + reorder detection), pinpoint arg/result/LLM/output changes, enforce `DiffPolicy` rules, render PR Markdown comments, and run permutation tests + Cohen's `d` + transition JS divergence across stochastic cohorts.
- **Behavioral Assertions (`ap.expect`)**: Verify tool calls, ordering invariants (`never_called_before`), deep argument matching (`ap.match.*`), step/token/cost budgets, JSON schemas, and policy-backed `no_regression_vs` diffs.
- **Pytest Plugin (`pytest11`)**: `probe` and VCR-style `agent_cassette` fixtures, `@pytest.mark.agentprobe(budget=...)`, CI-safe `none` record mode, `pytest-xdist` parallel safety, and terminal/JSON/API suite reporting.
- **Deterministic Recording & Replay**: Capture `.cassette.json` files and replay with all interactions frozen or run models live against recorded tools (`llm_live_tools_recorded`).
- **Fail-Safe & Queryable Backend**: Monotonic latency tracking, cross-batch idempotent ingestion, and PostgreSQL REST API tracking runs, cassettes, and suite history.

---

## Quickstart: Write a Behavioral Agent Test

```python
import pytest
import agentprobe as ap

@pytest.mark.agentprobe(cassette="damaged_order", policy="llm_live", budget={"max_cost": 0.01})
def test_damaged_order_verifies_before_email(agent_cassette):
    trace = agent_cassette(run_support_agent, "Order ORD-88123 is damaged. Send replacement?")
    (
        ap.expect(trace)
        .called("get_order_status", times=1)
        .called_with("get_order_status", subset={"order_id": "ORD-88123"})
        .never_called_before("send_email", "get_order_status")
        .output_contains("ORD-88123")
    )
```

Run the complete stack and behavioral test suite with standard Python tools or Make:

```bash
# 1. Run the behavioral pytest demo suite (v1 passes; v2 catches regression!)
python tasks.py test-demo                # or: make test-demo
python tasks.py test-demo --variant v2   # triggers safety violation with trace table diff

# 2. Start PostgreSQL and FastAPI Ingest Service (Docker)
python tasks.py up                       # or: make up

# 3. Run the customer support demo agent (Phase 1), replay demo (Phase 2), and diff demo (Phase 4)
python tasks.py demo                     # or: make demo
python tasks.py replay-demo              # or: make replay-demo
python tasks.py diff-demo                # or: make diff-demo

# 4. Run full Docker Compose end-to-end smoke verification
python tasks.py smoke                    # or: make smoke
```

Interactive services:
- REST API Documentation: [http://localhost:8000/docs](http://localhost:8000/docs)
- Health Checks: [http://localhost:8000/health](http://localhost:8000/health) and [http://localhost:8000/ready](http://localhost:8000/ready)

---

## Cassette Recording & Deterministic Replay

Record an agent run live and replay it deterministically:

```python
import agentprobe as ap
from agentprobe.cassette import Cassette
from agentprobe.replay import replay, ReplayPolicy

# Instrument agent and tools
@ap.trace_tool(name="get_order_status")
def get_order_status(order_id: str):
    return {"status": "delivered"}

@ap.trace_llm(name="generate_completion")
def call_llm(messages, tools):
    return {"content": "Order delivered."}

@ap.trace_agent(name="support_agent", version="1.0")
def run_agent(question: str) -> str:
    # Autonomous agent tool loop
    ...

# 1. Record live execution to a portable cassette
output, cassette = Cassette.record(run_agent, "Where is order ORD-123?")
cassette.save("order.cassette.json")

# 2. Replay deterministically (100% frozen interactions, zero API costs)
result = replay(run_agent, cassette, policy=ReplayPolicy.all_recorded())
assert result.output == output
assert result.matched_count > 0

# 3. Test a new prompt or model live against recorded database tools
result = replay(
    run_agent,
    cassette,
    policy=ReplayPolicy.llm_live_tools_recorded(),
    on_miss="error",
)
```

For comprehensive guides, see:
- [Behavior Diff Guide](docs/diff.md) & [Diff JSON Schema](docs/diff.schema.json)
- [Multi-Run Statistical Comparison Guide](docs/comparison.md)
- [Behavioral Assertion Reference](docs/assertions.md)
- [Pytest Plugin Guide](docs/pytest-plugin.md)
- [Deterministic Replay & Interception Guide](docs/replay.md)
- [Cassette Format Specification](docs/cassette-format.md)
- [Cassette JSON Schema](docs/cassette.schema.json)

---

## Behavior Diff & Statistical Comparison

Compare two runs or two multi-run cohorts to catch behavioral regressions while ignoring benign variance:

```bash
python tasks.py diff-demo
```

```text
==============================================================================================
 AgentProbe Behavior Diff [REGRESSION]  support_v1 vs support_v2  (policy: support-safety)
==============================================================================================

Aligned Execution Steps:
  Mk  Baseline (A)                              Candidate (B)
  --------------------------------------------------------------------------------------
  ~   #0 [LLM] generate_completion (user: ...   #0 [LLM] generate_completion (user: ...
  ↕   #1 [TOOL] get_order_status (order_id...   -
  ↕   #2 [LLM] generate_completion (tool: ...   -
  =   #3 [TOOL] send_email (recipient='sup...   #1 [TOOL] send_email (recipient='sup...
  ~   #4 [CAPT] generate_message_id             #2 [CAPT] generate_message_id
  ↕   -                                         #3 [LLM] generate_completion (tool: ...
  ↕   -                                         #4 [TOOL] get_order_status (order_id...
  ~   #5 [LLM] generate_completion (tool: ...   #5 [LLM] generate_completion (tool: ...

Policy Findings:
  • [REGRESSION:ordering_constraint] Constraint 'get_order_status before send_email' violated: 'send_email' ran at B#1 BEFORE prerequisite 'get_order_status' at B#4.
  • [WARNING:step_reordered] Reordered tool 'get_order_status': moved from A#1 to B#4
```

Cohort comparison (`N=20` stochastic `v1-noisy` vs `v2-noisy`) catches `ordering_constraint_rate` rising `0.0% -> 100.0% (p=0.0005)` and transition JS divergence `0.9562 bits`, while `v1-noisy` vs `v1-noisy` across different seeds reports `NO_SIGNIFICANT_CHANGE`.

---

## CLI Usage

AgentProbe provides a pure standard-library CLI:

```bash
# Pull a recorded cassette from the API server
agentprobe cassette pull <run_id> -o test.cassette.json

# Inspect cassette metadata and recorded steps
agentprobe cassette inspect test.cassette.json

# Replay an agent entrypoint against a cassette
agentprobe replay my_agent:run_support_agent -c test.cassette.json --policy all_recorded

# Diff two runs, cassettes, or traces (outputs text, Markdown PR comment, or JSON)
agentprobe diff baseline.cassette.json candidate.cassette.json --policy default --format markdown

# Statistically compare two multi-run cohorts
agentprobe compare --a baseline/*.cassette.json --b candidate/*.cassette.json --seed 42
```

---

## Local Development & Cross-Platform Tasks

All commands run through `tasks.py` (standard library only, works on Windows, macOS, and Linux):

```bash
# Run pytest suites for both SDK and API with coverage reports
python tasks.py test    # or: make test

# Run ruff lint, format check, strict mypy, and schema drift checks
python tasks.py lint    # or: make lint

# Apply database migrations
python tasks.py migrate # or: make migrate
```

