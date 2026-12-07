# AgentProbe Pytest Plugin Guide

The `agentprobe` package ships a first-class pytest plugin (registered via the `pytest11` entry point as `agentprobe`) providing deterministic cassette management, fixtures, budget markers, parallel `pytest-xdist` support, terminal tables, and optional API reporting.

When tests do not use AgentProbe fixtures or markers, the plugin stays completely inert with zero overhead or network activity.

---

## 1. Fixtures

### `probe`
Execution & assertion helper for live traced runs and explicit cassette replays:

```python
def test_agent_live(probe):
    trace = probe.run(run_support_agent, "Where is order ORD-99241?")
    probe.expect(trace).called("get_order_status", times=1).max_cost(0.01)

def test_agent_explicit_replay(probe):
    trace = probe.replay(run_support_agent, "damaged_order", policy="llm_live")
    probe.expect(trace).never_called_before("send_email", "get_order_status")
```

### `agent_cassette`
VCR-style cassette fixture auto-resolved per test to:
`tests/cassettes/<module>/<test_name>.cassette.json` (or `<cassette_dir>/<name>.cassette.json` when customized via `@pytest.mark.agentprobe(cassette=...)`).

```python
@pytest.mark.agentprobe(cassette="damaged_order", policy="llm_live")
def test_damaged_order(agent_cassette):
    trace = agent_cassette(run_support_agent, "Order ORD-88123 is damaged.")
    ap.expect(trace).never_called_before("send_email", "get_order_status")
```

### `agentprobe_client`
Returns a configured `AgentProbeClient` pointing at `--agentprobe-endpoint` / `AGENTPROBE_ENDPOINT`, or an inert unconfigured client when no endpoint is set (`assert not agentprobe_client.is_configured`).

---

## 2. Marker (`@pytest.mark.agentprobe`)

Configure per-test behavior declaratively:

```python
@pytest.mark.agentprobe(
    cassette="shipping_update",
    policy="all_recorded",       # "all_recorded" | "llm_live" | "tools_live"
    on_miss="error",             # "error" | "live" | "skip"
    tags=["nightly", "support"],
    budget={"max_steps": 6, "max_llm_calls": 3, "max_tokens": 1200, "max_cost": 0.01},
)
def test_shipping(agent_cassette):
    trace = agent_cassette(run_support_agent, "Update shipping for ORD-10052")
    ap.expect(trace).sequence(["get_order_status", "send_email"], strict=True)
```

When `budget={...}` is specified on the marker, step, LLM-call, token, cost, and duration budgets are automatically asserted on every `Trace` returned by `probe` or `agent_cassette`.

---

## 3. VCR Record Modes & CI Safety

| Record Mode | Cassette Exists | Cassette Missing | Typical Use |
|---|---|---|---|
| `none` (**CI Default**) | Replays cassette deterministically | **Fails loudly** (`pytest.fail`) | CI pipelines (prevents silent live LLM calls) |
| `once` (Local Default) | Replays cassette deterministically | Records live & saves cassette | Local test authoring |
| `new` | Replays matches; executes & appends new calls | Records live & saves cassette | Evolving multi-turn flows |
| `all` | Re-records live & atomically overwrites | Records live & saves cassette | Regenerating stale baselines |

> [!IMPORTANT]
> When the `CI` environment variable is set (`CI=true`, `1`, `yes`, `on`) and no explicit record mode is configured, AgentProbe automatically defaults `--agentprobe-record-mode` to `none`. Missing cassettes fail loudly so CI never accidentally invokes live foundation models or mutates external systems.

---

## 4. Configuration Options

Every setting can be passed via CLI flag, environment variable, or `pyproject.toml` `[tool.pytest.ini_options]`:

| CLI Flag | Env Variable | `pyproject.toml` Ini Key | Default | Description |
|---|---|---|---|---|
| `--agentprobe-mode` | `AGENTPROBE_MODE` | `agentprobe_mode` | `replay` | `replay`, `record`, or `live` |
| `--agentprobe-record-mode` | `AGENTPROBE_RECORD_MODE` | `agentprobe_record_mode` | `once` (`none` in CI) | `none`, `once`, `new`, or `all` |
| `--agentprobe-cassette-dir` | `AGENTPROBE_CASSETTE_DIR` | `agentprobe_cassette_dir` | `<tests>/cassettes` | Directory for `.cassette.json` files |
| `--agentprobe-endpoint` | `AGENTPROBE_ENDPOINT` | `agentprobe_endpoint` | `None` | AgentProbe REST API base URL |
| `--agentprobe-project` | `AGENTPROBE_PROJECT` | `agentprobe_project` | `default` | Target project identifier |
| `--agentprobe-export` | `AGENTPROBE_EXPORT` | `agentprobe_export` | `False` | Export suite run & results to API |
| `--agentprobe-report PATH` | `AGENTPROBE_REPORT` | `agentprobe_report` | `None` | Write JSON suite report to `PATH` |

---

## 5. Parallel Execution (`pytest-xdist`) & Reporting

- **Atomic Cassette Writes**: Recordings write to a temporary file inside the target directory and atomically swap via `os.replace`, preventing corruption under `pytest -n auto`.
- **Worker-Safe Telemetry**: Worker processes forward test step counts, tokens, costs, assertions, and divergences back to the pytest controller via `TestReport.user_properties`.
- **Terminal Summary**: Prints an `AgentProbe` summary table with per-test steps, tokens, cost, latency, cassette usage, divergences, and total cost.
- **Suite Export**: With `--agentprobe-export`, creates a `SuiteRun` on session start (capturing `git_sha`, `branch`, and `ci_url`), uploads runs/results idempotently, and finalizes totals server-side. Network errors emit warnings only and never break test execution.
