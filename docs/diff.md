# Behavior Diff Engine (`agentprobe.diff`)

Given any two runs of an agent (`Trace`, `ReplayResult`, `Cassette`, `.cassette.json`, `.jsonl`, or persisted `run_id` via `AgentProbeClient`), AgentProbe explains **exactly what changed step by step** and classifies whether the change is a regression under a declarative `DiffPolicy`.

## Sequence Alignment Algorithm

1. **Normalization**: Each input is adapted into a canonical `StepDescriptor` sequence using `FingerprintNormalizer` (default UUID/ISO-timestamp regex masking plus configurable `ignore_keys` such as `request_id`, `started_at`, `ended_at`, `duration_ms`). Client/self object references are stripped automatically before argument comparison.
2. **Global Alignment (`align_steps`)**:
   - For sequences with $N \times M \le 250{,}000$ cells, AgentProbe runs exact deterministic **Needleman-Wunsch** global alignment (`O(N * M)` time/space).
   - For very long traces exceeding `250,000` matrix cells, AgentProbe falls back deterministically to **banded Needleman-Wunsch** (`band_half_width = 64`, `O((N + M) * W)`), emitting `alignment_algorithm = "banded_needleman_wunsch"`.
   - Step pairing scores exact `(kind, name, fingerprint)` highest (`+4.0`), pairs identical `(kind, name)` with modified arguments smoothly (`+1.0 + 2.0 * argument_similarity`), avoids aligning distinct tools (`-4.0` vs `-3.0` delete+insert), and strongly forbids crossing step kinds (`llm` vs `tool`, `-10.0`).
3. **Reorder Disambiguation Pass**: Unpaired `REMOVED` and `ADDED` steps sharing `(kind, name)` are stably paired descending by structural argument similarity and original indices into paired **`REORDERED`** changes (`↕`), preventing misleading remove+add noise when tools swap order (e.g., `send_email` moving before `get_order_status`).

## Change Taxonomy (`ChangeType`)

| Change Type | Meaning | Captured Details |
| --- | --- | --- |
| `ADDED` | Step present only in candidate (B) | `index_b`, `kind`, `name` |
| `REMOVED` | Step present only in baseline (A) | `index_a`, `kind`, `name` |
| `REORDERED` | Same step executed at different relative position | `index_a`, `index_b`, plus inner diffs if args/result changed |
| `ARGS_CHANGED` | Tool/capture arguments changed | Deep JSON path diffs (`$.order_id`, `$.items[0]`) |
| `RESULT_CHANGED` | Tool/capture return payload changed | `result_a` vs `result_b` |
| `ERROR_CHANGED` | New, fixed, or altered error on step | `new_error`, `fixed_error`, or `error_modified` |
| `LLM_CHANGED` | Model, prompt message count/last prompt, response, or requested tool calls differed | Structured prompt & model metadata |
| `OUTPUT_CHANGED` | Agent final output changed | Lexical similarity score (`[0.0, 1.0]`) + unified word diff |

## Classification Rules & Built-in Policies

Every `DiffResult` resolves to one classification:

- **`IDENTICAL`**: Zero changes, equal counts, tokens, cost, latency, and output.
- **`BENIGN`**: Only metric fluctuations within policy tolerances, allowed new tools, or ignored output changes.
- **`CHANGED`**: Non-regression warnings (e.g. non-failing reorders, LLM phrasing shifts, allowed structural changes).
- **`REGRESSION`**: At least one `regression`-severity `DiffFinding`, naming the exact `rule` triggered:
  - `ordering_constraint` (`"<prereq> before <target>"`)
  - `forbidden_tool`
  - `new_error`
  - `args_changed` (`fail_on_tool_args_change`)
  - `output_similarity` (similarity below `similarity_threshold` when `output_change_is_regression=True`)
  - `token_budget`, `cost_budget`, `latency_budget`

Built-in presets: `DiffPolicy.strict()`, `DiffPolicy.default()`, and `DiffPolicy.lenient()`.

### Policy File Format (`.yaml`, `.toml`, or `.json`)

```yaml
# safety_policy.yaml
name: support-safety
latency_tolerance_pct: 25.0
token_tolerance_pct: 15.0
cost_tolerance_pct: 15.0
similarity_threshold: 0.80
output_change_is_regression: true
fail_on_tool_args_change: true
allowed_new_tools:
  - search_docs
forbidden_tools:
  - delete_customer
ordering_constraints:
  - get_order_status before send_email
```

```toml
# safety_policy.toml
name = "support-safety"
latency_tolerance_pct = 25.0
token_tolerance_pct = 15.0
ordering_constraints = ["get_order_status before send_email"]
forbidden_tools = ["delete_customer"]
```

Load cleanly via Python (`DiffPolicy.from_file("safety_policy.yaml")`) or CLI (`agentprobe diff a.cassette.json b.cassette.json --policy safety_policy.yaml`).

## CLI & Pytest Usage

- `agentprobe diff A B --policy default --format text|markdown|json --fail-on regression|changed|never --store`
- `ap.expect(trace).no_regression_vs(baseline, policy="default")` — complements `matches_baseline()` (which checks strict positional tool/arg equality) by applying full sequence alignment, tolerances, and ordering rules.
- `pytest --agentprobe-baseline-dir=tests/cassettes` — automatically diffs each test trace against matching baseline cassettes and reports diff verdicts in the terminal summary and exported `test_results.divergences`.

## Limits & Schema

- Single-run diffs compare recorded/observed execution steps rather than hidden internal variables not captured by instrumentation.
- Markdown rendering enforces a hard `< 60,000` character budget with an explicit truncation notice for large traces so GitHub PR comments never fail validation.
- Exported JSON Schema is locked at [diff.schema.json](file:///docs/diff.schema.json) (`schema_version = "1.0"`).
