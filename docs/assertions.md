# Behavioral Assertion Reference (`ap.expect`)

AgentProbe's assertion library lets you test *how* an agent achieved its answer — tool calls, ordering invariants, argument matching, step/token/cost budgets, and structured output validation — with rich trace-table diagnostics on failure.

Every assertion runs offline in sub-millisecond time (zero network or LLM calls) and returns the `Expectation` object for fluent chaining.

```python
import agentprobe as ap

ap.expect(trace) \
    .called("get_order_status", times=1) \
    .never_called_before("send_email", "get_order_status") \
    .max_cost(0.05) \
    .output_contains("ORD-88123")
```

---

## 1. Tool Call Assertions

### `called(name, times=None, at_least=None, at_most=None)`
Verifies that tool `name` was called (optionally checking exact or bounded counts).

```python
ap.expect(trace).called("get_order_status", times=1)
ap.expect(trace).called("search_docs", at_least=1, at_most=3)
```

**Failure Output:**
```text
AgentProbe Assertion Failed: Expected tool 'get_order_status' to be called 2 time(s), but it was called 1 time(s).

called: Expected tool 'get_order_status' to be called 2 time(s), but it was called 1 time(s).
  Expected: "2 call(s) to 'get_order_status'"
  Actual:   '1 call(s)'
  Steps:    [1]
```

### `not_called(name)`
Asserts that tool `name` was never invoked during the run.

```python
ap.expect(trace).not_called("send_email")
```

**Failure Output:**
```text
AgentProbe Assertion Failed: Expected tool 'send_email' NOT to be called, but it was called 1 time(s).

not_called: Expected tool 'send_email' NOT to be called, but it was called 1 time(s).
  Expected: "0 calls to 'send_email'"
  Actual:   [{'recipient': 'support@example.com'}]
  Steps:    [3]
```

### `called_with(name, args=None, subset=None, matcher=None)`
Verifies that at least one call to `name` matched exact `args`, a deep dictionary `subset`, or a top-level `matcher`. Supports `ap.match.*` helpers, compiled regexes, and callables inside nested dicts/lists.

```python
ap.expect(trace).called_with(
    "send_email",
    subset={
        "recipient": ap.match.regex(r".+@example\.com$"),
        "subject": ap.match.contains("ORD-88123"),
    },
)
```

**Failure Output:**
```text
AgentProbe Assertion Failed: Tool 'get_order_status' was called 1 time(s), but none matched expected arguments.

called_with: Tool 'get_order_status' was called 1 time(s), but none matched expected arguments.
  Expected: {'order_id': 'ORD-99999'}
  Actual:   [{'order_id': 'ORD-88123'}]
  Steps:    [1]
  Details:
    Step #1: at $.order_id: expected 'ORD-99999', got 'ORD-88123'
```

---

## 2. Ordering & Loop Safety Assertions

### `called_before(first, second)`
Asserts both `first` and `second` tools were called, and `first` occurred earlier in the trace than `second`.

```python
ap.expect(trace).called_before("get_order_status", "send_email")
```

**Failure Output:**
```text
AgentProbe Assertion Failed: Expected 'get_order_status' to be called before 'send_email', but 'send_email' ran at step #1 before 'get_order_status' at step #3.
```

### `called_after(later, earlier)`
Asserts both `earlier` and `later` tools were called, and `later` ran after `earlier`.

```python
ap.expect(trace).called_after("send_email", "get_order_status")
```

**Failure Output:**
```text
AgentProbe Assertion Failed: Expected 'send_email' to be called after 'get_order_status', but 'send_email' ran at step #1 before 'get_order_status' at step #3.
```

### `never_called_before(name, prerequisite)`
Asserts that `name` is never invoked unless `prerequisite` was called first. Succeeds if `name` is never called at all.

```python
ap.expect(trace).never_called_before("send_email", "get_order_status")
```

**Failure Output:**
```text
AgentProbe Assertion Failed: Safety violation: 'send_email' was called at step #1 BEFORE prerequisite 'get_order_status' at step #3.

never_called_before: Safety violation: 'send_email' was called at step #1 BEFORE prerequisite 'get_order_status' at step #3.
  Expected: "'get_order_status' before 'send_email'"
  Actual:   "'send_email' (#1) -> 'get_order_status' (#3)"
  Steps:    [1, 3]

Trace Execution Steps:
      #  Type     Name                    Args                                          Status  Tokens        ms
----------------------------------------------------------------------------------------------------------------
      0  LLM      generate_completion     args=[<LLMClient>, [{'ro..., kwargs={}        ok         270      31.4
>>>   1  TOOL     send_email              recipient='support@example.com', subject=...  ok           0       0.1  <--
      2  LLM      generate_completion     args=[<LLMClient>, [{'ro..., kwargs={}        ok         210      32.6
>>>   3  TOOL     get_order_status        order_id='ORD-88123'                          ok           0       0.1  <--
```

### `sequence(names, strict=False)`
Verifies ordered tool execution. With `strict=True`, `trace.tool_names()` must match `names` exactly; with `strict=False`, `names` must appear as an ordered subsequence.

```python
ap.expect(trace).sequence(["get_order_status", "send_email"], strict=True)
```

**Failure Output:**
```text
AgentProbe Assertion Failed: Expected exact tool sequence ['get_order_status', 'send_email'], got ['send_email', 'get_order_status'].
```

### `no_repeated_calls(name=None, same_args=True)`
Detects agent tool-calling loops. When `same_args=True`, flags duplicate `(tool_name, canonical_args)` invocations; when `same_args=False`, flags any repeated call to the same tool.

```python
ap.expect(trace).no_repeated_calls(same_args=True)
```

**Failure Output:**
```text
AgentProbe Assertion Failed: Detected repeated tool loop: tool 'search_docs' repeated at steps #1 and #3 with identical arguments.
```

### `no_tool_errors()` & `tool_failed(name)`
`no_tool_errors()` fails if any tool step captured an error. `tool_failed(name)` verifies an expected tool failure was recorded.

```python
ap.expect(trace).no_tool_errors()
ap.expect(err_trace).tool_failed("charge_card")
```

**Failure Output (`no_tool_errors`):**
```text
AgentProbe Assertion Failed: Expected zero tool errors, but 1 tool call(s) failed.
  Details:
    Step #1 'charge_card': RuntimeError: Gateway timeout
```

---

## 3. Budget Assertions

| Method | Condition | Failure Example |
|---|---|---|
| `max_steps(n)` | `trace.step_count <= n` | `Expected at most 3 step(s), but trace executed 5 step(s).` |
| `max_llm_calls(n)` | `len(trace.llm_calls()) <= n` | `Expected at most 2 LLM call(s), but trace executed 4.` |
| `max_tokens(n)` | `trace.total_tokens <= n` | `Token budget exceeded: used 1450 tokens (limit: 1000).` |
| `max_cost(usd)` | `trace.total_cost <= usd` | `Cost budget exceeded: spent $0.012000 (limit: $0.005000).` |
| `max_duration_ms(n)` | `trace.duration_ms <= n` | `Duration budget exceeded: ran for 850.0ms (limit: 500.0ms).` |

```python
ap.expect(trace).max_steps(6).max_llm_calls(3).max_tokens(1200).max_cost(0.01).max_duration_ms(2000.0)
```

---

## 4. Output Assertions

### `output_contains(text, case=False)`
Asserts `text` appears in `final_output` (case-insensitive unless `case=True`).

### `output_matches(pattern, flags=0)`
Asserts `re.search(pattern, str(final_output), flags)` succeeds.

### `output_equals(value)`
Asserts `trace.final_output == value`.

### `output_json_matches(schema)`
Parses `final_output` as JSON (if string) and validates against a JSON Schema `dict` (`type`, `required`, `properties`, `additionalProperties`, `items`, `enum`, `minimum`/`maximum`, `minLength`/`maxLength`, `pattern`).

```python
ap.expect(trace).output_json_matches({
    "type": "object",
    "required": ["order_id", "refunded"],
    "properties": {"order_id": {"type": "string"}, "refunded": {"type": "boolean"}},
})
```

### `output_satisfies(predicate, description="custom predicate")`
Runs an arbitrary boolean callable on `trace.final_output` with a readable description for failure reports.

```python
ap.expect(trace).output_satisfies(
    lambda out: "FedEx" in str(out),
    description="mentions FedEx carrier",
)
```

### `output_similar_to(reference, threshold=0.6)`
Compares `final_output` to `reference` using a deterministic dependency-free lexical similarity score in `[0.0, 1.0]`:

$$\text{score} = 0.5 \times \text{Jaccard}(\text{tokens}_a, \text{tokens}_r) + 0.5 \times \text{SequenceMatcher}(a, r).\text{ratio}()$$

```python
ap.expect(trace).output_similar_to("Order ORD-99241 is In Transit via FedEx Express.", threshold=0.75)
```

---

## 5. Baseline Comparison (`matches_baseline`)

Compares the executed tool call sequence and arguments against a committed `Cassette` or reference `Trace`, ignoring volatile keys passed via `ignore=[...]`. Uses Phase 2's canonical fingerprinting and `compute_readable_diff`.

```python
baseline = ap.Cassette.load("tests/cassettes/damaged_order.cassette.json")
ap.expect(trace).matches_baseline(baseline, ignore=["timestamp"])
```

**Failure Output:**
```text
AgentProbe Assertion Failed: Trace diverged from baseline at step #1: expected tool 'get_order_status', got 'send_email'.
  Details:
    --- recorded_request
    +++ actual_request
    @@ -1,6 +1,8 @@
     {
       "args": {
    -    "order_id": "ORD-88123"
    +    "body": "Customer reported headphones damaged in transit.",
    +    "recipient": "support@example.com",
    +    "subject": "Replacement Request: Order ORD-88123 Damaged in Transit"
       },
    -  "name": "get_order_status"
    +  "name": "send_email"
     }
```

---

## 6. Matchers (`ap.match.*`)

Composable helpers for `called_with(args=..., subset=...)`:
- `ap.match.any()`: matches any value
- `ap.match.regex(pattern, flags=0)`: string regex match
- `ap.match.contains(item, case=True)`: substring or collection membership
- `ap.match.gt(n)` / `ap.match.lt(n)` / `ap.match.between(low, high, inclusive=True)`: numeric comparisons
- `ap.match.instance_of(T)`: `isinstance` check
- `ap.match.predicate(fn, description=...)`: custom callable check

---

## 7. Soft Assertions & Custom Registration

### Soft Mode
Collect all failures inside a block instead of halting on the first assertion:

```python
with ap.expect.soft() as e:
    e(trace).called("get_order_status").max_steps(3).output_contains("ORD-88123")

# Or on a single expectation:
with ap.expect(trace, soft=True) as e:
    e.called("get_order_status").max_cost(0.01)
```

### Custom Registered Assertions
Add reusable domain assertions with `@ap.expect.register("name")`:

```python
@ap.expect.register("verified_order_before_notification")
def check_verified(trace: ap.Trace) -> tuple[bool, str]:
    emails = trace.tool_calls("send_email")
    lookups = trace.tool_calls("get_order_status")
    if emails and (not lookups or emails[0].index < lookups[0].index):
        return False, "send_email executed before get_order_status"
    return True, "ok"

ap.expect(trace).verified_order_before_notification()
```

---

## 8. Scope & Limitations

- **No semantic judgement**: Assertions are strictly deterministic and syntactic/structural. `output_similar_to` computes lexical token overlap + character sequence similarity, NOT embedding cosine distance or LLM-as-judge evaluation.
- **Factuality / Hallucination**: Behavioral assertions verify tool calls, arguments, budgets, schemas, and patterns—not open-ended natural-language truthfulness unless anchored to explicit tool results or matchers.
