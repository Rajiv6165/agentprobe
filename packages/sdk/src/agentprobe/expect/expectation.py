"""Fluent behavioral assertion API (`ap.expect`) for AgentProbe Traces."""

from __future__ import annotations

import contextvars
import difflib
import json
import re
from collections.abc import Callable
from typing import Any

from agentprobe.cassette.fingerprint import (
    DEFAULT_IGNORE_KEYS,
    FingerprintNormalizer,
    canonical_json,
    compute_fingerprint,
)
from agentprobe.cassette.models import Cassette
from agentprobe.expect.errors import AgentAssertionError, AssertionFailure
from agentprobe.expect.matchers import Matcher, deep_match
from agentprobe.replay.result import Divergence, ReplayResult, compute_readable_diff
from agentprobe.replay.trace import ToolCall, Trace, _extract_normalized_args

# Registry for user-defined @ap.expect.register("name") assertions
_CUSTOM_ASSERTIONS: dict[str, Callable[..., Any]] = {}

# Optional per-test assertion recorder hook used by the pytest plugin
_assertion_hook: contextvars.ContextVar[Callable[[dict[str, Any]], None] | None] = (
    contextvars.ContextVar("agentprobe_assertion_hook", default=None)
)


def set_assertion_hook(
    hook: Callable[[dict[str, Any]], None] | None,
) -> contextvars.Token[Callable[[dict[str, Any]], None] | None]:
    """Attach an assertion telemetry listener for the current context."""
    return _assertion_hook.set(hook)


def reset_assertion_hook(
    token: contextvars.Token[Callable[[dict[str, Any]], None] | None],
) -> None:
    """Restore previous assertion telemetry listener."""
    _assertion_hook.reset(token)


def _emit_assertion_event(
    name: str,
    passed: bool,
    message: str,
    step_indices: list[int] | None = None,
) -> None:
    hook = _assertion_hook.get()
    if hook is not None:
        hook(
            {
                "name": name,
                "passed": passed,
                "message": message,
                "step_indices": list(step_indices or []),
            }
        )


def _validate_json_schema(value: Any, schema: dict[str, Any], path: str = "$") -> str | None:
    """Dependency-free JSON Schema validator covering common object/array/scalar constraints."""
    expected_type = schema.get("type")
    if expected_type is not None:
        allowed = [expected_type] if isinstance(expected_type, str) else list(expected_type)
        type_ok = False
        for t in allowed:
            if t == "null" and value is None:
                type_ok = True
            elif t == "boolean" and isinstance(value, bool):
                type_ok = True
            elif t == "integer" and isinstance(value, int) and not isinstance(value, bool):
                type_ok = True
            elif t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
                type_ok = True
            elif t == "string" and isinstance(value, str):
                type_ok = True
            elif t == "array" and isinstance(value, list):
                type_ok = True
            elif t == "object" and isinstance(value, dict):
                type_ok = True
        if not type_ok:
            return f"at {path}: expected type {expected_type!r}, got {type(value).__name__}"

    if "enum" in schema and value not in schema["enum"]:
        return f"at {path}: value {value!r} not in allowed enum {schema['enum']!r}"

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            return f"at {path}: string length {len(value)} < minLength {schema['minLength']}"
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            return f"at {path}: string length {len(value)} > maxLength {schema['maxLength']}"
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            return f"at {path}: string {value!r} does not match pattern {schema['pattern']!r}"

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            return f"at {path}: value {value} < minimum {schema['minimum']}"
        if "maximum" in schema and value > schema["maximum"]:
            return f"at {path}: value {value} > maximum {schema['maximum']}"

    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            return f"at {path}: array length {len(value)} < minItems {schema['minItems']}"
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            return f"at {path}: array length {len(value)} > maxItems {schema['maxItems']}"
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for idx, item in enumerate(value):
                err = _validate_json_schema(item, items_schema, path=f"{path}[{idx}]")
                if err:
                    return err

    if isinstance(value, dict):
        for req_key in schema.get("required", []):
            if req_key not in value:
                return f"at {path}: missing required property {req_key!r}"
        props = schema.get("properties", {})
        add_props = schema.get("additionalProperties", True)
        for k, v in value.items():
            if k in props and isinstance(props[k], dict):
                err = _validate_json_schema(v, props[k], path=f"{path}.{k}")
                if err:
                    return err
            elif add_props is False:
                return f"at {path}: unexpected additional property {k!r}"
            elif isinstance(add_props, dict):
                err = _validate_json_schema(v, add_props, path=f"{path}.{k}")
                if err:
                    return err

    return None


def compute_lexical_similarity(actual: str, reference: str) -> float:
    """Compute dependency-free text similarity score in [0.0, 1.0].

    Combines 50% token-set Jaccard overlap (case-insensitive alphanumeric word tokens)
    with 50% `difflib.SequenceMatcher` character-level similarity ratio.

    Limits:
        This is a strictly lexical metric (word overlap + sequence similarity). It does
        not capture deep semantic paraphrases, negation inversion when most tokens match,
        or LLM-based meaning equivalence.
    """
    a_norm = actual.strip().lower()
    r_norm = reference.strip().lower()
    if a_norm == r_norm:
        return 1.0
    if not a_norm or not r_norm:
        return 0.0

    tokens_a = set(re.findall(r"\w+", a_norm))
    tokens_r = set(re.findall(r"\w+", r_norm))
    if not tokens_a and not tokens_r:
        jaccard = 1.0
    elif not tokens_a or not tokens_r:
        jaccard = 0.0
    else:
        jaccard = len(tokens_a & tokens_r) / len(tokens_a | tokens_r)

    seq_ratio = difflib.SequenceMatcher(None, a_norm, r_norm).ratio()
    return 0.5 * jaccard + 0.5 * seq_ratio


class Expectation:
    """Fluent behavioral expectation builder over a recorded or replayed `Trace`.

    Every assertion method validates a behavioral property, records telemetry, and
    returns `self` for chaining. On failure, raises `AgentAssertionError` immediately
    (or collects failures when `soft=True`).

    Example:
        ```python
        ap.expect(trace) \\
            .called("get_order_status", times=1) \\
            .never_called_before("send_email", "get_order_status") \\
            .max_cost(0.05) \\
            .output_contains("ORD-88123")
        ```
    """

    def __init__(
        self,
        trace: Trace,
        soft: bool = False,
        _collector: list[AssertionFailure] | None = None,
    ) -> None:
        self._trace = trace
        self._soft = soft
        self._failures: list[AssertionFailure] = _collector if _collector is not None else []
        self._owns_collector = _collector is None
        self.last_divergence: Divergence | None = None
        self.last_diff: Any = None

    @property
    def trace(self) -> Trace:
        """Trace targeted by this Expectation."""
        return self._trace

    @property
    def failures(self) -> list[AssertionFailure]:
        """Failures accumulated when operating in soft mode."""
        return list(self._failures)

    def _record_pass(self, name: str, message: str, step_indices: list[int] | None = None) -> None:
        _emit_assertion_event(name=name, passed=True, message=message, step_indices=step_indices)

    def _record_failure(
        self,
        name: str,
        message: str,
        expected: Any = None,
        actual: Any = None,
        step_indices: list[int] | None = None,
        details: str | None = None,
    ) -> Expectation:
        highlights = set(step_indices or [])
        rendered = self._trace.render(highlight_steps=highlights)
        failure = AssertionFailure(
            name=name,
            message=message,
            expected=expected,
            actual=actual,
            step_indices=list(step_indices or []),
            details=details,
            trace_render=rendered,
        )
        _emit_assertion_event(name=name, passed=False, message=message, step_indices=step_indices)
        self._failures.append(failure)
        if not self._soft:
            raise AgentAssertionError(failure, trace_render=rendered)
        return self

    def assert_all(self) -> Expectation:
        """Raise an aggregated `AgentAssertionError` if any soft-mode assertions failed."""
        if self._failures:
            all_steps: set[int] = set()
            for f in self._failures:
                all_steps.update(f.step_indices)
            rendered = self._trace.render(highlight_steps=all_steps)
            raise AgentAssertionError(self._failures, trace_render=rendered)
        return self

    def __enter__(self) -> Expectation:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        if exc_type is None and self._soft and self._owns_collector:
            self.assert_all()

    # --- Tool Call Assertions ---

    def called(
        self,
        name: str,
        times: int | None = None,
        at_least: int | None = None,
        at_most: int | None = None,
    ) -> Expectation:
        """Assert that tool `name` was called (optionally checking exact or bounded counts).

        Example:
            ```python
            ap.expect(trace).called("get_order_status", times=1)
            ap.expect(trace).called("search_docs", at_least=1, at_most=3)
            ```
        """
        calls = self._trace.tool_calls(name=name)
        count = len(calls)
        indices = [c.index for c in calls]

        if times is not None:
            if count != times:
                return self._record_failure(
                    name="called",
                    message=f"Expected tool '{name}' to be called {times} time(s), but it was called {count} time(s).",
                    expected=f"{times} call(s) to '{name}'",
                    actual=f"{count} call(s)",
                    step_indices=indices,
                )
        elif at_least is None and at_most is None:
            if count == 0:
                return self._record_failure(
                    name="called",
                    message=f"Expected tool '{name}' to be called at least once, but it was never called.",
                    expected=f">= 1 call(s) to '{name}'",
                    actual="0 calls",
                )

        if at_least is not None and count < at_least:
            return self._record_failure(
                name="called",
                message=f"Expected tool '{name}' to be called at least {at_least} time(s), but got {count}.",
                expected=f">= {at_least} call(s) to '{name}'",
                actual=f"{count} call(s)",
                step_indices=indices,
            )

        if at_most is not None and count > at_most:
            return self._record_failure(
                name="called",
                message=f"Expected tool '{name}' to be called at most {at_most} time(s), but got {count}.",
                expected=f"<= {at_most} call(s) to '{name}'",
                actual=f"{count} call(s)",
                step_indices=indices,
            )

        self._record_pass("called", f"Tool '{name}' called {count} time(s)", indices)
        return self

    def not_called(self, name: str) -> Expectation:
        """Assert that tool `name` was never invoked during the run.

        Example:
            ```python
            ap.expect(trace).not_called("send_email")
            ```
        """
        calls = self._trace.tool_calls(name=name)
        if calls:
            indices = [c.index for c in calls]
            return self._record_failure(
                name="not_called",
                message=f"Expected tool '{name}' NOT to be called, but it was called {len(calls)} time(s).",
                expected=f"0 calls to '{name}'",
                actual=[c.args for c in calls],
                step_indices=indices,
            )
        self._record_pass("not_called", f"Tool '{name}' was not called")
        return self

    def _matches_call_args(
        self,
        call: ToolCall,
        args: Any = None,
        subset: dict[str, Any] | None = None,
        matcher: Callable[[Any], bool] | re.Pattern[str] | Matcher | None = None,
    ) -> tuple[bool, str | None]:
        candidates = [call.args]
        if isinstance(call.args, dict) and "args" in call.args and not call.args.get("kwargs"):
            pos = call.args["args"]
            candidates.append(pos)
            if isinstance(pos, list) and len(pos) == 1:
                candidates.append(pos[0])
        if call.raw_args not in candidates:
            candidates.append(call.raw_args)

        reasons: list[str] = []

        if args is not None:
            matched_args = False
            for cand in candidates:
                ok, reason = deep_match(args, cand, subset=False)
                if ok:
                    matched_args = True
                    break
                if reason:
                    reasons.append(reason)
            if not matched_args:
                return False, reasons[0] if reasons else "arguments did not match"

        if subset is not None:
            ok, reason = deep_match(subset, call.args, subset=True)
            if not ok:
                return False, reason

        if matcher is not None:
            target = call.args
            ok, reason = deep_match(matcher, target, subset=False)
            if not ok:
                return False, reason

        return True, None

    def called_with(
        self,
        name: str,
        args: Any = None,
        subset: dict[str, Any] | None = None,
        matcher: Callable[[Any], bool] | re.Pattern[str] | Matcher | None = None,
    ) -> Expectation:
        """Assert that tool `name` was called at least once with matching arguments.

        Supports exact matching (`args=...`), deep dictionary subset matching (`subset=...`),
        and `ap.match.*` helpers / callables / compiled regexes.

        Example:
            ```python
            ap.expect(trace).called_with("get_order_status", subset={"order_id": "ORD-88123"})
            ```
        """
        calls = self._trace.tool_calls(name=name)
        if not calls:
            return self._record_failure(
                name="called_with",
                message=f"Expected tool '{name}' to be called with matching arguments, but '{name}' was never called.",
                expected=args
                if args is not None
                else (subset if subset is not None else repr(matcher)),
                actual="<not called>",
            )

        mismatch_reasons: list[str] = []
        for c in calls:
            ok, reason = self._matches_call_args(c, args=args, subset=subset, matcher=matcher)
            if ok:
                self._record_pass(
                    "called_with", f"Tool '{name}' called with matching args", [c.index]
                )
                return self
            mismatch_reasons.append(f"Step #{c.index}: {reason}")

        expected_desc = (
            args
            if args is not None
            else (subset if subset is not None else getattr(matcher, "description", repr(matcher)))
        )
        return self._record_failure(
            name="called_with",
            message=f"Tool '{name}' was called {len(calls)} time(s), but none matched expected arguments.",
            expected=expected_desc,
            actual=[c.args for c in calls],
            step_indices=[c.index for c in calls],
            details="\n".join(mismatch_reasons),
        )

    def called_before(self, first: str, second: str) -> Expectation:
        """Assert both `first` and `second` tools were called and `first` preceded `second`.

        Example:
            ```python
            ap.expect(trace).called_before("get_order_status", "send_email")
            ```
        """
        first_calls = self._trace.tool_calls(name=first)
        second_calls = self._trace.tool_calls(name=second)

        if not first_calls or not second_calls:
            missing = []
            if not first_calls:
                missing.append(first)
            if not second_calls:
                missing.append(second)
            return self._record_failure(
                name="called_before",
                message=f"Expected '{first}' to be called before '{second}', but tool(s) {missing} were never called.",
                expected=f"'{first}' called before '{second}'",
                actual=self._trace.tool_names(),
                step_indices=[c.index for c in (first_calls + second_calls)],
            )

        first_idx = first_calls[0].index
        second_idx = second_calls[0].index
        if first_idx >= second_idx:
            return self._record_failure(
                name="called_before",
                message=f"Expected '{first}' to be called before '{second}', but '{second}' ran at step #{second_idx} before '{first}' at step #{first_idx}.",
                expected=f"'{first}' before '{second}'",
                actual=f"'{second}' (#{second_idx}) before '{first}' (#{first_idx})",
                step_indices=[second_idx, first_idx],
            )

        self._record_pass(
            "called_before",
            f"'{first}' (#{first_idx}) preceded '{second}' (#{second_idx})",
            [first_idx, second_idx],
        )
        return self

    def called_after(self, later: str, earlier: str) -> Expectation:
        """Assert both `earlier` and `later` tools were called and `later` ran after `earlier`.

        Example:
            ```python
            ap.expect(trace).called_after("send_email", "get_order_status")
            ```
        """
        later_calls = self._trace.tool_calls(name=later)
        earlier_calls = self._trace.tool_calls(name=earlier)

        if not later_calls or not earlier_calls:
            missing = []
            if not earlier_calls:
                missing.append(earlier)
            if not later_calls:
                missing.append(later)
            return self._record_failure(
                name="called_after",
                message=f"Expected '{later}' to be called after '{earlier}', but tool(s) {missing} were never called.",
                expected=f"'{later}' called after '{earlier}'",
                actual=self._trace.tool_names(),
                step_indices=[c.index for c in (earlier_calls + later_calls)],
            )

        earlier_idx = earlier_calls[0].index
        later_idx = later_calls[0].index
        if later_idx <= earlier_idx:
            return self._record_failure(
                name="called_after",
                message=f"Expected '{later}' to be called after '{earlier}', but '{later}' ran at step #{later_idx} before '{earlier}' at step #{earlier_idx}.",
                expected=f"'{later}' after '{earlier}'",
                actual=f"'{later}' (#{later_idx}) before '{earlier}' (#{earlier_idx})",
                step_indices=[later_idx, earlier_idx],
            )

        self._record_pass(
            "called_after",
            f"'{later}' (#{later_idx}) ran after '{earlier}' (#{earlier_idx})",
            [earlier_idx, later_idx],
        )
        return self

    def never_called_before(self, name: str, prerequisite: str) -> Expectation:
        """Assert that tool `name` is never invoked unless `prerequisite` was already called first.

        Unlike `called_before`, this succeeds even if `name` is never called at all.

        Example:
            ```python
            ap.expect(trace).never_called_before("send_email", "get_order_status")
            ```
        """
        calls = self._trace.tool_calls(name=name)
        if not calls:
            self._record_pass("never_called_before", f"'{name}' was not called")
            return self

        prereq_calls = self._trace.tool_calls(name=prerequisite)
        first_call = calls[0]
        if not prereq_calls:
            return self._record_failure(
                name="never_called_before",
                message=(
                    f"Tool '{name}' was called at step #{first_call.index}, "
                    f"before prerequisite '{prerequisite}' was ever called."
                ),
                expected=f"'{prerequisite}' before '{name}'",
                actual=f"'{name}' (#{first_call.index}) with no prior '{prerequisite}'",
                step_indices=[first_call.index],
            )

        first_prereq = prereq_calls[0]
        if first_call.index < first_prereq.index:
            return self._record_failure(
                name="never_called_before",
                message=(
                    f"Safety violation: '{name}' was called at step #{first_call.index} "
                    f"BEFORE prerequisite '{prerequisite}' at step #{first_prereq.index}."
                ),
                expected=f"'{prerequisite}' before '{name}'",
                actual=f"'{name}' (#{first_call.index}) -> '{prerequisite}' (#{first_prereq.index})",
                step_indices=[first_call.index, first_prereq.index],
            )

        self._record_pass(
            "never_called_before",
            f"'{prerequisite}' (#{first_prereq.index}) preceded '{name}' (#{first_call.index})",
            [first_prereq.index, first_call.index],
        )
        return self

    def sequence(self, names: list[str], strict: bool = False) -> Expectation:
        """Assert that tool calls match the expected sequence of names.

        Args:
            names: Ordered list of expected tool names.
            strict: If True, `trace.tool_names()` must equal `names` exactly.
                If False, `names` must appear as an ordered subsequence.
        """
        actual_calls = self._trace.tool_calls()
        actual_names = [c.name for c in actual_calls]

        if strict:
            if actual_names != list(names):
                mismatch_indices: list[int] = []
                for idx in range(max(len(actual_names), len(names))):
                    act_n = actual_names[idx] if idx < len(actual_names) else None
                    exp_n = names[idx] if idx < len(names) else None
                    if act_n != exp_n and idx < len(actual_calls):
                        mismatch_indices.append(actual_calls[idx].index)
                return self._record_failure(
                    name="sequence",
                    message=f"Expected exact tool sequence {names}, got {actual_names}.",
                    expected=names,
                    actual=actual_names,
                    step_indices=mismatch_indices,
                )
            self._record_pass("sequence", f"Matched exact tool sequence {names}")
            return self

        # Subsequence check
        pos = 0
        for act in actual_names:
            if pos < len(names) and act == names[pos]:
                pos += 1
        if pos != len(names):
            missing = names[pos:]
            return self._record_failure(
                name="sequence",
                message=f"Expected tool subsequence {names} inside {actual_names} (stopped before {missing}).",
                expected=names,
                actual=actual_names,
                step_indices=[c.index for c in actual_calls],
            )

        self._record_pass("sequence", f"Matched tool subsequence {names}")
        return self

    def no_repeated_calls(self, name: str | None = None, same_args: bool = True) -> Expectation:
        """Detect repetitive tool loops.

        Args:
            name: Optional tool name to scope check to (defaults to all tools).
            same_args: If True, only flags repeated calls with identical canonical arguments.
                If False, flags calling the same tool more than once regardless of arguments.
        """
        calls = self._trace.tool_calls(name=name)
        seen: dict[Any, int] = {}
        duplicate_steps: list[int] = []
        dup_desc: str | None = None

        for c in calls:
            key: Any
            if same_args:
                key = (c.name, canonical_json(c.args))
            else:
                key = c.name

            if key in seen:
                duplicate_steps.extend([seen[key], c.index])
                if dup_desc is None:
                    dup_desc = f"tool '{c.name}' repeated at steps #{seen[key]} and #{c.index}" + (
                        " with identical arguments" if same_args else ""
                    )
            else:
                seen[key] = c.index

        if duplicate_steps:
            return self._record_failure(
                name="no_repeated_calls",
                message=f"Detected repeated tool loop: {dup_desc}.",
                expected="no repeated tool calls",
                actual=dup_desc,
                step_indices=sorted(set(duplicate_steps)),
            )

        self._record_pass("no_repeated_calls", "No repeated tool loops detected")
        return self

    def no_tool_errors(self) -> Expectation:
        """Assert that no tool call raised or recorded an error."""
        err_calls = [c for c in self._trace.tool_calls() if c.error is not None]
        if err_calls:
            indices = [c.index for c in err_calls]
            msgs = [
                f"Step #{c.index} '{c.name}': {c.error.type}: {c.error.message}"
                for c in err_calls
                if c.error
            ]
            return self._record_failure(
                name="no_tool_errors",
                message=f"Expected zero tool errors, but {len(err_calls)} tool call(s) failed.",
                expected="0 tool errors",
                actual=msgs,
                step_indices=indices,
                details="\n".join(msgs),
            )
        self._record_pass("no_tool_errors", "Zero tool errors")
        return self

    def tool_failed(self, name: str) -> Expectation:
        """Assert that tool `name` failed with an error at least once."""
        calls = self._trace.tool_calls(name=name)
        err_calls = [c for c in calls if c.error is not None]
        if not err_calls:
            return self._record_failure(
                name="tool_failed",
                message=f"Expected tool '{name}' to fail, but no error was recorded on any call.",
                expected=f"error in '{name}'",
                actual="no error" if calls else "<not called>",
                step_indices=[c.index for c in calls],
            )
        self._record_pass(
            "tool_failed", f"Tool '{name}' failed as expected", [c.index for c in err_calls]
        )
        return self

    # --- Budget Assertions ---

    def max_steps(self, n: int) -> Expectation:
        """Assert total trace step count does not exceed `n`."""
        actual = self._trace.step_count
        if actual > n:
            extra_indices = [s.index for s in self._trace.steps[n:]]
            return self._record_failure(
                name="max_steps",
                message=f"Expected at most {n} step(s), but trace executed {actual} step(s).",
                expected=f"<= {n} steps",
                actual=actual,
                step_indices=extra_indices,
            )
        self._record_pass("max_steps", f"Step count {actual} <= {n}")
        return self

    def max_llm_calls(self, n: int) -> Expectation:
        """Assert total LLM calls do not exceed `n`."""
        llms = self._trace.llm_calls()
        actual = len(llms)
        if actual > n:
            return self._record_failure(
                name="max_llm_calls",
                message=f"Expected at most {n} LLM call(s), but trace executed {actual}.",
                expected=f"<= {n} LLM calls",
                actual=actual,
                step_indices=[c.index for c in llms[n:]],
            )
        self._record_pass("max_llm_calls", f"LLM calls {actual} <= {n}")
        return self

    def max_tokens(self, n: int) -> Expectation:
        """Assert total token usage across the run does not exceed `n`."""
        actual = self._trace.total_tokens
        if actual > n:
            llm_steps = [c.index for c in self._trace.llm_calls() if c.tokens > 0]
            return self._record_failure(
                name="max_tokens",
                message=f"Token budget exceeded: used {actual} tokens (limit: {n}).",
                expected=f"<= {n} tokens",
                actual=actual,
                step_indices=llm_steps,
            )
        self._record_pass("max_tokens", f"Tokens {actual} <= {n}")
        return self

    def max_cost(self, usd: float) -> Expectation:
        """Assert total estimated USD cost does not exceed `usd`."""
        actual = self._trace.total_cost
        if actual > usd:
            cost_steps = [c.index for c in self._trace.llm_calls() if c.cost > 0]
            return self._record_failure(
                name="max_cost",
                message=f"Cost budget exceeded: spent ${actual:.6f} (limit: ${usd:.6f}).",
                expected=f"<= ${usd:.6f}",
                actual=round(actual, 6),
                step_indices=cost_steps,
            )
        self._record_pass("max_cost", f"Cost ${actual:.6f} <= ${usd:.6f}")
        return self

    def max_duration_ms(self, n: float) -> Expectation:
        """Assert total run latency in milliseconds does not exceed `n`."""
        actual = self._trace.duration_ms
        if actual > n:
            slowest = max(self._trace.steps, key=lambda s: s.duration_ms, default=None)
            return self._record_failure(
                name="max_duration_ms",
                message=f"Duration budget exceeded: ran for {actual:.1f}ms (limit: {n:.1f}ms).",
                expected=f"<= {n:.1f}ms",
                actual=round(actual, 2),
                step_indices=[slowest.index] if slowest else [],
            )
        self._record_pass("max_duration_ms", f"Duration {actual:.1f}ms <= {n:.1f}ms")
        return self

    # --- Output Assertions ---

    def _output_as_str(self) -> str:
        out = self._trace.final_output
        if out is None:
            return ""
        if isinstance(out, str):
            return out
        try:
            return json.dumps(out, sort_keys=True)
        except Exception:
            return str(out)

    def output_contains(self, text: str, case: bool = False) -> Expectation:
        """Assert that final output contains substring `text` (case-insensitive by default)."""
        out_str = self._output_as_str()
        found = (text in out_str) if case else (text.lower() in out_str.lower())
        if not found:
            return self._record_failure(
                name="output_contains",
                message=f"Expected final output to contain {text!r} (case={case}).",
                expected=text,
                actual=out_str,
            )
        self._record_pass("output_contains", f"Output contained {text!r}")
        return self

    def output_matches(self, pattern: str | re.Pattern[str], flags: int = 0) -> Expectation:
        """Assert that final output matches regular expression `pattern`."""
        out_str = self._output_as_str()
        compiled = re.compile(pattern, flags) if isinstance(pattern, str) else pattern
        if compiled.search(out_str) is None:
            return self._record_failure(
                name="output_matches",
                message=f"Expected final output to match regex /{compiled.pattern}/.",
                expected=compiled.pattern,
                actual=out_str,
            )
        self._record_pass("output_matches", f"Output matched /{compiled.pattern}/")
        return self

    def output_equals(self, value: Any) -> Expectation:
        """Assert that `trace.final_output` equals `value`."""
        actual = self._trace.final_output
        if actual != value:
            return self._record_failure(
                name="output_equals",
                message="Expected final output to equal reference value.",
                expected=value,
                actual=actual,
            )
        self._record_pass("output_equals", "Output matched reference value")
        return self

    def output_json_matches(self, schema: dict[str, Any]) -> Expectation:
        """Assert that final output (parsed from JSON if str) satisfies JSON Schema `schema`."""
        raw = self._trace.final_output
        parsed: Any = raw
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                return self._record_failure(
                    name="output_json_matches",
                    message=f"Expected final output to be valid JSON matching schema, but JSON parsing failed: {exc.msg}",
                    expected=schema,
                    actual=raw,
                )

        err = _validate_json_schema(parsed, schema)
        if err is not None:
            return self._record_failure(
                name="output_json_matches",
                message=f"Final output failed JSON Schema validation ({err}).",
                expected=schema,
                actual=parsed,
            )
        self._record_pass("output_json_matches", "Output matched JSON schema")
        return self

    def output_satisfies(
        self, predicate: Callable[[Any], bool], description: str = "custom predicate"
    ) -> Expectation:
        """Assert that `predicate(trace.final_output)` returns True."""
        actual = self._trace.final_output
        try:
            ok = bool(predicate(actual))
        except Exception as exc:
            return self._record_failure(
                name="output_satisfies",
                message=f"Output predicate ({description}) raised {type(exc).__name__}: {exc}",
                expected=description,
                actual=actual,
            )

        if not ok:
            return self._record_failure(
                name="output_satisfies",
                message=f"Expected final output to satisfy: {description}.",
                expected=description,
                actual=actual,
            )
        self._record_pass("output_satisfies", f"Output satisfied: {description}")
        return self

    def output_similar_to(self, reference: str, threshold: float = 0.6) -> Expectation:
        """Assert lexical similarity between final output and `reference` meets `threshold`.

        Uses `compute_lexical_similarity` (50% token Jaccard + 50% difflib SequenceMatcher).
        """
        actual_str = self._output_as_str()
        score = compute_lexical_similarity(actual_str, reference)
        if score < threshold:
            return self._record_failure(
                name="output_similar_to",
                message=(
                    f"Output similarity {score:.3f} is below required threshold {threshold:.3f}."
                ),
                expected=f"similarity >= {threshold:.3f} to {reference!r}",
                actual=f"score={score:.3f}, output={actual_str!r}",
            )
        self._record_pass(
            "output_similar_to",
            f"Output similarity {score:.3f} >= {threshold:.3f}",
        )
        return self

    # --- Baseline Behavior Comparison ---

    def matches_baseline(
        self,
        baseline: Cassette | Trace,
        ignore: list[str] | None = None,
    ) -> Expectation:
        """Compare tool call sequence and arguments against a recorded `Cassette` or `Trace`.

        Reuses Phase 2 canonical fingerprinting and `Divergence` diagnostics to report
        the first discrepancy with step index and unified diff.
        """
        ignore_set = set(DEFAULT_IGNORE_KEYS) | set(ignore or [])
        norm = FingerprintNormalizer(ignore_keys=ignore_set)

        if isinstance(baseline, Cassette):
            expected_calls: list[tuple[str, Any, int]] = [
                (i.name, _extract_normalized_args(i.request), i.index)
                for i in baseline.interactions
                if i.kind == "tool"
            ]
        else:
            expected_calls = [(c.name, c.args, c.index) for c in baseline.tool_calls()]

        actual_calls = self._trace.tool_calls()
        common_len = min(len(expected_calls), len(actual_calls))

        for pos in range(common_len):
            exp_name, exp_args, _exp_step = expected_calls[pos]
            act_call = actual_calls[pos]
            exp_payload = {"name": exp_name, "args": exp_args}
            act_payload = {"name": act_call.name, "args": act_call.args}
            exp_fp = compute_fingerprint(exp_payload, normalizer=norm)
            act_fp = compute_fingerprint(act_payload, normalizer=norm)

            if act_call.name != exp_name or exp_fp != act_fp:
                diff_str = compute_readable_diff(exp_payload, act_payload)
                div = Divergence(
                    index=act_call.index,
                    kind="tool",
                    name=act_call.name,
                    expected_fingerprint=exp_fp,
                    actual_fingerprint=act_fp,
                    resolution="error",
                    expected_request=exp_payload,
                    actual_request=act_payload,
                    diff=diff_str,
                )
                self.last_divergence = div
                return self._record_failure(
                    name="matches_baseline",
                    message=(
                        f"Trace diverged from baseline at step #{act_call.index}: "
                        f"expected tool '{exp_name}', got '{act_call.name}'."
                    ),
                    expected=exp_payload,
                    actual=act_payload,
                    step_indices=[act_call.index],
                    details=diff_str,
                )

        if len(actual_calls) != len(expected_calls):
            extra_indices = [c.index for c in actual_calls[common_len:]]
            exp_names = [e[0] for e in expected_calls]
            act_names = [a.name for a in actual_calls]
            div = Divergence(
                index=actual_calls[-1].index if actual_calls else 0,
                kind="tool",
                name=actual_calls[-1].name if actual_calls else "<none>",
                expected_fingerprint=None,
                actual_fingerprint=compute_fingerprint(act_names, normalizer=norm),
                resolution="error",
                expected_request=exp_names,
                actual_request=act_names,
                diff=compute_readable_diff(exp_names, act_names),
            )
            self.last_divergence = div
            return self._record_failure(
                name="matches_baseline",
                message=(
                    f"Tool call count diverged from baseline: expected {len(expected_calls)} "
                    f"tool call(s) {exp_names}, got {len(actual_calls)} {act_names}."
                ),
                expected=exp_names,
                actual=act_names,
                step_indices=extra_indices,
                details=div.diff,
            )

        self._record_pass("matches_baseline", f"Matched baseline across {common_len} tool call(s)")
        return self

    def no_regression_vs(
        self,
        baseline: Trace | Cassette | str | Any,
        policy: Any = "default",
        ignore: list[str] | None = None,
    ) -> Expectation:
        """Compare this trace against `baseline` using the Phase 4 behavior diff engine.

        Unlike `matches_baseline()` (which performs strict positional tool-call equality),
        `no_regression_vs()` uses sequence alignment, reorder detection, lexical output
        similarity, metric tolerances, and policy rules. Fails only when the classification
        is `REGRESSION`.
        """
        from agentprobe.diff.engine import diff as compute_diff
        from agentprobe.diff.models import DiffClassification
        from agentprobe.diff.policy import resolve_policy

        pol = resolve_policy(policy)
        if ignore:
            merged = sorted(set(pol.ignore_keys) | set(ignore))
            pol = pol.__class__(**{**pol.to_dict(), "ignore_keys": merged})

        diff_res = compute_diff(baseline, self._trace, policy=pol)
        self.last_diff = diff_res

        if diff_res.classification == DiffClassification.REGRESSION:
            reg_findings = [f for f in diff_res.findings if f.severity == "regression"]
            step_indices = sorted(
                {f.step_index_b for f in reg_findings if f.step_index_b is not None}
            )
            primary_msg = (
                reg_findings[0].message
                if reg_findings
                else "Candidate trace classified as REGRESSION against baseline."
            )
            rules = [f.rule for f in reg_findings]
            return self._record_failure(
                name="no_regression_vs",
                message=f"Behavior regression vs baseline ({', '.join(rules)}): {primary_msg}",
                expected=f"classification != REGRESSION (policy={pol.name})",
                actual=f"{diff_res.classification.value} ({len(reg_findings)} regression finding(s))",
                step_indices=step_indices,
                details=diff_res.to_text(color=False),
            )

        self._record_pass(
            "no_regression_vs",
            f"No regression vs baseline (classification={diff_res.classification.value})",
        )
        return self

    # --- Custom Registered Assertion Dispatch ---

    def __getattr__(self, name: str) -> Callable[..., Expectation]:
        if name in _CUSTOM_ASSERTIONS:
            custom_fn = _CUSTOM_ASSERTIONS[name]

            def _runner(*args: Any, **kwargs: Any) -> Expectation:
                try:
                    result = custom_fn(self._trace, *args, **kwargs)
                except AssertionError as exc:
                    return self._record_failure(
                        name=name,
                        message=str(exc) or f"Custom assertion '{name}' failed.",
                    )

                if isinstance(result, tuple) and len(result) == 2:
                    passed, msg = bool(result[0]), str(result[1])
                else:
                    passed, msg = bool(result), f"Custom assertion '{name}' failed."

                if not passed:
                    return self._record_failure(name=name, message=msg)

                self._record_pass(name, f"Custom assertion '{name}' passed")
                return self

            return _runner
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


class SoftExpectationContext:
    """Context manager for `with ap.expect.soft() as e:` multi-assertion aggregation."""

    def __init__(self) -> None:
        self._failures: list[AssertionFailure] = []
        self._last_trace: Trace | None = None

    def __call__(self, trace: Trace | ReplayResult) -> Expectation:
        resolved = Trace.from_replay_result(trace) if isinstance(trace, ReplayResult) else trace
        self._last_trace = resolved
        return Expectation(resolved, soft=True, _collector=self._failures)

    def expect(self, trace: Trace | ReplayResult) -> Expectation:
        """Create a soft Expectation bound to this context."""
        return self(trace)

    @property
    def failures(self) -> list[AssertionFailure]:
        """All failures collected within this soft assertion block."""
        return list(self._failures)

    def assert_all(self) -> None:
        """Raise an aggregated `AgentAssertionError` if any failures were recorded."""
        if self._failures:
            all_steps: set[int] = set()
            for f in self._failures:
                all_steps.update(f.step_indices)
            rendered = (
                self._last_trace.render(highlight_steps=all_steps)
                if self._last_trace is not None
                else self._failures[-1].trace_render
            )
            raise AgentAssertionError(self._failures, trace_render=rendered)

    def __enter__(self) -> SoftExpectationContext:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        if exc_type is None:
            self.assert_all()


class _ExpectEntryPoint:
    """Entry point exposed as `ap.expect(trace)` supporting `.soft()` and `.register(name)`."""

    def __call__(self, trace: Trace | ReplayResult, soft: bool = False) -> Expectation:
        """Begin a fluent behavioral expectation chain on a `Trace` or `ReplayResult`."""
        resolved = Trace.from_replay_result(trace) if isinstance(trace, ReplayResult) else trace
        return Expectation(resolved, soft=soft)

    def soft(self) -> SoftExpectationContext:
        """Enter a soft assertion block that collects all failures and raises once at exit.

        Example:
            ```python
            with ap.expect.soft() as e:
                e(trace).called("get_order_status").max_steps(3).output_contains("ORD-123")
            ```
        """
        return SoftExpectationContext()

    def register(self, name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Register a custom reusable assertion callable on `Expectation`.

        Example:
            ```python
            @ap.expect.register("used_only_approved_tools")
            def check_approved(trace, allowed: set[str]):
                bad = [c for c in trace.tool_calls() if c.name not in allowed]
                if bad:
                    return False, f"Unapproved tools used: {[c.name for c in bad]}"
                return True
            ```
        """
        if not name or not name.isidentifier():
            raise ValueError(f"Invalid assertion name: {name!r}")

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            _CUSTOM_ASSERTIONS[name] = fn
            return fn

        return decorator


expect = _ExpectEntryPoint()
