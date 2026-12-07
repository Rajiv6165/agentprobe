"""Composable argument and value matchers for AgentProbe assertions."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any


class Matcher:
    """Base predicate matcher usable inside `called_with(args=..., subset=...)`."""

    def __init__(self, predicate: Callable[[Any], bool], description: str) -> None:
        self._predicate = predicate
        self.description = description

    def matches(self, value: Any) -> bool:
        """Evaluate whether `value` satisfies this matcher."""
        try:
            return bool(self._predicate(value))
        except Exception:
            return False

    def __call__(self, value: Any) -> bool:
        return self.matches(value)

    def __repr__(self) -> str:
        return self.description


class _MatchNamespace:
    """Factory helpers exposed as `ap.match.*` for expressive argument assertions.

    Example:
        ```python
        ap.expect(trace).called_with(
            "send_email",
            subset={
                "recipient": ap.match.regex(r".+@example\\.com"),
                "subject": ap.match.contains("ORD-88123"),
            },
        )
        ```
    """

    def any(self) -> Matcher:
        """Match any value (including None)."""
        return Matcher(lambda _v: True, "match.any()")

    def regex(self, pattern: str | re.Pattern[str], flags: int = 0) -> Matcher:
        """Match strings matching the given regular expression."""
        compiled = re.compile(pattern, flags) if isinstance(pattern, str) else pattern
        return Matcher(
            lambda v: isinstance(v, str) and compiled.search(v) is not None,
            f"match.regex({compiled.pattern!r})",
        )

    def contains(self, item: Any, case: bool = True) -> Matcher:
        """Match strings containing substring or collections containing item."""

        def _check(v: Any) -> bool:
            if isinstance(v, str) and isinstance(item, str):
                return (item in v) if case else (item.lower() in v.lower())
            if isinstance(v, (list, tuple, set, dict)):
                return item in v
            return False

        return Matcher(_check, f"match.contains({item!r})")

    def gt(self, threshold: int | float) -> Matcher:
        """Match numeric values strictly greater than `threshold`."""
        return Matcher(
            lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v > threshold,
            f"match.gt({threshold!r})",
        )

    def lt(self, threshold: int | float) -> Matcher:
        """Match numeric values strictly less than `threshold`."""
        return Matcher(
            lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v < threshold,
            f"match.lt({threshold!r})",
        )

    def between(self, low: int | float, high: int | float, inclusive: bool = True) -> Matcher:
        """Match numeric values within `[low, high]` (or open interval if `inclusive=False`)."""

        def _check(v: Any) -> bool:
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                return False
            return (low <= v <= high) if inclusive else (low < v < high)

        return Matcher(_check, f"match.between({low!r}, {high!r}, inclusive={inclusive})")

    def instance_of(self, expected_type: type[Any] | tuple[type[Any], ...]) -> Matcher:
        """Match values that are instances of `expected_type`."""
        type_name = (
            expected_type.__name__ if isinstance(expected_type, type) else repr(expected_type)
        )
        return Matcher(
            lambda v: isinstance(v, expected_type),
            f"match.instance_of({type_name})",
        )

    def predicate(self, fn: Callable[[Any], bool], description: str | None = None) -> Matcher:
        """Wrap an arbitrary callable predicate with a readable description."""
        desc = description or getattr(fn, "__name__", "<predicate>")
        return Matcher(fn, f"match.predicate({desc})")


match = _MatchNamespace()


def deep_match(
    expected: Any,
    actual: Any,
    subset: bool = False,
    path: str = "$",
) -> tuple[bool, str | None]:
    """Recursively compare `expected` (which may contain matchers/regex/callables) to `actual`.

    Args:
        expected: Reference value, dict, list, `Matcher`, `re.Pattern`, or callable.
        actual: Actual value observed during execution.
        subset: If True, dictionaries in `actual` may contain additional keys not in `expected`.
        path: Current JSON-like path for clear mismatch diagnostics.

    Returns:
        `(True, None)` if matched, else `(False, diagnostic_reason)`.
    """
    if isinstance(expected, Matcher):
        if expected.matches(actual):
            return True, None
        return False, f"at {path}: expected {expected.description}, got {actual!r}"

    if isinstance(expected, re.Pattern):
        if isinstance(actual, str) and expected.search(actual) is not None:
            return True, None
        return False, f"at {path}: expected regex /{expected.pattern}/, got {actual!r}"

    if callable(expected) and not isinstance(expected, type):
        try:
            if expected(actual):
                return True, None
        except Exception as exc:
            return False, f"at {path}: matcher raised {exc!r} for value {actual!r}"
        return False, f"at {path}: predicate failed for value {actual!r}"

    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False, f"at {path}: expected dict, got {type(actual).__name__} ({actual!r})"
        if not subset:
            extra = set(actual.keys()) - set(expected.keys())
            if extra:
                return False, f"at {path}: unexpected keys {sorted(extra)}"
        for key, exp_val in expected.items():
            if key not in actual:
                return False, f"at {path}.{key}: missing key (expected {exp_val!r})"
            ok, reason = deep_match(exp_val, actual[key], subset=subset, path=f"{path}.{key}")
            if not ok:
                return False, reason
        return True, None

    if isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)):
            return False, f"at {path}: expected sequence, got {type(actual).__name__}"
        if subset:
            # Check that every expected item matches at least one item in actual
            for idx, exp_item in enumerate(expected):
                if not any(
                    deep_match(exp_item, act_item, subset=True, path=f"{path}[{idx}]")[0]
                    for act_item in actual
                ):
                    return (
                        False,
                        f"at {path}[{idx}]: expected element matching {exp_item!r} in {actual!r}",
                    )
            return True, None
        if len(expected) != len(actual):
            return False, f"at {path}: expected length {len(expected)}, got {len(actual)}"
        for idx, (exp_item, act_item) in enumerate(zip(expected, actual, strict=True)):
            ok, reason = deep_match(exp_item, act_item, subset=False, path=f"{path}[{idx}]")
            if not ok:
                return False, reason
        return True, None

    if expected == actual:
        return True, None
    return False, f"at {path}: expected {expected!r}, got {actual!r}"
