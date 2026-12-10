"""Structured assertion failures and rich error formatting for behavioral agent tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class AssertionFailure:
    """Structured details of a single failed behavioral assertion."""

    name: str
    message: str
    expected: Any = None
    actual: Any = None
    step_indices: list[int] = field(default_factory=list)
    details: str | None = None
    trace_render: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize failure metadata into JSON-compatible structure."""
        return {
            "name": self.name,
            "message": self.message,
            "expected": self.expected,
            "actual": self.actual,
            "step_indices": list(self.step_indices),
            "details": self.details,
        }


def _format_failure_block(
    failure: AssertionFailure,
    number: int | None = None,
    *,
    include_message: bool = True,
) -> str:
    prefix = f"[{number}] " if number is not None else ""
    if include_message:
        lines: list[str] = [f"{prefix}{failure.name}: {failure.message}"]
    else:
        lines = [f"  Assertion: {failure.name}"]
    if failure.expected is not None or failure.actual is not None:
        lines.append(f"  Expected:  {failure.expected!r}")
        lines.append(f"  Actual:    {failure.actual!r}")
    if failure.step_indices:
        steps_str = ", ".join(str(i) for i in sorted(set(failure.step_indices)))
        lines.append(f"  Steps:     [{steps_str}]")
    if failure.details:
        lines.append("  Details:")
        for line in failure.details.splitlines():
            lines.append(f"    {line}")
    return "\n".join(lines)


class AgentAssertionError(AssertionError):
    """AssertionError subclass raised when one or more agent behavioral assertions fail.

    Carries structured `failures` metadata and formats expected vs actual values,
    highlighted step indices, and the compact rendered trace table without repeating
    the headline sentence.
    """

    def __init__(
        self,
        failures: list[AssertionFailure] | AssertionFailure,
        trace_render: str | None = None,
    ) -> None:
        if isinstance(failures, AssertionFailure):
            self.failures = [failures]
        else:
            self.failures = list(failures)

        self.trace_render = trace_render or (
            self.failures[-1].trace_render if self.failures else None
        )

        if len(self.failures) == 1:
            header = f"AgentProbe Assertion Failed: {self.failures[0].message}"
            body = _format_failure_block(self.failures[0], include_message=False)
        else:
            header = f"AgentProbe Soft Assertions Failed ({len(self.failures)} failures):"
            body = "\n\n".join(
                _format_failure_block(f, number=idx + 1, include_message=True)
                for idx, f in enumerate(self.failures)
            )

        sections = [header, "", body]
        if self.trace_render:
            sections.extend(["", "Trace Execution Steps:", self.trace_render])

        super().__init__("\n".join(sections))
