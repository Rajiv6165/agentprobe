"""AgentProbe behavioral assertion library."""

from __future__ import annotations

from agentprobe.expect.errors import AgentAssertionError, AssertionFailure
from agentprobe.expect.expectation import (
    Expectation,
    SoftExpectationContext,
    compute_lexical_similarity,
    expect,
    reset_assertion_hook,
    set_assertion_hook,
)
from agentprobe.expect.matchers import Matcher, deep_match, match

__all__ = [
    "AgentAssertionError",
    "AssertionFailure",
    "Expectation",
    "Matcher",
    "SoftExpectationContext",
    "compute_lexical_similarity",
    "deep_match",
    "expect",
    "match",
    "reset_assertion_hook",
    "set_assertion_hook",
]
