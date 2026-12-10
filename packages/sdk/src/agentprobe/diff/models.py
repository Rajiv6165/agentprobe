"""Structured Pydantic v2 data models for single-run diffing and multi-run comparison."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

DIFF_SCHEMA_VERSION = "1.0"
COMPARISON_SCHEMA_VERSION = "1.0"


class ChangeType(str, Enum):
    """Typed taxonomy of behavioral differences between two agent runs."""

    ADDED = "ADDED"
    REMOVED = "REMOVED"
    REORDERED = "REORDERED"
    ARGS_CHANGED = "ARGS_CHANGED"
    RESULT_CHANGED = "RESULT_CHANGED"
    ERROR_CHANGED = "ERROR_CHANGED"
    LLM_CHANGED = "LLM_CHANGED"
    OUTPUT_CHANGED = "OUTPUT_CHANGED"


class DiffClassification(str, Enum):
    """Policy verdict over a single-run behavioral diff."""

    IDENTICAL = "IDENTICAL"
    BENIGN = "BENIGN"
    CHANGED = "CHANGED"
    REGRESSION = "REGRESSION"


class ComparisonVerdict(str, Enum):
    """Statistical verdict over a multi-run behavioral comparison."""

    NO_SIGNIFICANT_CHANGE = "NO_SIGNIFICANT_CHANGE"
    SIGNIFICANT_CHANGE = "SIGNIFICANT_CHANGE"
    REGRESSION = "REGRESSION"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class RunDescriptor(BaseModel):
    """Compact descriptor identifying one trace/cassette/run being compared."""

    source_type: Literal["trace", "cassette", "run_id", "jsonl"] = "trace"
    run_id: str | None = None
    cassette_id: str | None = None
    name: str | None = None
    agent_name: str | None = None
    agent_version: str | None = None
    status: str = "success"
    step_count: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    duration_ms: float = 0.0
    final_output: Any = None


class StepDescriptor(BaseModel):
    """Normalized representation of a single execution step used for alignment and diffing."""

    index: int
    kind: str  # "llm" | "tool" | "capture" | "agent"
    name: str
    args: Any = None
    result: Any = None
    error: str | None = None
    error_type: str | None = None
    model: str | None = None
    prompt_message_count: int = 0
    last_prompt_message: str | None = None
    tool_calls_requested: list[str] = Field(default_factory=list)
    tokens: int = 0
    cost: float = 0.0
    duration_ms: float = 0.0
    fingerprint: str = ""
    args_summary: str = ""


class StepAlignment(BaseModel):
    """Single row in the aligned step table comparing baseline (A) and candidate (B)."""

    marker: Literal["=", "~", "+", "-", "↕"]
    index_a: int | None = None
    index_b: int | None = None
    step_a: StepDescriptor | None = None
    step_b: StepDescriptor | None = None
    note: str = ""


class ArgDiffEntry(BaseModel):
    """Deep JSON path difference inside step arguments or payloads."""

    path: str
    old_value: Any = None
    new_value: Any = None
    change_kind: Literal["modified", "added", "removed"] = "modified"


class ChangeRecord(BaseModel):
    """Typed structured behavioral change detected between baseline and candidate."""

    change_type: ChangeType
    kind: str
    name: str
    index_a: int | None = None
    index_b: int | None = None
    summary: str
    arg_diffs: list[ArgDiffEntry] = Field(default_factory=list)
    similarity: float | None = None
    unified_diff: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class MetricDelta(BaseModel):
    """Numeric metric delta between baseline and candidate."""

    name: str
    baseline: float
    candidate: float
    abs_delta: float
    pct_delta: float | None = None


class ToolCountDelta(BaseModel):
    """Per-tool call frequency change between baseline and candidate."""

    tool_name: str
    baseline_count: int
    candidate_count: int
    delta: int


class MetricDeltas(BaseModel):
    """Aggregate execution metric deltas between two runs."""

    steps: MetricDelta
    llm_calls: MetricDelta
    tool_calls: MetricDelta
    tokens: MetricDelta
    cost: MetricDelta
    duration_ms: MetricDelta
    per_tool_counts: list[ToolCountDelta] = Field(default_factory=list)


class DiffFinding(BaseModel):
    """Policy rule evaluation outcome explaining WHY a classification was assigned."""

    severity: Literal["info", "warning", "regression"]
    rule: str
    message: str
    step_index_a: int | None = None
    step_index_b: int | None = None


class DiffResult(BaseModel):
    """Complete serializable output of comparing two single agent executions."""

    schema_version: str = Field(default=DIFF_SCHEMA_VERSION)
    run_a: RunDescriptor
    run_b: RunDescriptor
    alignment: list[StepAlignment] = Field(default_factory=list)
    changes: list[ChangeRecord] = Field(default_factory=list)
    metric_deltas: MetricDeltas
    classification: DiffClassification
    findings: list[DiffFinding] = Field(default_factory=list)
    policy: dict[str, Any] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)
    alignment_algorithm: str = "needleman_wunsch"

    def render(self, fmt: str = "text", color: bool | None = None) -> str:
        """Render this diff as terminal text, GitHub-flavored Markdown, or JSON."""
        from agentprobe.diff.render import render_diff_markdown, render_diff_text

        fmt_clean = fmt.strip().lower()
        if fmt_clean == "json":
            return self.model_dump_json(indent=2)
        if fmt_clean in ("markdown", "md"):
            return render_diff_markdown(self)
        return render_diff_text(self, color=color)

    def to_text(self, color: bool | None = None) -> str:
        """Render as terminal text (colored when TTY or explicitly enabled)."""
        return self.render("text", color=color)

    def to_markdown(self) -> str:
        """Render as GitHub PR-ready Markdown (<= 60,000 chars)."""
        return self.render("markdown")

    def to_json(self) -> str:
        """Render as indented JSON string."""
        return self.render("json")


# --- Multi-Run Statistical Comparison Models (Part 2) ---


class MetricStats(BaseModel):
    """Summary distribution statistics for one numeric metric across a run group."""

    n: int
    mean: float
    median: float
    p95: float
    stdev: float


class MetricShift(BaseModel):
    """Statistical test comparing one metric across Group A and Group B."""

    metric: str
    group_a: MetricStats
    group_b: MetricStats
    abs_diff: float
    pct_diff: float | None = None
    p_value: float | None = None
    effect_size_d: float | None = None
    significant: bool = False
    note: str = ""


class ToolFrequencyStats(BaseModel):
    """Per-tool invocation statistics and shift test across two groups of runs."""

    tool_name: str
    mean_calls_a: float
    mean_calls_b: float
    run_rate_a: float
    run_rate_b: float
    rate_diff: float
    p_value: float | None = None
    effect_size_d: float | None = None
    significant: bool = False


class GroupSummary(BaseModel):
    """Aggregate behavioral profile for a group of agent runs."""

    label: str
    run_count: int
    run_ids: list[str] = Field(default_factory=list)
    success_rate: float
    steps: MetricStats
    tokens: MetricStats
    cost: MetricStats
    duration_ms: MetricStats
    within_group_output_similarity: float | None = None
    tool_transitions: dict[str, float] = Field(default_factory=dict)


class ComparisonFinding(BaseModel):
    """Plain-English statistical or policy finding from a multi-run comparison."""

    severity: Literal["info", "warning", "regression"]
    rule: str
    message: str


class ComparisonResult(BaseModel):
    """Complete serializable result of comparing two multi-run agent cohorts."""

    schema_version: str = Field(default=COMPARISON_SCHEMA_VERSION)
    group_a: GroupSummary
    group_b: GroupSummary
    verdict: ComparisonVerdict
    insufficient_data: bool = False
    metric_shifts: list[MetricShift] = Field(default_factory=list)
    tool_shifts: list[ToolFrequencyStats] = Field(default_factory=list)
    transition_js_divergence: float = 0.0
    findings: list[ComparisonFinding] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)
    limits: list[str] = Field(
        default_factory=lambda: [
            "Permutation p-values and Cohen's d assume independent, exchangeable runs within each cohort.",
            "Small sample sizes (N < 3 per group) lack statistical power and report INSUFFICIENT_DATA instead of p-values.",
            "Output similarity is purely lexical (50% token Jaccard + 50% SequenceMatcher), not semantic NLI.",
        ]
    )

    def render(self, fmt: str = "text", color: bool | None = None) -> str:
        """Render this multi-run comparison as terminal text, Markdown, or JSON."""
        from agentprobe.diff.render import render_comparison_markdown, render_comparison_text

        fmt_clean = fmt.strip().lower()
        if fmt_clean == "json":
            return self.model_dump_json(indent=2)
        if fmt_clean in ("markdown", "md"):
            return render_comparison_markdown(self)
        return render_comparison_text(self, color=color)
