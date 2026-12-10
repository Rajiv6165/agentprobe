"""AgentProbe Behavior Diff Engine: single-run alignment/diff and multi-run statistical comparison."""

from __future__ import annotations

from agentprobe.diff.align import AlignedPair, AlignmentOutput, align_steps, argument_similarity
from agentprobe.diff.compare import (
    compare,
    compute_cohens_d,
    compute_metric_stats,
    jensen_shannon_divergence,
    permutation_test_means,
)
from agentprobe.diff.engine import diff
from agentprobe.diff.models import (
    COMPARISON_SCHEMA_VERSION,
    DIFF_SCHEMA_VERSION,
    ArgDiffEntry,
    ChangeRecord,
    ChangeType,
    ComparisonFinding,
    ComparisonResult,
    ComparisonVerdict,
    DiffClassification,
    DiffFinding,
    DiffResult,
    GroupSummary,
    MetricDelta,
    MetricDeltas,
    MetricShift,
    MetricStats,
    RunDescriptor,
    StepAlignment,
    StepDescriptor,
    ToolCountDelta,
    ToolFrequencyStats,
)
from agentprobe.diff.policy import DiffPolicy, resolve_policy

__all__ = [
    "AlignedPair",
    "AlignmentOutput",
    "ArgDiffEntry",
    "COMPARISON_SCHEMA_VERSION",
    "ChangeRecord",
    "ChangeType",
    "ComparisonFinding",
    "ComparisonResult",
    "ComparisonVerdict",
    "DIFF_SCHEMA_VERSION",
    "DiffClassification",
    "DiffFinding",
    "DiffPolicy",
    "DiffResult",
    "GroupSummary",
    "MetricDelta",
    "MetricDeltas",
    "MetricShift",
    "MetricStats",
    "RunDescriptor",
    "StepAlignment",
    "StepDescriptor",
    "ToolCountDelta",
    "ToolFrequencyStats",
    "align_steps",
    "argument_similarity",
    "compare",
    "compute_cohens_d",
    "compute_metric_stats",
    "diff",
    "jensen_shannon_divergence",
    "permutation_test_means",
    "resolve_policy",
]
