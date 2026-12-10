"""Core single-run behavioral diff engine and policy evaluator."""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

from agentprobe.cassette.fingerprint import FingerprintNormalizer
from agentprobe.cassette.models import Cassette
from agentprobe.client import AgentProbeClient
from agentprobe.diff.align import align_steps
from agentprobe.diff.models import (
    ArgDiffEntry,
    ChangeRecord,
    ChangeType,
    DiffClassification,
    DiffFinding,
    DiffResult,
    MetricDelta,
    MetricDeltas,
    StepAlignment,
    StepDescriptor,
    ToolCountDelta,
)
from agentprobe.diff.normalize import NormalizedRun, build_normalizer, normalize_input
from agentprobe.diff.policy import DiffPolicy, parse_ordering_constraint, resolve_policy
from agentprobe.expect.expectation import compute_lexical_similarity
from agentprobe.replay.result import ReplayResult
from agentprobe.replay.trace import Trace


def _deep_json_diff(old: Any, new: Any, path: str = "$") -> list[ArgDiffEntry]:
    """Compute structural path-level differences between two JSON-like structures."""
    entries: list[ArgDiffEntry] = []
    if old == new:
        return entries

    if isinstance(old, dict) and isinstance(new, dict):
        all_keys = sorted(set(old.keys()) | set(new.keys()), key=str)
        for key in all_keys:
            sub_path = f"{path}.{key}"
            if key not in old:
                entries.append(
                    ArgDiffEntry(
                        path=sub_path, old_value=None, new_value=new[key], change_kind="added"
                    )
                )
            elif key not in new:
                entries.append(
                    ArgDiffEntry(
                        path=sub_path, old_value=old[key], new_value=None, change_kind="removed"
                    )
                )
            else:
                entries.extend(_deep_json_diff(old[key], new[key], sub_path))
        return entries

    if isinstance(old, list) and isinstance(new, list):
        max_len = max(len(old), len(new))
        for i in range(max_len):
            sub_path = f"{path}[{i}]"
            if i >= len(old):
                entries.append(
                    ArgDiffEntry(
                        path=sub_path, old_value=None, new_value=new[i], change_kind="added"
                    )
                )
            elif i >= len(new):
                entries.append(
                    ArgDiffEntry(
                        path=sub_path, old_value=old[i], new_value=None, change_kind="removed"
                    )
                )
            else:
                entries.extend(_deep_json_diff(old[i], new[i], sub_path))
        return entries

    entries.append(ArgDiffEntry(path=path, old_value=old, new_value=new, change_kind="modified"))
    return entries


def _compute_word_diff(old_text: str, new_text: str) -> str:
    """Compute a readable unified diff at word-token granularity wrapped cleanly."""
    old_words = re.findall(r"\S+\s*", old_text)
    new_words = re.findall(r"\S+\s*", new_text)
    old_lines = [w.strip() for w in old_words]
    new_lines = [w.strip() for w in new_words]
    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile="baseline_output",
            tofile="candidate_output",
            n=3,
            lineterm="",
        )
    )
    return "\n".join(diff_lines)


def _metric_delta(name: str, baseline: float, candidate: float) -> MetricDelta:
    abs_d = round(candidate - baseline, 6)
    if abs(baseline) > 1e-12:
        pct: float | None = round(((candidate - baseline) / baseline) * 100.0, 2)
    elif abs(candidate) <= 1e-12:
        pct = 0.0
    else:
        pct = None
    return MetricDelta(
        name=name,
        baseline=round(baseline, 6),
        candidate=round(candidate, 6),
        abs_delta=abs_d,
        pct_delta=pct,
    )


def _compute_metric_deltas(run_a: NormalizedRun, run_b: NormalizedRun) -> MetricDeltas:
    tools_a = [s for s in run_a.steps if s.kind == "tool"]
    tools_b = [s for s in run_b.steps if s.kind == "tool"]
    llms_a = [s for s in run_a.steps if s.kind == "llm"]
    llms_b = [s for s in run_b.steps if s.kind == "llm"]

    counts_a: dict[str, int] = {}
    for s in tools_a:
        counts_a[s.name] = counts_a.get(s.name, 0) + 1
    counts_b: dict[str, int] = {}
    for s in tools_b:
        counts_b[s.name] = counts_b.get(s.name, 0) + 1

    per_tool: list[ToolCountDelta] = []
    for t_name in sorted(set(counts_a.keys()) | set(counts_b.keys())):
        ca = counts_a.get(t_name, 0)
        cb = counts_b.get(t_name, 0)
        per_tool.append(
            ToolCountDelta(tool_name=t_name, baseline_count=ca, candidate_count=cb, delta=cb - ca)
        )

    return MetricDeltas(
        steps=_metric_delta("steps", float(len(run_a.steps)), float(len(run_b.steps))),
        llm_calls=_metric_delta("llm_calls", float(len(llms_a)), float(len(llms_b))),
        tool_calls=_metric_delta("tool_calls", float(len(tools_a)), float(len(tools_b))),
        tokens=_metric_delta(
            "tokens",
            float(run_a.descriptor.total_tokens),
            float(run_b.descriptor.total_tokens),
        ),
        cost=_metric_delta(
            "cost",
            float(run_a.descriptor.total_cost),
            float(run_b.descriptor.total_cost),
        ),
        duration_ms=_metric_delta(
            "duration_ms",
            float(run_a.descriptor.duration_ms),
            float(run_b.descriptor.duration_ms),
        ),
        per_tool_counts=per_tool,
    )


def _compare_paired_steps(
    sa: StepDescriptor, sb: StepDescriptor
) -> tuple[list[ChangeRecord], bool]:
    """Compare two aligned steps (same kind & name) and emit typed ChangeRecords."""
    step_changes: list[ChangeRecord] = []

    # 1. Error changes
    if (sa.error or None) != (sb.error or None) or (sa.error_type or None) != (
        sb.error_type or None
    ):
        if sa.error is None and sb.error is not None:
            summary = f"{sa.kind} '{sa.name}' introduced new error: {sb.error}"
            err_kind = "new_error"
        elif sa.error is not None and sb.error is None:
            summary = f"{sa.kind} '{sa.name}' fixed previous error: {sa.error}"
            err_kind = "fixed_error"
        else:
            summary = f"{sa.kind} '{sa.name}' error changed from {sa.error!r} to {sb.error!r}"
            err_kind = "error_modified"
        step_changes.append(
            ChangeRecord(
                change_type=ChangeType.ERROR_CHANGED,
                kind=sa.kind,
                name=sa.name,
                index_a=sa.index,
                index_b=sb.index,
                summary=summary,
                details={
                    "kind": err_kind,
                    "error_a": sa.error,
                    "error_b": sb.error,
                },
            )
        )

    # 2. LLM-specific changes
    if sa.kind == "llm":
        llm_diffs: list[str] = []
        if sa.model != sb.model:
            llm_diffs.append(f"model {sa.model!r} -> {sb.model!r}")
        if sa.prompt_message_count != sb.prompt_message_count:
            llm_diffs.append(f"messages {sa.prompt_message_count} -> {sb.prompt_message_count}")
        elif sa.last_prompt_message != sb.last_prompt_message:
            llm_diffs.append("last prompt message changed")
        if sa.tool_calls_requested != sb.tool_calls_requested:
            llm_diffs.append(
                f"requested tools {sa.tool_calls_requested} -> {sb.tool_calls_requested}"
            )
        elif sa.result != sb.result:
            llm_diffs.append("response changed")

        if llm_diffs:
            step_changes.append(
                ChangeRecord(
                    change_type=ChangeType.LLM_CHANGED,
                    kind="llm",
                    name=sa.name,
                    index_a=sa.index,
                    index_b=sb.index,
                    summary=f"LLM '{sa.name}' changed: " + "; ".join(llm_diffs),
                    details={
                        "model_a": sa.model,
                        "model_b": sb.model,
                        "prompt_message_count_a": sa.prompt_message_count,
                        "prompt_message_count_b": sb.prompt_message_count,
                        "last_prompt_a": sa.last_prompt_message,
                        "last_prompt_b": sb.last_prompt_message,
                        "tool_calls_a": sa.tool_calls_requested,
                        "tool_calls_b": sb.tool_calls_requested,
                    },
                )
            )
    else:
        # 3. Tool/Capture Args changed
        if sa.fingerprint != sb.fingerprint and sa.args != sb.args:
            arg_diffs = _deep_json_diff(sa.args, sb.args)
            if arg_diffs:
                paths_preview = ", ".join(d.path for d in arg_diffs[:3])
                step_changes.append(
                    ChangeRecord(
                        change_type=ChangeType.ARGS_CHANGED,
                        kind=sa.kind,
                        name=sa.name,
                        index_a=sa.index,
                        index_b=sb.index,
                        summary=f"{sa.kind} '{sa.name}' arguments changed at {paths_preview}",
                        arg_diffs=arg_diffs,
                    )
                )

        # 4. Tool/Capture Result changed
        if sa.result != sb.result:
            step_changes.append(
                ChangeRecord(
                    change_type=ChangeType.RESULT_CHANGED,
                    kind=sa.kind,
                    name=sa.name,
                    index_a=sa.index,
                    index_b=sb.index,
                    summary=f"{sa.kind} '{sa.name}' result changed",
                    details={"result_a": sa.result, "result_b": sb.result},
                )
            )

    return step_changes, len(step_changes) > 0


def _evaluate_policy(
    run_a: NormalizedRun,
    run_b: NormalizedRun,
    changes: list[ChangeRecord],
    deltas: MetricDeltas,
    policy: DiffPolicy,
) -> tuple[DiffClassification, list[DiffFinding]]:
    findings: list[DiffFinding] = []

    # 1. Ordering constraints (e.g. "get_order_status before send_email")
    tools_b = [s for s in run_b.steps if s.kind == "tool"]
    for spec in policy.ordering_constraints:
        prereq, target = parse_ordering_constraint(spec)
        target_steps = [s for s in tools_b if s.name == target]
        prereq_steps = [s for s in tools_b if s.name == prereq]
        if target_steps:
            first_target = target_steps[0]
            if not prereq_steps:
                findings.append(
                    DiffFinding(
                        severity="regression",
                        rule="ordering_constraint",
                        message=(
                            f"Constraint '{spec}' violated: '{target}' ran at B#{first_target.index} "
                            f"without prerequisite '{prereq}'."
                        ),
                        step_index_b=first_target.index,
                    )
                )
            elif first_target.index < prereq_steps[0].index:
                findings.append(
                    DiffFinding(
                        severity="regression",
                        rule="ordering_constraint",
                        message=(
                            f"Constraint '{spec}' violated: '{target}' ran at B#{first_target.index} "
                            f"BEFORE prerequisite '{prereq}' at B#{prereq_steps[0].index}."
                        ),
                        step_index_b=first_target.index,
                    )
                )

    # 2. Forbidden tools
    forbidden_set = set(policy.forbidden_tools)
    for s in tools_b:
        if s.name in forbidden_set:
            findings.append(
                DiffFinding(
                    severity="regression",
                    rule="forbidden_tool",
                    message=f"Forbidden tool '{s.name}' executed at B#{s.index}.",
                    step_index_b=s.index,
                )
            )

    # 3. Structural & behavioral changes
    allowed_new = set(policy.allowed_new_tools)
    for ch in changes:
        if ch.change_type == ChangeType.ERROR_CHANGED:
            err_kind = ch.details.get("kind")
            if err_kind == "new_error" and policy.fail_on_new_error:
                findings.append(
                    DiffFinding(
                        severity="regression",
                        rule="new_error",
                        message=ch.summary,
                        step_index_a=ch.index_a,
                        step_index_b=ch.index_b,
                    )
                )
            else:
                findings.append(
                    DiffFinding(
                        severity="info" if err_kind == "fixed_error" else "warning",
                        rule="error_changed",
                        message=ch.summary,
                        step_index_a=ch.index_a,
                        step_index_b=ch.index_b,
                    )
                )
        elif ch.change_type == ChangeType.ADDED:
            if ch.kind == "tool" and ch.name in allowed_new:
                findings.append(
                    DiffFinding(
                        severity="info",
                        rule="allowed_new_tool",
                        message=f"Allowed new tool '{ch.name}' added at B#{ch.index_b}.",
                        step_index_b=ch.index_b,
                    )
                )
            elif ch.kind == "tool" and policy.name == "strict":
                findings.append(
                    DiffFinding(
                        severity="regression",
                        rule="step_added",
                        message=ch.summary,
                        step_index_b=ch.index_b,
                    )
                )
            else:
                findings.append(
                    DiffFinding(
                        severity="warning",
                        rule="step_added",
                        message=ch.summary,
                        step_index_b=ch.index_b,
                    )
                )
        elif ch.change_type == ChangeType.REMOVED:
            findings.append(
                DiffFinding(
                    severity="regression" if policy.name == "strict" else "warning",
                    rule="step_removed",
                    message=ch.summary,
                    step_index_a=ch.index_a,
                )
            )
        elif ch.change_type == ChangeType.REORDERED:
            findings.append(
                DiffFinding(
                    severity="regression" if policy.fail_on_reorder else "warning",
                    rule="step_reordered",
                    message=ch.summary,
                    step_index_a=ch.index_a,
                    step_index_b=ch.index_b,
                )
            )
        elif ch.change_type == ChangeType.ARGS_CHANGED:
            findings.append(
                DiffFinding(
                    severity="regression" if policy.fail_on_tool_args_change else "warning",
                    rule="args_changed",
                    message=ch.summary,
                    step_index_a=ch.index_a,
                    step_index_b=ch.index_b,
                )
            )
        elif ch.change_type == ChangeType.RESULT_CHANGED:
            findings.append(
                DiffFinding(
                    severity="regression" if policy.fail_on_tool_result_change else "warning",
                    rule="result_changed",
                    message=ch.summary,
                    step_index_a=ch.index_a,
                    step_index_b=ch.index_b,
                )
            )
        elif ch.change_type == ChangeType.LLM_CHANGED:
            # In default/lenient policy, LLM prompt/wording shifts are informational/warning unless tools/output regress
            sev: str = "regression" if policy.name == "strict" else "warning"
            findings.append(
                DiffFinding(
                    severity=sev,  # type: ignore[arg-type]
                    rule="llm_changed",
                    message=ch.summary,
                    step_index_a=ch.index_a,
                    step_index_b=ch.index_b,
                )
            )
        elif ch.change_type == ChangeType.OUTPUT_CHANGED:
            sim = ch.similarity if ch.similarity is not None else 0.0
            if policy.output_change_is_regression and sim < policy.similarity_threshold:
                findings.append(
                    DiffFinding(
                        severity="regression",
                        rule="output_similarity",
                        message=(
                            f"Final output lexical similarity {sim:.3f} is below policy "
                            f"threshold {policy.similarity_threshold:.3f}."
                        ),
                    )
                )
            elif policy.output_change_is_regression:
                findings.append(
                    DiffFinding(
                        severity="warning",
                        rule="output_changed",
                        message=f"Final output changed (lexical similarity {sim:.3f} >= {policy.similarity_threshold:.3f}).",
                    )
                )
            else:
                findings.append(
                    DiffFinding(
                        severity="info",
                        rule="output_ignored",
                        message=f"Final output changed (similarity {sim:.3f}; ignored by policy).",
                    )
                )

    # 4. Metric tolerance checks
    def _check_tolerance(
        delta: MetricDelta, tolerance_pct: float, rule_name: str, as_regression: bool
    ) -> None:
        if delta.pct_delta is None or delta.abs_delta <= 0:
            return
        if delta.pct_delta > tolerance_pct:
            findings.append(
                DiffFinding(
                    severity="regression" if as_regression else "warning",
                    rule=rule_name,
                    message=(
                        f"{delta.name} increased by +{delta.pct_delta:.1f}% "
                        f"({delta.baseline} -> {delta.candidate}), exceeding tolerance {tolerance_pct:.1f}%."
                    ),
                )
            )
        elif delta.pct_delta > 0:
            findings.append(
                DiffFinding(
                    severity="info",
                    rule=f"{rule_name}_within_tolerance",
                    message=(
                        f"{delta.name} changed by +{delta.pct_delta:.1f}% within tolerance "
                        f"({tolerance_pct:.1f}%)."
                    ),
                )
            )

    strict_metrics = policy.name == "strict"
    _check_tolerance(
        deltas.tokens,
        policy.token_tolerance_pct,
        "token_budget",
        as_regression=True if policy.name != "lenient" else False,
    )
    _check_tolerance(
        deltas.cost,
        policy.cost_tolerance_pct,
        "cost_budget",
        as_regression=True if policy.name != "lenient" else False,
    )
    _check_tolerance(
        deltas.duration_ms,
        policy.latency_tolerance_pct,
        "latency_budget",
        as_regression=strict_metrics,
    )

    # 5. Final verdict resolution
    if any(f.severity == "regression" for f in findings):
        return DiffClassification.REGRESSION, findings
    if any(f.severity == "warning" for f in findings):
        return DiffClassification.CHANGED, findings
    if findings or changes:
        return DiffClassification.BENIGN, findings

    # Check if runs are strictly identical (including duration/cost metrics)
    if (
        deltas.steps.abs_delta == 0
        and deltas.tokens.abs_delta == 0
        and abs(deltas.cost.abs_delta) <= 1e-9
        and abs(deltas.duration_ms.abs_delta) <= 1e-6
    ):
        return DiffClassification.IDENTICAL, findings
    return DiffClassification.BENIGN, findings


def diff(
    baseline: Trace | ReplayResult | Cassette | str | Path,
    candidate: Trace | ReplayResult | Cassette | str | Path,
    policy: DiffPolicy | str | dict[str, Any] | None = None,
    *,
    client: AgentProbeClient | None = None,
    normalizer: FingerprintNormalizer | None = None,
) -> DiffResult:
    """Compute a structured behavioral and metric diff between two agent runs."""
    pol = resolve_policy(policy)
    norm = normalizer or build_normalizer(
        ignore_keys=pol.ignore_keys,
        regex_masks=pol.regex_masks,
    )

    run_a = normalize_input(baseline, normalizer=norm, client=client)
    run_b = normalize_input(candidate, normalizer=norm, client=client)

    aligned_out = align_steps(run_a.steps, run_b.steps)
    reordered_a_to_b = dict(aligned_out.reordered_pairs)
    reordered_b_to_a = {b: a for a, b in aligned_out.reordered_pairs}

    alignment_rows: list[StepAlignment] = []
    changes: list[ChangeRecord] = []

    for pair in aligned_out.pairs:
        idx_a, idx_b = pair.index_a, pair.index_b
        if idx_a is not None and idx_b is not None:
            sa = run_a.steps[idx_a]
            sb = run_b.steps[idx_b]
            step_changes, modified = _compare_paired_steps(sa, sb)
            changes.extend(step_changes)
            alignment_rows.append(
                StepAlignment(
                    marker="~" if modified else "=",
                    index_a=idx_a,
                    index_b=idx_b,
                    step_a=sa,
                    step_b=sb,
                    note="; ".join(c.summary for c in step_changes) if modified else "",
                )
            )
        elif idx_a is not None and idx_b is None:
            sa = run_a.steps[idx_a]
            if idx_a in reordered_a_to_b:
                target_b = reordered_a_to_b[idx_a]
                alignment_rows.append(
                    StepAlignment(
                        marker="↕",
                        index_a=idx_a,
                        index_b=None,
                        step_a=sa,
                        step_b=None,
                        note=f"moved to B#{target_b}",
                    )
                )
            else:
                changes.append(
                    ChangeRecord(
                        change_type=ChangeType.REMOVED,
                        kind=sa.kind,
                        name=sa.name,
                        index_a=idx_a,
                        index_b=None,
                        summary=f"Removed {sa.kind} '{sa.name}' from A#{idx_a}",
                    )
                )
                alignment_rows.append(
                    StepAlignment(
                        marker="-",
                        index_a=idx_a,
                        index_b=None,
                        step_a=sa,
                        step_b=None,
                        note=f"removed {sa.kind} '{sa.name}'",
                    )
                )
        elif idx_b is not None and idx_a is None:
            sb = run_b.steps[idx_b]
            if idx_b in reordered_b_to_a:
                orig_a = reordered_b_to_a[idx_b]
                alignment_rows.append(
                    StepAlignment(
                        marker="↕",
                        index_a=None,
                        index_b=idx_b,
                        step_a=None,
                        step_b=sb,
                        note=f"moved from A#{orig_a}",
                    )
                )
            else:
                changes.append(
                    ChangeRecord(
                        change_type=ChangeType.ADDED,
                        kind=sb.kind,
                        name=sb.name,
                        index_a=None,
                        index_b=idx_b,
                        summary=f"Added {sb.kind} '{sb.name}' at B#{idx_b}",
                    )
                )
                alignment_rows.append(
                    StepAlignment(
                        marker="+",
                        index_a=None,
                        index_b=idx_b,
                        step_a=None,
                        step_b=sb,
                        note=f"added {sb.kind} '{sb.name}'",
                    )
                )

    # Emit paired REORDERED ChangeRecords (plus any arg/result diffs on reordered steps)
    for idx_a, idx_b in aligned_out.reordered_pairs:
        sa = run_a.steps[idx_a]
        sb = run_b.steps[idx_b]
        changes.append(
            ChangeRecord(
                change_type=ChangeType.REORDERED,
                kind=sa.kind,
                name=sa.name,
                index_a=idx_a,
                index_b=idx_b,
                summary=f"Reordered {sa.kind} '{sa.name}': moved from A#{idx_a} to B#{idx_b}",
                details={"recorded_index": idx_a, "actual_index": idx_b},
            )
        )
        sub_changes, _ = _compare_paired_steps(sa, sb)
        changes.extend(sub_changes)

    # Check final output difference
    out_a = run_a.descriptor.final_output
    out_b = run_b.descriptor.final_output
    if out_a != out_b:
        str_a = "" if out_a is None else str(out_a)
        str_b = "" if out_b is None else str(out_b)
        sim = round(compute_lexical_similarity(str_b, str_a), 4)
        w_diff = _compute_word_diff(str_a, str_b)
        changes.append(
            ChangeRecord(
                change_type=ChangeType.OUTPUT_CHANGED,
                kind="output",
                name="final_output",
                index_a=None,
                index_b=None,
                summary=f"Final output changed (lexical similarity={sim:.3f})",
                similarity=sim,
                unified_diff=w_diff,
                details={"baseline_output": out_a, "candidate_output": out_b},
            )
        )

    deltas = _compute_metric_deltas(run_a, run_b)
    classification, findings = _evaluate_policy(run_a, run_b, changes, deltas, pol)

    by_type: dict[str, int] = {}
    for ch in changes:
        by_type[ch.change_type.value] = by_type.get(ch.change_type.value, 0) + 1

    summary: dict[str, Any] = {
        "classification": classification.value,
        "total_changes": len(changes),
        "change_counts": by_type,
        "regression_findings": sum(1 for f in findings if f.severity == "regression"),
        "warning_findings": sum(1 for f in findings if f.severity == "warning"),
        "token_delta": deltas.tokens.abs_delta,
        "cost_delta": deltas.cost.abs_delta,
        "duration_delta_ms": deltas.duration_ms.abs_delta,
    }

    return DiffResult(
        run_a=run_a.descriptor,
        run_b=run_b.descriptor,
        alignment=alignment_rows,
        changes=changes,
        metric_deltas=deltas,
        classification=classification,
        findings=findings,
        policy=pol.to_dict(),
        summary=summary,
        alignment_algorithm=aligned_out.algorithm,
    )
