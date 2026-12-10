"""Terminal text (TTY-colored) and GitHub-flavored Markdown renderers for DiffResult and ComparisonResult."""

from __future__ import annotations

import json
import sys
from typing import Any

from agentprobe.diff.models import (
    ChangeType,
    ComparisonResult,
    ComparisonVerdict,
    DiffClassification,
    DiffResult,
    MetricDelta,
)

MAX_MARKDOWN_CHARS = 60_000


class _Ansi:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def green(self, text: str) -> str:
        return self.wrap("92", text)

    def red(self, text: str) -> str:
        return self.wrap("91", text)

    def yellow(self, text: str) -> str:
        return self.wrap("93", text)

    def cyan(self, text: str) -> str:
        return self.wrap("96", text)

    def bold(self, text: str) -> str:
        return self.wrap("1", text)

    def dim(self, text: str) -> str:
        return self.wrap("2", text)


def _format_cell(idx: int | None, kind: str | None, name: str | None, summary: str | None) -> str:
    if idx is None or name is None:
        return "-"
    k = (kind or "").upper()[:4]
    base = f"#{idx} [{k}] {name}"
    if summary and summary != "-":
        base = f"{base} ({summary})"
    return base[:36] + "..." if len(base) > 39 else base


def _fmt_delta(delta: MetricDelta, unit: str = "") -> str:
    pct = f" ({delta.pct_delta:+.1f}%)" if delta.pct_delta is not None else ""
    if delta.name == "cost":
        return f"${delta.baseline:.6f} -> ${delta.candidate:.6f} ({delta.abs_delta:+.6f}{pct})"
    if delta.name == "duration_ms":
        return f"{delta.baseline:.1f}ms -> {delta.candidate:.1f}ms ({delta.abs_delta:+.1f}ms{pct})"
    return f"{int(delta.baseline)}{unit} -> {int(delta.candidate)}{unit} ({int(delta.abs_delta):+d}{pct})"


def render_diff_text(result: DiffResult, color: bool | None = None) -> str:
    """Render a DiffResult as a structured terminal report (ANSI colors only when TTY or forced)."""
    use_color = sys.stdout.isatty() if color is None else color
    c = _Ansi(use_color)

    cls = result.classification
    verdict_badge = f"[{cls.value}]"
    if cls == DiffClassification.IDENTICAL:
        verdict_styled = c.green(c.bold(verdict_badge))
    elif cls == DiffClassification.BENIGN:
        verdict_styled = c.cyan(c.bold(verdict_badge))
    elif cls == DiffClassification.CHANGED:
        verdict_styled = c.yellow(c.bold(verdict_badge))
    else:
        verdict_styled = c.red(c.bold(verdict_badge))

    a_label = result.run_a.name or result.run_a.agent_name or result.run_a.run_id or "baseline"
    b_label = result.run_b.name or result.run_b.agent_name or result.run_b.run_id or "candidate"

    lines: list[str] = [
        "=" * 94,
        f" AgentProbe Behavior Diff {verdict_styled}  {a_label} vs {b_label}  (policy: {result.policy.get('name', 'default')})",
        "=" * 94,
        "",
        c.bold("Aligned Execution Steps:"),
        f"  {'Mk':<2}  {'Baseline (A)':<40}  {'Candidate (B)':<40}",
        "  " + "-" * 86,
    ]

    if not result.alignment:
        lines.append("  (both traces have 0 steps)")
    else:
        for row in result.alignment:
            left = (
                _format_cell(row.index_a, row.step_a.kind, row.step_a.name, row.step_a.args_summary)
                if row.step_a is not None
                else "-"
            )
            right = (
                _format_cell(row.index_b, row.step_b.kind, row.step_b.name, row.step_b.args_summary)
                if row.step_b is not None
                else "-"
            )
            mk = row.marker
            if mk == "+":
                mk_str = c.green("+ ")
            elif mk == "-":
                mk_str = c.red("- ")
            elif mk == "↕":
                mk_str = c.yellow("↕ ")
            elif mk == "~":
                mk_str = c.yellow("~ ")
            else:
                mk_str = c.dim("= ")
            lines.append(f"  {mk_str}  {left:<40}  {right:<40}")

    d = result.metric_deltas
    lines.extend(
        [
            "",
            c.bold("Metric Deltas:"),
            f"  Steps:       {_fmt_delta(d.steps)}",
            f"  LLM Calls:   {_fmt_delta(d.llm_calls)}",
            f"  Tool Calls:  {_fmt_delta(d.tool_calls)}",
            f"  Tokens:      {_fmt_delta(d.tokens)}",
            f"  Cost:        {_fmt_delta(d.cost)}",
            f"  Duration:    {_fmt_delta(d.duration_ms)}",
        ]
    )

    if result.findings:
        lines.extend(["", c.bold("Policy Findings:")])
        for f in result.findings:
            tag = f"[{f.severity.upper()}:{f.rule}]"
            if f.severity == "regression":
                tag = c.red(tag)
            elif f.severity == "warning":
                tag = c.yellow(tag)
            else:
                tag = c.dim(tag)
            lines.append(f"  • {tag} {f.message}")

    arg_changes = [ch for ch in result.changes if ch.arg_diffs]
    if arg_changes:
        lines.extend(["", c.bold("Argument Diffs:")])
        for ch in arg_changes:
            lines.append(f"  Step A#{ch.index_a} -> B#{ch.index_b} [{ch.kind} '{ch.name}']:")
            for ad in ch.arg_diffs:
                lines.append(
                    f"    {ad.path} ({ad.change_kind}): {json.dumps(ad.old_value, default=str)} -> {json.dumps(ad.new_value, default=str)}"
                )

    out_changes = [ch for ch in result.changes if ch.change_type == ChangeType.OUTPUT_CHANGED]
    if out_changes:
        lines.extend(["", c.bold("Final Output Diff:")])
        for oc in out_changes:
            lines.append(f"  {oc.summary}")
            if oc.unified_diff:
                for dl in oc.unified_diff.splitlines()[:25]:
                    lines.append(f"    {dl}")

    lines.append("=" * 94)
    return "\n".join(lines)


def render_diff_markdown(result: DiffResult, max_chars: int = MAX_MARKDOWN_CHARS) -> str:
    """Render a DiffResult as GitHub PR comment Markdown (kept strictly under max_chars)."""
    cls = result.classification
    badge_icon = {
        DiffClassification.IDENTICAL: "✅ **IDENTICAL**",
        DiffClassification.BENIGN: "🟦 **BENIGN**",
        DiffClassification.CHANGED: "🟨 **CHANGED**",
        DiffClassification.REGRESSION: "🚨 **REGRESSION**",
    }[cls]

    a_label = result.run_a.name or result.run_a.agent_name or result.run_a.run_id or "baseline"
    b_label = result.run_b.name or result.run_b.agent_name or result.run_b.run_id or "candidate"

    parts: list[str] = [
        f"## AgentProbe Behavior Diff: {badge_icon}",
        "",
        f"- **Baseline:** `{a_label}` | **Candidate:** `{b_label}` | **Policy:** `{result.policy.get('name', 'default')}`",
        "",
    ]

    if result.findings:
        parts.append("### Findings")
        parts.append("")
        for f in result.findings:
            icon = "🚨" if f.severity == "regression" else ("⚠️" if f.severity == "warning" else "ℹ️")
            parts.append(f"- {icon} **`{f.rule}`**: {f.message}")
        parts.append("")

    d = result.metric_deltas
    parts.extend(
        [
            "### Metric Deltas",
            "",
            "| Metric | Baseline (A) | Candidate (B) | Delta |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for m in (d.steps, d.llm_calls, d.tool_calls, d.tokens, d.cost, d.duration_ms):
        pct_s = f" ({m.pct_delta:+.1f}%)" if m.pct_delta is not None else ""
        if m.name == "cost":
            parts.append(
                f"| cost | ${m.baseline:.6f} | ${m.candidate:.6f} | {m.abs_delta:+.6f}{pct_s} |"
            )
        elif m.name == "duration_ms":
            parts.append(
                f"| duration_ms | {m.baseline:.1f}ms | {m.candidate:.1f}ms | {m.abs_delta:+.1f}ms{pct_s} |"
            )
        else:
            parts.append(
                f"| {m.name} | {int(m.baseline)} | {int(m.candidate)} | {int(m.abs_delta):+d}{pct_s} |"
            )
    parts.append("")

    parts.extend(
        [
            "<details>",
            f"<summary>Step Alignment ({len(result.alignment)} rows, algorithm: {result.alignment_algorithm})</summary>",
            "",
            "| Marker | Baseline (A) | Candidate (B) | Note |",
            "| :---: | --- | --- | --- |",
        ]
    )
    for row in result.alignment:
        left = (
            _format_cell(row.index_a, row.step_a.kind, row.step_a.name, row.step_a.args_summary)
            if row.step_a is not None
            else "-"
        )
        right = (
            _format_cell(row.index_b, row.step_b.kind, row.step_b.name, row.step_b.args_summary)
            if row.step_b is not None
            else "-"
        )
        note_clean = row.note.replace("|", "\\|")
        parts.append(f"| `{row.marker}` | `{left}` | `{right}` | {note_clean} |")
    parts.extend(["", "</details>", ""])

    arg_changes = [ch for ch in result.changes if ch.arg_diffs]
    if arg_changes:
        parts.extend(["<details>", "<summary>Argument Diffs</summary>", "", "```json"])
        payload: list[dict[str, Any]] = [
            {
                "step_a": ch.index_a,
                "step_b": ch.index_b,
                "name": ch.name,
                "diffs": [ad.model_dump() for ad in ch.arg_diffs],
            }
            for ch in arg_changes
        ]
        parts.append(json.dumps(payload, indent=2, default=str))
        parts.extend(["```", "", "</details>", ""])

    rendered = "\n".join(parts)
    if len(rendered) > max_chars:
        notice = "\n\n> *[Truncated to stay under 60,000 character GitHub comment limit]*\n"
        cutoff = max(0, max_chars - len(notice))
        rendered = rendered[:cutoff] + notice
    return rendered


# --- Multi-run Comparison Renderers ---


def render_comparison_text(result: ComparisonResult, color: bool | None = None) -> str:
    """Render a multi-run ComparisonResult cleanly for terminal display."""
    use_color = sys.stdout.isatty() if color is None else color
    c = _Ansi(use_color)

    v = result.verdict
    badge = f"[{v.value}]"
    if v == ComparisonVerdict.NO_SIGNIFICANT_CHANGE:
        styled = c.green(c.bold(badge))
    elif v == ComparisonVerdict.INSUFFICIENT_DATA:
        styled = c.yellow(c.bold(badge))
    elif v == ComparisonVerdict.SIGNIFICANT_CHANGE:
        styled = c.yellow(c.bold(badge))
    else:
        styled = c.red(c.bold(badge))

    lines: list[str] = [
        "=" * 94,
        f" AgentProbe Multi-Run Comparison {styled}  "
        f"{result.group_a.label} (N={result.group_a.run_count}) vs "
        f"{result.group_b.label} (N={result.group_b.run_count})",
        "=" * 94,
        f"  Success Rate:  {result.group_a.success_rate:.1%} -> {result.group_b.success_rate:.1%}",
        f"  Transition JS Divergence: {result.transition_js_divergence:.4f} bits",
        "",
        c.bold("Metric Distributions & Shifts:"),
        f"  {'Metric':<12}  {'A mean (p95)':<22}  {'B mean (p95)':<22}  {'Delta':<12}  {'p-val':>7}  {'d':>6}  {'Sig'}",
        "  " + "-" * 88,
    ]

    for ms in result.metric_shifts:
        p_str = f"{ms.p_value:.4f}" if ms.p_value is not None else "n/a"
        d_str = f"{ms.effect_size_d:+.2f}" if ms.effect_size_d is not None else "n/a"
        sig_str = "YES" if ms.significant else "no"
        if ms.metric == "cost":
            a_col = f"${ms.group_a.mean:.4f} (${ms.group_a.p95:.4f})"
            b_col = f"${ms.group_b.mean:.4f} (${ms.group_b.p95:.4f})"
            delta_s = f"{ms.abs_diff:+.4f}"
        else:
            a_col = f"{ms.group_a.mean:.2f} ({ms.group_a.p95:.2f})"
            b_col = f"{ms.group_b.mean:.2f} ({ms.group_b.p95:.2f})"
            delta_s = f"{ms.abs_diff:+.2f}"
        lines.append(
            f"  {ms.metric:<12}  {a_col:<22}  {b_col:<22}  {delta_s:<12}  {p_str:>7}  {d_str:>6}  {sig_str}"
        )

    if result.tool_shifts:
        lines.extend(
            [
                "",
                c.bold("Per-Tool Rate Shifts (fraction of runs invoking tool):"),
                f"  {'Tool':<24}  {'A rate':>8}  {'B rate':>8}  {'Diff':>8}  {'p-val':>7}  {'Sig'}",
            ]
        )
        for ts in result.tool_shifts:
            p_str = f"{ts.p_value:.4f}" if ts.p_value is not None else "n/a"
            sig_str = "YES" if ts.significant else "no"
            lines.append(
                f"  {ts.tool_name:<24}  {ts.run_rate_a:>7.1%}  {ts.run_rate_b:>7.1%}  "
                f"{ts.rate_diff:>+7.1%}  {p_str:>7}  {sig_str}"
            )

    if result.findings:
        lines.extend(["", c.bold("Findings:")])
        for f in result.findings:
            tag = f"[{f.severity.upper()}:{f.rule}]"
            lines.append(f"  • {tag} {f.message}")

    lines.extend(["", c.dim("Statistical Assumptions & Limits:")])
    for lim in result.limits:
        lines.append(f"  - {lim}")
    lines.append("=" * 94)
    return "\n".join(lines)


def render_comparison_markdown(
    result: ComparisonResult, max_chars: int = MAX_MARKDOWN_CHARS
) -> str:
    """Render a multi-run ComparisonResult as GitHub-flavored Markdown."""
    v = result.verdict
    badge = {
        ComparisonVerdict.NO_SIGNIFICANT_CHANGE: "✅ **NO SIGNIFICANT CHANGE**",
        ComparisonVerdict.INSUFFICIENT_DATA: "⚠️ **INSUFFICIENT DATA**",
        ComparisonVerdict.SIGNIFICANT_CHANGE: "🟨 **SIGNIFICANT CHANGE**",
        ComparisonVerdict.REGRESSION: "🚨 **REGRESSION**",
    }[v]

    parts: list[str] = [
        f"## AgentProbe Multi-Run Comparison: {badge}",
        "",
        f"- **Baseline Cohort:** `{result.group_a.label}` (N={result.group_a.run_count}, success={result.group_a.success_rate:.1%})",
        f"- **Candidate Cohort:** `{result.group_b.label}` (N={result.group_b.run_count}, success={result.group_b.success_rate:.1%})",
        f"- **Tool Transition Jensen-Shannon Divergence:** `{result.transition_js_divergence:.4f}`",
        "",
        "### Metric Shifts",
        "",
        "| Metric | Baseline Mean (p95) | Candidate Mean (p95) | Diff | p-value | Cohen's d | Significant |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for ms in result.metric_shifts:
        p_s = f"{ms.p_value:.4f}" if ms.p_value is not None else "n/a"
        d_s = f"{ms.effect_size_d:+.2f}" if ms.effect_size_d is not None else "n/a"
        sig_s = "YES" if ms.significant else "no"
        parts.append(
            f"| {ms.metric} | {ms.group_a.mean:.4f} ({ms.group_a.p95:.4f}) | "
            f"{ms.group_b.mean:.4f} ({ms.group_b.p95:.4f}) | {ms.abs_diff:+.4f} | {p_s} | {d_s} | {sig_s} |"
        )

    if result.tool_shifts:
        parts.extend(
            [
                "",
                "### Tool Frequency Shifts",
                "",
                "| Tool | A Run Rate | B Run Rate | Diff | p-value | Significant |",
                "| --- | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for ts in result.tool_shifts:
            p_s = f"{ts.p_value:.4f}" if ts.p_value is not None else "n/a"
            parts.append(
                f"| `{ts.tool_name}` | {ts.run_rate_a:.1%} | {ts.run_rate_b:.1%} | "
                f"{ts.rate_diff:+.1%} | {p_s} | {'YES' if ts.significant else 'no'} |"
            )

    if result.findings:
        parts.extend(["", "### Findings", ""])
        for f in result.findings:
            parts.append(f"- **`{f.rule}`** ({f.severity}): {f.message}")

    parts.extend(["", "### Statistical Limits", ""])
    for lim in result.limits:
        parts.append(f"- {lim}")

    rendered = "\n".join(parts)
    if len(rendered) > max_chars:
        notice = "\n\n> *[Truncated to stay under 60,000 character limit]*\n"
        rendered = rendered[: max(0, max_chars - len(notice))] + notice
    return rendered
