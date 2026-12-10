"""Multi-run statistical behavioral comparison engine (pure Python stdlib)."""

from __future__ import annotations

import itertools
import math
import random
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentprobe.cassette.models import Cassette
from agentprobe.client import AgentProbeClient
from agentprobe.diff.models import (
    ComparisonFinding,
    ComparisonResult,
    ComparisonVerdict,
    GroupSummary,
    MetricShift,
    MetricStats,
    ToolFrequencyStats,
)
from agentprobe.diff.normalize import NormalizedRun, build_normalizer, normalize_input
from agentprobe.diff.policy import DiffPolicy, parse_ordering_constraint, resolve_policy
from agentprobe.expect.expectation import compute_lexical_similarity
from agentprobe.replay.result import ReplayResult
from agentprobe.replay.trace import Trace


def compute_metric_stats(values: Sequence[float]) -> MetricStats:
    """Compute distribution statistics (mean, median, p95, sample stdev) over numeric values."""
    n = len(values)
    if n == 0:
        return MetricStats(n=0, mean=0.0, median=0.0, p95=0.0, stdev=0.0)
    sorted_vals = sorted(float(v) for v in values)
    mean_val = sum(sorted_vals) / n
    median_val = float(statistics.median(sorted_vals))
    # Linear interpolation for 95th percentile
    pos = 0.95 * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        p95_val = sorted_vals[lo]
    else:
        frac = pos - lo
        p95_val = sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])
    stdev_val = float(statistics.stdev(sorted_vals)) if n >= 2 else 0.0
    return MetricStats(
        n=n,
        mean=round(mean_val, 6),
        median=round(median_val, 6),
        p95=round(p95_val, 6),
        stdev=round(stdev_val, 6),
    )


def compute_cohens_d(values_a: Sequence[float], values_b: Sequence[float]) -> float | None:
    """Compute pooled sample Cohen's d effect size `(mean_b - mean_a) / pooled_sd`.

    Returns None when within-group variance is zero and group means differ (to stay JSON-safe).
    """
    na, nb = len(values_a), len(values_b)
    if na < 2 or nb < 2:
        return None
    mean_a = sum(values_a) / na
    mean_b = sum(values_b) / nb
    var_a = statistics.variance(values_a)
    var_b = statistics.variance(values_b)
    pooled_var = (((na - 1) * var_a) + ((nb - 1) * var_b)) / (na + nb - 2)
    if pooled_var <= 1e-18:
        return 0.0 if abs(mean_b - mean_a) <= 1e-12 else None
    return round((mean_b - mean_a) / math.sqrt(pooled_var), 6)


def permutation_test_means(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    iterations: int = 2000,
    seed: int = 42,
) -> float:
    """Two-sided permutation test for difference in means (`|mean(B) - mean(A)|`).

    Uses exact combinatorics when `C(na + nb, na) <= iterations` for deterministic zero-variance
    p-values on small valid samples, and seeded Monte Carlo permutations otherwise.
    """
    na = len(values_a)
    nb = len(values_b)
    total = na + nb
    if na == 0 or nb == 0:
        return 1.0

    obs_diff = abs((sum(values_b) / nb) - (sum(values_a) / na))
    pooled = [float(x) for x in values_a] + [float(x) for x in values_b]
    if all(abs(x - pooled[0]) <= 1e-12 for x in pooled):
        return 1.0

    total_sum = sum(pooled)
    total_combos = math.comb(total, na)
    if total_combos <= iterations:
        ge_count = 0
        for idxs in itertools.combinations(range(total), na):
            sum_a = sum(pooled[i] for i in idxs)
            sum_b = total_sum - sum_a
            diff = abs((sum_b / nb) - (sum_a / na))
            if diff >= obs_diff - 1e-12:
                ge_count += 1
        return round(ge_count / total_combos, 6)

    rng = random.Random(seed)
    ge_count = 0
    indices = list(range(total))
    for _ in range(iterations):
        rng.shuffle(indices)
        sum_a = sum(pooled[idx] for idx in indices[:na])
        sum_b = total_sum - sum_a
        diff = abs((sum_b / nb) - (sum_a / na))
        if diff >= obs_diff - 1e-12:
            ge_count += 1
    return round((ge_count + 1) / (iterations + 1), 6)


def jensen_shannon_divergence(dist_p: dict[str, float], dist_q: dict[str, float]) -> float:
    """Compute base-2 Jensen-Shannon divergence in [0.0, 1.0] between two probability maps."""
    if not dist_p and not dist_q:
        return 0.0
    keys = set(dist_p.keys()) | set(dist_q.keys())
    sum_p = sum(dist_p.values()) or 1.0
    sum_q = sum(dist_q.values()) or 1.0

    kl_pm = 0.0
    kl_qm = 0.0
    for k in keys:
        pk = max(0.0, dist_p.get(k, 0.0) / sum_p)
        qk = max(0.0, dist_q.get(k, 0.0) / sum_q)
        mk = 0.5 * (pk + qk)
        if mk <= 0.0:
            continue
        if pk > 0.0:
            kl_pm += pk * math.log2(pk / mk)
        if qk > 0.0:
            kl_qm += qk * math.log2(qk / mk)
    js = 0.5 * (kl_pm + kl_qm)
    return round(min(1.0, max(0.0, js)), 6)


def _extract_transition_bigrams(runs: list[NormalizedRun]) -> dict[str, float]:
    counts: dict[str, int] = {}
    total = 0
    for r in runs:
        tools = [s.name for s in r.steps if s.kind == "tool"]
        if not tools:
            counts["START->NONE"] = counts.get("START->NONE", 0) + 1
            total += 1
            continue
        seq = ["START", *tools, "END"]
        for i in range(len(seq) - 1):
            key = f"{seq[i]}->{seq[i + 1]}"
            counts[key] = counts.get(key, 0) + 1
            total += 1
    if total == 0:
        return {}
    return {k: round(v / total, 6) for k, v in sorted(counts.items())}


def _within_group_similarity(runs: list[NormalizedRun], seed: int) -> float | None:
    outputs = [
        "" if r.descriptor.final_output is None else str(r.descriptor.final_output) for r in runs
    ]
    n = len(outputs)
    if n < 2:
        return None
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if len(pairs) > 200:
        rng = random.Random(seed)
        pairs = rng.sample(pairs, 200)
    scores = [compute_lexical_similarity(outputs[i], outputs[j]) for i, j in pairs]
    return round(sum(scores) / len(scores), 4) if scores else None


def _summarize_group(label: str, runs: list[NormalizedRun], seed: int) -> GroupSummary:
    n = len(runs)
    succ = sum(1 for r in runs if r.descriptor.status != "error" and not r.trace.errors())
    success_rate = round(succ / n, 4) if n > 0 else 0.0
    return GroupSummary(
        label=label,
        run_count=n,
        run_ids=[r.descriptor.run_id or f"{label}_{idx}" for idx, r in enumerate(runs)],
        success_rate=success_rate,
        steps=compute_metric_stats([float(r.descriptor.step_count) for r in runs]),
        tokens=compute_metric_stats([float(r.descriptor.total_tokens) for r in runs]),
        cost=compute_metric_stats([float(r.descriptor.total_cost) for r in runs]),
        duration_ms=compute_metric_stats([float(r.descriptor.duration_ms) for r in runs]),
        within_group_output_similarity=_within_group_similarity(runs, seed=seed),
        tool_transitions=_extract_transition_bigrams(runs),
    )


def _violates_constraint(run: NormalizedRun, prereq: str, target: str) -> bool:
    tools = [s for s in run.steps if s.kind == "tool"]
    target_steps = [s for s in tools if s.name == target]
    if not target_steps:
        return False
    prereq_steps = [s for s in tools if s.name == prereq]
    if not prereq_steps:
        return True
    return target_steps[0].index < prereq_steps[0].index


def compare(
    group_a: Sequence[Trace | ReplayResult | Cassette | str | Path],
    group_b: Sequence[Trace | ReplayResult | Cassette | str | Path],
    *,
    policy: DiffPolicy | str | dict[str, Any] | None = None,
    alpha: float = 0.05,
    iterations: int = 2000,
    seed: int = 42,
    label_a: str = "baseline",
    label_b: str = "candidate",
    client: AgentProbeClient | None = None,
) -> ComparisonResult:
    """Compare two groups of runs statistically with permutation tests, effect sizes, and transition JSD."""
    pol = resolve_policy(policy)
    norm = build_normalizer(ignore_keys=pol.ignore_keys, regex_masks=pol.regex_masks)

    runs_a = [normalize_input(item, normalizer=norm, client=client) for item in group_a]
    runs_b = [normalize_input(item, normalizer=norm, client=client) for item in group_b]

    sum_a = _summarize_group(label_a, runs_a, seed=seed)
    sum_b = _summarize_group(label_b, runs_b, seed=seed + 1)

    has_enough_samples = len(runs_a) >= 3 and len(runs_b) >= 3
    insufficient = not has_enough_samples

    js_div = jensen_shannon_divergence(sum_a.tool_transitions, sum_b.tool_transitions)

    metric_specs: list[tuple[str, list[float], list[float], MetricStats, MetricStats]] = [
        (
            "steps",
            [float(r.descriptor.step_count) for r in runs_a],
            [float(r.descriptor.step_count) for r in runs_b],
            sum_a.steps,
            sum_b.steps,
        ),
        (
            "tokens",
            [float(r.descriptor.total_tokens) for r in runs_a],
            [float(r.descriptor.total_tokens) for r in runs_b],
            sum_a.tokens,
            sum_b.tokens,
        ),
        (
            "cost",
            [float(r.descriptor.total_cost) for r in runs_a],
            [float(r.descriptor.total_cost) for r in runs_b],
            sum_a.cost,
            sum_b.cost,
        ),
        (
            "duration_ms",
            [float(r.descriptor.duration_ms) for r in runs_a],
            [float(r.descriptor.duration_ms) for r in runs_b],
            sum_a.duration_ms,
            sum_b.duration_ms,
        ),
    ]

    metric_shifts: list[MetricShift] = []
    for idx, (m_name, vals_a, vals_b, st_a, st_b) in enumerate(metric_specs):
        abs_diff = round(st_b.mean - st_a.mean, 6)
        pct_diff: float | None = (
            round(((st_b.mean - st_a.mean) / st_a.mean) * 100.0, 2)
            if abs(st_a.mean) > 1e-12
            else (0.0 if abs(st_b.mean) <= 1e-12 else None)
        )
        if has_enough_samples:
            raw_p = permutation_test_means(
                vals_a, vals_b, iterations=iterations, seed=seed + idx + 10
            )
            p_val: float | None = raw_p
            eff_d: float | None = compute_cohens_d(vals_a, vals_b)
            sig = bool(raw_p < alpha and abs(abs_diff) > 1e-12)
            note = ""
        else:
            p_val = None
            eff_d = None
            sig = False
            note = "insufficient data (requires N >= 3 per group)"

        metric_shifts.append(
            MetricShift(
                metric=m_name,
                group_a=st_a,
                group_b=st_b,
                abs_diff=abs_diff,
                pct_diff=pct_diff,
                p_value=p_val,
                effect_size_d=eff_d,
                significant=sig,
                note=note,
            )
        )

    # Per-tool frequency & invocation-rate shifts
    all_tools = sorted({s.name for r in runs_a + runs_b for s in r.steps if s.kind == "tool"})
    tool_shifts: list[ToolFrequencyStats] = []
    for idx, t_name in enumerate(all_tools):
        counts_a = [
            float(sum(1 for s in r.steps if s.kind == "tool" and s.name == t_name)) for r in runs_a
        ]
        counts_b = [
            float(sum(1 for s in r.steps if s.kind == "tool" and s.name == t_name)) for r in runs_b
        ]
        rates_a = [1.0 if c > 0 else 0.0 for c in counts_a]
        rates_b = [1.0 if c > 0 else 0.0 for c in counts_b]

        mean_ca = sum(counts_a) / len(counts_a) if counts_a else 0.0
        mean_cb = sum(counts_b) / len(counts_b) if counts_b else 0.0
        rate_a = sum(rates_a) / len(rates_a) if rates_a else 0.0
        rate_b = sum(rates_b) / len(rates_b) if rates_b else 0.0
        rate_diff = round(rate_b - rate_a, 4)

        if has_enough_samples:
            raw_p_tool = permutation_test_means(
                counts_a, counts_b, iterations=iterations, seed=seed + 100 + idx
            )
            d_tool: float | None = compute_cohens_d(counts_a, counts_b)
            # Also check run-rate shift if call counts match mean while run participation differs
            p_rate = permutation_test_means(
                rates_a, rates_b, iterations=iterations, seed=seed + 200 + idx
            )
            eff_p_float = min(raw_p_tool, p_rate)
            effective_p: float | None = eff_p_float
            sig_t = bool(
                eff_p_float < alpha and (abs(mean_cb - mean_ca) > 1e-9 or abs(rate_diff) > 1e-9)
            )
        else:
            effective_p = None
            d_tool = None
            sig_t = False

        tool_shifts.append(
            ToolFrequencyStats(
                tool_name=t_name,
                mean_calls_a=round(mean_ca, 4),
                mean_calls_b=round(mean_cb, 4),
                run_rate_a=round(rate_a, 4),
                run_rate_b=round(rate_b, 4),
                rate_diff=rate_diff,
                p_value=round(effective_p, 6) if effective_p is not None else None,
                effect_size_d=d_tool,
                significant=sig_t,
            )
        )

    findings: list[ComparisonFinding] = []
    if insufficient:
        findings.append(
            ComparisonFinding(
                severity="warning",
                rule="insufficient_sample_size",
                message=(
                    f"Cohort sizes (N_a={len(runs_a)}, N_b={len(runs_b)}) are below the minimum N=3 "
                    "required for permutation significance testing."
                ),
            )
        )
        return ComparisonResult(
            group_a=sum_a,
            group_b=sum_b,
            verdict=ComparisonVerdict.INSUFFICIENT_DATA,
            insufficient_data=True,
            metric_shifts=metric_shifts,
            tool_shifts=tool_shifts,
            transition_js_divergence=js_div,
            findings=findings,
            config={"alpha": alpha, "iterations": iterations, "seed": seed, "policy": pol.name},
        )

    # Policy safety & ordering constraints across cohorts
    has_regression = False
    for spec in pol.ordering_constraints:
        prereq, target = parse_ordering_constraint(spec)
        viol_a = [1.0 if _violates_constraint(r, prereq, target) else 0.0 for r in runs_a]
        viol_b = [1.0 if _violates_constraint(r, prereq, target) else 0.0 for r in runs_b]
        rate_va = sum(viol_a) / len(viol_a)
        rate_vb = sum(viol_b) / len(viol_b)
        if rate_vb > rate_va:
            p_v = permutation_test_means(viol_a, viol_b, iterations=iterations, seed=seed + 500)
            findings.append(
                ComparisonFinding(
                    severity="regression",
                    rule="ordering_constraint_rate",
                    message=(
                        f"Constraint '{spec}' violation rate rose from {rate_va:.1%} to {rate_vb:.1%} "
                        f"(p={p_v:.4f})."
                    ),
                )
            )
            has_regression = True

    forbidden_set = set(pol.forbidden_tools)
    for ts in tool_shifts:
        if ts.tool_name in forbidden_set and ts.run_rate_b > 0:
            findings.append(
                ComparisonFinding(
                    severity="regression",
                    rule="forbidden_tool",
                    message=f"Forbidden tool '{ts.tool_name}' called in {ts.run_rate_b:.1%} of candidate runs.",
                )
            )
            has_regression = True

    # Success rate regression check
    if sum_b.success_rate < sum_a.success_rate:
        succ_a = [
            0.0 if (r.descriptor.status == "error" or r.trace.errors()) else 1.0 for r in runs_a
        ]
        succ_b = [
            0.0 if (r.descriptor.status == "error" or r.trace.errors()) else 1.0 for r in runs_b
        ]
        p_succ = permutation_test_means(succ_a, succ_b, iterations=iterations, seed=seed + 600)
        if p_succ < alpha:
            findings.append(
                ComparisonFinding(
                    severity="regression",
                    rule="success_rate_drop",
                    message=(
                        f"Run success rate dropped significantly from {sum_a.success_rate:.1%} to "
                        f"{sum_b.success_rate:.1%} (p={p_succ:.4f})."
                    ),
                )
            )
            has_regression = True

    # Significant metric shifts & budget policy checks
    tol_map = {
        "tokens": pol.token_tolerance_pct,
        "cost": pol.cost_tolerance_pct,
        "duration_ms": pol.latency_tolerance_pct,
    }
    any_significant = False
    for ms in metric_shifts:
        if ms.significant:
            tol = tol_map.get(ms.metric)
            if (
                tol is not None
                and ms.pct_diff is not None
                and abs(ms.pct_diff) <= tol
                and pol.name != "strict"
            ):
                findings.append(
                    ComparisonFinding(
                        severity="info",
                        rule=f"{ms.metric}_within_tolerance",
                        message=(
                            f"{ms.metric} shifted slightly ({ms.pct_diff:+.1f}%, p={ms.p_value:.4f}), "
                            f"within {tol:.1f}% {pol.name} tolerance."
                        ),
                    )
                )
                continue
            any_significant = True
            if tol is not None and ms.pct_diff is not None and ms.pct_diff > tol:
                sev = (
                    "regression"
                    if (ms.metric != "duration_ms" or pol.name == "strict")
                    else "warning"
                )
                if sev == "regression":
                    has_regression = True
                findings.append(
                    ComparisonFinding(
                        severity=sev,  # type: ignore[arg-type]
                        rule=f"{ms.metric}_shift",
                        message=(
                            f"{ms.metric} shifted significantly by {ms.pct_diff:+.1f}% "
                            f"(mean {ms.group_a.mean:.3f} -> {ms.group_b.mean:.3f}, p={ms.p_value:.4f}, "
                            f"exceeding {tol:.1f}% tolerance)."
                        ),
                    )
                )
            else:
                findings.append(
                    ComparisonFinding(
                        severity="warning",
                        rule=f"{ms.metric}_shift",
                        message=(
                            f"{ms.metric} shifted significantly "
                            f"(mean {ms.group_a.mean:.3f} -> {ms.group_b.mean:.3f}, p={ms.p_value:.4f})."
                        ),
                    )
                )

    for ts in tool_shifts:
        if ts.significant:
            any_significant = True
            findings.append(
                ComparisonFinding(
                    severity="warning",
                    rule="tool_frequency_shift",
                    message=(
                        f"Tool '{ts.tool_name}' invocation rate/count shifted "
                        f"({ts.mean_calls_a:.2f} -> {ts.mean_calls_b:.2f} calls/run, p={ts.p_value:.4f})."
                    ),
                )
            )

    if js_div >= 0.10:
        findings.append(
            ComparisonFinding(
                severity="warning" if any_significant or has_regression else "info",
                rule="transition_divergence",
                message=f"Tool-transition Jensen-Shannon divergence is {js_div:.4f} bits.",
            )
        )

    if has_regression:
        verdict = ComparisonVerdict.REGRESSION
    elif any_significant or js_div >= 0.25:
        verdict = ComparisonVerdict.SIGNIFICANT_CHANGE
    else:
        verdict = ComparisonVerdict.NO_SIGNIFICANT_CHANGE

    return ComparisonResult(
        group_a=sum_a,
        group_b=sum_b,
        verdict=verdict,
        insufficient_data=False,
        metric_shifts=metric_shifts,
        tool_shifts=tool_shifts,
        transition_js_divergence=js_div,
        findings=findings,
        config={"alpha": alpha, "iterations": iterations, "seed": seed, "policy": pol.name},
    )
