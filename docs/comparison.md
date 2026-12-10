# Multi-Run Cohort Comparison (`agentprobe.diff.compare`)

Real LLM agents are stochastic. Comparing two cohorts ($N \ge 3$ runs per group) distinguishes genuine behavioral or cost shifts from normal sampling noise without false alarms.

## Usage

```python
import agentprobe as ap

result = ap.compare(
    baseline_traces,
    candidate_traces,
    policy=ap.DiffPolicy(ordering_constraints=["get_order_status before send_email"]),
    alpha=0.05,
    iterations=2000,
    seed=42,
)
print(result.render("text"))
```

Or via CLI:

```bash
agentprobe compare --a baseline/*.cassette.json --b candidate/*.cassette.json --seed 42 --iterations 2000
```

## Computed Distributions & Statistics (Pure Stdlib)

For both cohorts (`group_a`, `group_b`), AgentProbe computes:

1. **Distributions**: `mean`, `median`, `p95` (linear percentile interpolation), and sample `stdev` for `steps`, `tokens`, `cost`, and `duration_ms`, plus `success_rate` and within-group lexical output similarity.
2. **Permutation Test for Means (`permutation_test_means`)**:
   - Non-parametric, distribution-free two-sided test over $|\mu_B - \mu_A|$.
   - For small cohorts where $\binom{N_A + N_B}{N_A} \le \text{iterations}$ (e.g., $5\text{ vs }5 \Rightarrow 252$ combinations), computes exact permutation $p$-values deterministically.
   - For larger cohorts, performs `iterations` seeded shuffles (`random.Random(seed)`) and computes $(k + 1) / (\text{iterations} + 1)$.
3. **Cohen's $d$ (`compute_cohens_d`)**: Pooled sample effect size $(\mu_B - \mu_A) / s_{\text{pooled}}$ (returns `None` if pooled variance is zero across differing constants to remain JSON-safe).
4. **Per-Tool Frequency & Rate Shifts**: Permutation tests over both calls-per-run and fraction of runs invoking each tool (`run_rate_a` vs `run_rate_b`).
5. **Tool Transition Jensen-Shannon Divergence (`jensen_shannon_divergence`)**: Computes base-2 JS divergence ($[0.0, 1.0]$ bits) between consecutive tool bigram distributions (`START->tool`, `tool_i->tool_j`, `tool->END`).

## Verdicts

- `INSUFFICIENT_DATA`: Returned honestly with `p_value = None` whenever `len(group_a) < 3` or `len(group_b) < 3`.
- `REGRESSION`: Policy ordering constraint violation rate increased, a forbidden tool ran, success rate dropped significantly ($p < \alpha$), or a significant token/cost shift exceeded policy tolerances.
- `SIGNIFICANT_CHANGE`: Statistically significant metric/tool shift ($p < \alpha$) or high transition JSD ($\ge 0.25$) without regression violations.
- `NO_SIGNIFICANT_CHANGE`: Observed differences remain compatible with normal sampling variation.

## Statistical Assumptions & Limits

- Permutation tests assume runs within each cohort are independent and exchangeable under the null hypothesis.
- Very small samples ($N = 3\text{ or }4$) have coarse minimum achievable exact $p$-values (e.g., $\binom{6}{3} = 20 \Rightarrow p_{\min} = 0.10$ for two-sided tests); use $N \ge 10$–$20$ when testing at $\alpha = 0.05$.
- Lexical similarity does not judge semantic paraphrase equivalence beyond token overlap and `SequenceMatcher` ratio.
