"""Pytest plugin (`agentprobe`) providing fixtures, markers, VCR cassettes, and reporting."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pytest

if TYPE_CHECKING:
    from agentprobe.cassette.models import Cassette
    from agentprobe.client import AgentProbeClient
    from agentprobe.diff.models import ComparisonResult, DiffResult
    from agentprobe.expect.expectation import Expectation
    from agentprobe.models import Run, Span
    from agentprobe.replay.policy import ReplayPolicy
    from agentprobe.replay.result import Divergence, ReplayResult
    from agentprobe.replay.trace import Trace

logger = logging.getLogger("agentprobe.pytest")

_STASH_KEY = pytest.StashKey["_PluginSessionState"]()
_TEST_STATE_KEY = pytest.StashKey["_TestExecutionState"]()


def _is_ci_env() -> bool:
    val = os.getenv("CI", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _resolve_policy(policy: ReplayPolicy | str | None) -> ReplayPolicy:
    from agentprobe.replay.policy import ReplayPolicy

    aliases: dict[str, Callable[[], ReplayPolicy]] = {
        "all_recorded": ReplayPolicy.all_recorded,
        "llm_live": ReplayPolicy.llm_live_tools_recorded,
        "llm_live_tools_recorded": ReplayPolicy.llm_live_tools_recorded,
        "tools_live": ReplayPolicy.tools_live_llm_recorded,
        "tools_live_llm_recorded": ReplayPolicy.tools_live_llm_recorded,
    }
    if policy is None:
        return ReplayPolicy.all_recorded()
    if isinstance(policy, ReplayPolicy):
        return policy
    key = policy.strip().lower()
    if key in aliases:
        return aliases[key]()
    raise ValueError(
        f"Unknown agentprobe policy {policy!r}. Expected one of: {sorted(aliases.keys())}"
    )


def _sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.\-]+", "_", name).strip("_")
    return cleaned or "test"


def _atomic_write_cassette(cassette: Cassette, path: Path) -> None:
    """Write cassette JSON atomically using temp file + os.replace (xdist-safe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(cassette.model_dump(mode="json"), indent=2, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.stem}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _detect_git_metadata() -> tuple[str | None, str | None, str | None]:
    """Capture (git_sha, branch, ci_url) from git CLI and common CI env vars."""
    git_sha = os.getenv("GITHUB_SHA") or os.getenv("CI_COMMIT_SHA")
    branch = os.getenv("GITHUB_REF_NAME") or os.getenv("CI_COMMIT_BRANCH")
    ci_url: str | None = None

    if (
        os.getenv("GITHUB_SERVER_URL")
        and os.getenv("GITHUB_REPOSITORY")
        and os.getenv("GITHUB_RUN_ID")
    ):
        ci_url = (
            f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"
            f"/actions/runs/{os.environ['GITHUB_RUN_ID']}"
        )
    elif os.getenv("CI_JOB_URL"):
        ci_url = os.getenv("CI_JOB_URL")

    if not git_sha:
        try:
            res = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if res.returncode == 0:
                git_sha = res.stdout.strip() or None
        except Exception:
            pass

    if not branch:
        try:
            res = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if res.returncode == 0:
                branch = res.stdout.strip() or None
        except Exception:
            pass

    return git_sha, branch, ci_url


def _get_option(
    config: pytest.Config,
    cli_opt: str,
    env_name: str,
    ini_name: str,
    default: Any = None,
) -> Any:
    val = config.getoption(cli_opt, default=None)
    if val is not None:
        return val
    env_val = os.getenv(env_name)
    if env_val is not None and env_val != "":
        return env_val
    try:
        ini_val = config.getini(ini_name)
        if ini_val not in (None, "", []):
            return ini_val
    except ValueError:
        pass
    return default


@dataclass
class _TestExecutionState:
    node_id: str
    test_name: str
    activated: bool = False
    steps: int = 0
    tokens: int = 0
    cost: float = 0.0
    duration_ms: float = 0.0
    cassette_path: str | None = None
    cassette_action: str | None = None  # "replayed", "recorded", "updated", "live"
    divergences: list[dict[str, Any]] = field(default_factory=list)
    assertions: list[dict[str, Any]] = field(default_factory=list)
    run_id: str | None = None
    cassette_id: str | None = None
    recorded_runs: list[dict[str, Any]] = field(default_factory=list)
    recorded_spans: list[dict[str, Any]] = field(default_factory=list)
    diff_verdict: str | None = None


@dataclass
class _PluginSessionState:
    mode: str
    record_mode: str
    cassette_dir: str | None
    endpoint: str | None
    project: str
    export_enabled: bool
    report_path: str | None
    api_key: str | None
    baseline_dir: str | None = None
    client: AgentProbeClient | None = None
    suite_run_id: str | None = None
    activated: bool = False
    records: list[dict[str, Any]] = field(default_factory=list)
    collector_name: str | None = None

    def get_client(self) -> AgentProbeClient:
        if self.client is None:
            from agentprobe.client import AgentProbeClient

            self.client = AgentProbeClient(
                endpoint=self.endpoint
                or ("http://localhost:8000" if self.export_enabled else None),
                api_key=self.api_key,
            )
        return self.client


def _dump_json_safe(model: Any) -> dict[str, Any]:
    """Dump a Pydantic Run/Span safely to JSON primitives, redacting sensitive keys."""
    from agentprobe.config import AgentProbeConfig
    from agentprobe.transport import sanitize_and_truncate

    dumped = model.model_dump(mode="json", fallback=str)
    sanitized = sanitize_and_truncate(dumped, AgentProbeConfig.from_env())
    return dict(sanitized) if isinstance(sanitized, dict) else {"value": sanitized}


class _DualExporter:
    """In-memory span/run collector that optionally mirrors to an upstream exporter."""

    def __init__(self, upstream: Any = None) -> None:
        self.runs: list[Run] = []
        self.spans: list[Span] = []
        self.upstream = upstream

    def enqueue_run(self, run: Run) -> None:
        self.runs.append(run.model_copy(deep=True))
        if self.upstream is not None:
            self.upstream.enqueue_run(run)

    def enqueue_span(self, span: Span) -> None:
        self.spans.append(span.model_copy(deep=True))
        if self.upstream is not None:
            self.upstream.enqueue_span(span)

    def flush(self, timeout: float = 5.0) -> None:
        if self.upstream is not None:
            self.upstream.flush(timeout=timeout)

    def close(self) -> None:
        pass


def _apply_budget_marker(
    trace: Trace,
    budget: dict[str, Any] | None,
) -> None:
    if not budget:
        return
    import agentprobe as ap

    exp = ap.expect(trace)
    if "max_steps" in budget and budget["max_steps"] is not None:
        exp.max_steps(int(budget["max_steps"]))
    if "max_llm_calls" in budget and budget["max_llm_calls"] is not None:
        exp.max_llm_calls(int(budget["max_llm_calls"]))
    if "max_tokens" in budget and budget["max_tokens"] is not None:
        exp.max_tokens(int(budget["max_tokens"]))
    if "max_cost" in budget and budget["max_cost"] is not None:
        exp.max_cost(float(budget["max_cost"]))
    if "max_duration_ms" in budget and budget["max_duration_ms"] is not None:
        exp.max_duration_ms(float(budget["max_duration_ms"]))


def _record_trace_metrics(
    test_state: _TestExecutionState,
    trace: Trace,
    cassette_path: str | None = None,
    cassette_action: str | None = None,
    divergences: list[Divergence] | None = None,
    run_id: str | None = None,
    cassette_id: str | None = None,
    session_state: _PluginSessionState | None = None,
) -> None:
    test_state.activated = True
    test_state.steps += trace.step_count
    test_state.tokens += trace.total_tokens
    test_state.cost += trace.total_cost
    test_state.duration_ms += trace.duration_ms
    if cassette_path is not None:
        test_state.cassette_path = cassette_path
    if cassette_action is not None:
        test_state.cassette_action = cassette_action
    if run_id is not None:
        test_state.run_id = run_id
    if cassette_id is not None:
        test_state.cassette_id = cassette_id
    if divergences:
        for d in divergences:
            test_state.divergences.append(
                {
                    "index": d.index,
                    "kind": d.kind,
                    "name": d.name,
                    "expected_fingerprint": d.expected_fingerprint,
                    "actual_fingerprint": d.actual_fingerprint,
                    "resolution": d.resolution,
                    "diff": d.diff,
                }
            )
    if session_state is not None and session_state.baseline_dir:
        _run_auto_baseline_diff(session_state, test_state, trace)


def _run_auto_baseline_diff(
    session_state: _PluginSessionState,
    test_state: _TestExecutionState,
    trace: Trace,
) -> None:
    """Compare test trace against stored cassette under `--agentprobe-baseline-dir`."""
    if not session_state.baseline_dir:
        return
    base_root = Path(session_state.baseline_dir)
    if not base_root.exists():
        return

    candidates: list[Path] = []
    if test_state.cassette_path:
        cp = Path(test_state.cassette_path)
        candidates.append(base_root / cp.name)
        candidates.append(base_root / cp.parent.name / cp.name)
    safe_name = _sanitize_filename(test_state.test_name)
    candidates.append(base_root / f"{safe_name}.cassette.json")

    baseline_file = next((c for c in candidates if c.exists() and c.is_file()), None)
    if baseline_file is None:
        return

    from agentprobe.diff.engine import diff as compute_diff

    diff_res = compute_diff(baseline_file, trace, policy="default")
    test_state.diff_verdict = diff_res.classification.value
    test_state.divergences.append(
        {
            "diff": {
                "classification": diff_res.classification.value,
                "baseline": baseline_file.name,
                "summary": diff_res.summary,
                "findings": [f.model_dump() for f in diff_res.findings],
            }
        }
    )


class ProbeFixture:
    """Test helper fixture returned by `probe` for live tracing, replay, and assertions."""

    def __init__(
        self,
        session_state: _PluginSessionState,
        test_state: _TestExecutionState,
        marker_kwargs: dict[str, Any],
        default_cassette_dir: Path,
    ) -> None:
        self._session = session_state
        self._test_state = test_state
        self._marker = marker_kwargs
        self._default_cassette_dir = default_cassette_dir
        self.last_trace: Trace | None = None
        self.last_replay_result: ReplayResult | None = None

    def _resolve_cassette(self, cassette: Cassette | str | Path) -> tuple[Cassette, str]:
        from agentprobe.cassette.models import Cassette

        if isinstance(cassette, Cassette):
            return cassette, cassette.name
        raw_path = Path(cassette)
        if not raw_path.exists() and not raw_path.is_absolute():
            candidate = self._default_cassette_dir / raw_path
            if candidate.exists():
                raw_path = candidate
            elif not raw_path.name.endswith(".cassette.json"):
                candidate2 = self._default_cassette_dir / f"{cassette}.cassette.json"
                if candidate2.exists():
                    raw_path = candidate2
        return Cassette.load(raw_path), str(raw_path)

    def run(self, agent_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Trace:
        """Execute `agent_fn` live while recording spans, returning a queryable `Trace`."""
        import agentprobe as ap
        from agentprobe.context import reset_current_run, set_current_run
        from agentprobe.models import Run, RunStatus
        from agentprobe.replay.trace import Trace

        tracer = ap.get_tracer()
        old_exporter = tracer.exporter
        collector = _DualExporter(upstream=old_exporter if self._session.export_enabled else None)
        tracer.exporter = collector  # type: ignore[assignment]

        fallback_run = Run(
            agent_name=getattr(agent_fn, "__name__", "agent"),
            project=self._session.project,
            tags=list(self._marker.get("tags") or []),
            status=RunStatus.RUNNING,
        )
        run_token = set_current_run(fallback_run)
        try:
            output = agent_fn(*args, **kwargs)
            fallback_run.status = RunStatus.SUCCESS
        except BaseException:
            fallback_run.status = RunStatus.ERROR
            raise
        finally:
            tracer.flush()
            tracer.exporter = old_exporter
            reset_current_run(run_token)

        selected_run = collector.runs[-1] if collector.runs else fallback_run
        trace = Trace.from_spans(collector.spans, output=output, run=selected_run)
        self.last_trace = trace
        _record_trace_metrics(
            self._test_state,
            trace,
            cassette_action="live",
            run_id=selected_run.id,
            session_state=self._session,
        )
        if self._session.export_enabled and self._test_state is not None:
            run_dump = _dump_json_safe(selected_run)
            run_dump["project"] = self._session.project
            self._test_state.recorded_runs.append(run_dump)
            self._test_state.recorded_spans.extend([_dump_json_safe(s) for s in collector.spans])
        _apply_budget_marker(trace, self._marker.get("budget"))
        return trace

    def replay(
        self,
        agent_fn: Callable[..., Any],
        cassette: Cassette | str | Path,
        policy: ReplayPolicy | str | None = None,
        overrides: dict[str, Any] | None = None,
        on_miss: Literal["error", "live", "skip"] | None = None,
        matcher: str = "fingerprint",
        input_args: list[Any] | None = None,
        input_kwargs: dict[str, Any] | None = None,
    ) -> Trace:
        """Replay `agent_fn` against `cassette`, returning a `Trace` and checking marker budgets."""
        from agentprobe.cassette.models import Cassette
        from agentprobe.replay.engine import replay
        from agentprobe.replay.result import ReplayMismatchError
        from agentprobe.replay.trace import Trace

        cas_obj, cas_label = self._resolve_cassette(cassette)
        eff_policy = _resolve_policy(policy or self._marker.get("policy"))
        eff_on_miss: Literal["error", "live", "skip"] = (
            on_miss or self._marker.get("on_miss") or "error"
        )

        try:
            res = replay(
                agent_fn,
                cas_obj,
                policy=eff_policy,
                overrides=overrides,
                on_miss=eff_on_miss,
                matcher=matcher,
                input_args=input_args,
                input_kwargs=input_kwargs,
            )
        except ReplayMismatchError as exc:
            _record_trace_metrics(
                self._test_state,
                Trace([]),
                cassette_path=cas_label,
                cassette_action="replayed",
                divergences=[exc.divergence],
                cassette_id=cas_obj.id,
            )
            raise

        self.last_replay_result = res
        trace = Trace.from_replay_result(res)
        self.last_trace = trace
        effective_cas_path = (
            self._test_state.cassette_path
            if isinstance(cassette, Cassette) and self._test_state.cassette_path
            else cas_label
        )
        _record_trace_metrics(
            self._test_state,
            trace,
            cassette_path=effective_cas_path,
            cassette_action="replayed",
            divergences=res.divergences,
            run_id=res.new_run_id,
            cassette_id=cas_obj.id,
            session_state=self._session,
        )
        if self._session.export_enabled and self._test_state is not None:
            replay_run = trace._run
            if replay_run is not None:
                run_dump = _dump_json_safe(replay_run)
                run_dump["project"] = self._session.project
                # Populate totals from trace metrics if replay run totals were not updated
                if run_dump.get("totals", {}).get("total_tokens", 0) == 0 and trace.total_tokens:
                    run_dump["totals"]["total_tokens"] = trace.total_tokens
                if run_dump.get("totals", {}).get("cost", 0.0) == 0.0 and trace.total_cost:
                    run_dump["totals"]["cost"] = trace.total_cost
                if run_dump.get("totals", {}).get("step_count", 0) == 0 and trace.step_count:
                    run_dump["totals"]["step_count"] = trace.step_count
                self._test_state.recorded_runs.append(run_dump)
            self._test_state.recorded_spans.extend([_dump_json_safe(s) for s in trace.spans])
        _apply_budget_marker(trace, self._marker.get("budget"))
        return trace

    def expect(self, trace: Trace | ReplayResult, soft: bool = False) -> Expectation:
        """Fluent alias for `ap.expect(trace, soft=soft)`."""
        import agentprobe as ap

        return ap.expect(trace, soft=soft)

    def diff(
        self,
        trace_a: Trace | ReplayResult | Cassette | str | Path,
        trace_b: Trace | ReplayResult | Cassette | str | Path,
        policy: Any = "default",
    ) -> DiffResult:
        """Compare two agent executions using the Phase 4 behavior diff engine."""
        from agentprobe.diff.engine import diff as compute_diff

        return compute_diff(trace_a, trace_b, policy=policy, client=self._session.get_client())

    def compare(
        self,
        group_a: list[Any],
        group_b: list[Any],
        policy: Any = "default",
        **kwargs: Any,
    ) -> ComparisonResult:
        """Statistically compare two cohorts of agent traces or run IDs."""
        from agentprobe.diff.compare import compare as compute_compare

        return compute_compare(
            group_a, group_b, policy=policy, client=self._session.get_client(), **kwargs
        )


class AgentCassetteFixture:
    """VCR-style cassette fixture resolved per test (`tests/cassettes/<module>/<test>.cassette.json`)."""

    def __init__(
        self,
        path: Path,
        mode: str,
        record_mode: str,
        marker_kwargs: dict[str, Any],
        probe: ProbeFixture,
        session_state: _PluginSessionState,
        test_state: _TestExecutionState,
    ) -> None:
        self.path = path
        self.mode = mode
        self.record_mode = record_mode
        self._marker = marker_kwargs
        self._probe = probe
        self._session = session_state
        self._test_state = test_state
        self.last_trace: Trace | None = None

    def exists(self) -> bool:
        """True if the resolved cassette file exists on disk."""
        return self.path.exists()

    def load(self) -> Cassette:
        """Load the existing cassette file from disk."""
        from agentprobe.cassette.models import Cassette

        return Cassette.load(self.path)

    def _record_live(
        self, agent_fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> tuple[Trace, Cassette]:
        import agentprobe as ap
        from agentprobe.cassette.builder import from_spans
        from agentprobe.context import reset_current_run, set_current_run
        from agentprobe.models import Run, RunStatus
        from agentprobe.replay.trace import Trace

        tracer = ap.get_tracer()
        old_exporter = tracer.exporter
        collector = _DualExporter(upstream=old_exporter if self._session.export_enabled else None)
        tracer.exporter = collector  # type: ignore[assignment]

        fallback_run = Run(
            agent_name=getattr(agent_fn, "__name__", "agent"),
            project=self._session.project,
            tags=list(self._marker.get("tags") or []),
            status=RunStatus.RUNNING,
        )
        run_token = set_current_run(fallback_run)
        try:
            output = agent_fn(*args, **kwargs)
            fallback_run.status = RunStatus.SUCCESS
        except BaseException:
            fallback_run.status = RunStatus.ERROR
            raise
        finally:
            tracer.flush()
            tracer.exporter = old_exporter
            reset_current_run(run_token)

        run_obj = collector.runs[-1] if collector.runs else fallback_run
        cassette = from_spans(
            spans=collector.spans,
            run=run_obj,
            name=self.path.stem.replace(".cassette", ""),
        )
        if not cassette.agent_input and (args or kwargs):
            cassette.agent_input = {"args": list(args), "kwargs": kwargs}
        if not cassette.agent_output and output is not None:
            cassette.agent_output = output

        _atomic_write_cassette(cassette, self.path)
        trace = Trace.from_spans(collector.spans, output=output, run=run_obj)
        return trace, cassette

    def _append_new_interactions(
        self, existing: Cassette, agent_fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Trace:
        from agentprobe.cassette.fingerprint import FingerprintNormalizer, compute_fingerprint
        from agentprobe.cassette.models import Interaction
        from agentprobe.replay.engine import replay
        from agentprobe.replay.trace import Trace

        eff_policy = _resolve_policy(self._marker.get("policy"))
        res = replay(
            agent_fn,
            existing,
            policy=eff_policy,
            on_miss="live",
            input_args=list(args) if args else None,
            input_kwargs=kwargs if kwargs else None,
        )
        trace = Trace.from_replay_result(res)
        if res.divergences or res.live_count > 0:
            # Rebuild interactions from recorded trace steps preserving original indices + new ones
            norm = FingerprintNormalizer.default()
            new_interactions: list[Interaction] = list(existing.interactions)
            existing_counts: dict[tuple[str, str, str], int] = {}
            for item in new_interactions:
                key = (item.kind, item.name, item.request_fingerprint)
                existing_counts[key] = existing_counts.get(key, 0) + 1

            seen_counts: dict[tuple[str, str, str], int] = {}
            for step in trace.steps:
                raw_in = step.raw_args
                fp = compute_fingerprint(raw_in, normalizer=norm)
                kind: Literal["llm", "tool", "capture"] = (
                    "capture"
                    if step.kind == "capture"
                    else ("llm" if step.kind == "llm" else "tool")
                )
                key = (kind, step.name, fp)
                seen_counts[key] = seen_counts.get(key, 0) + 1

                if seen_counts[key] > existing_counts.get(key, 0) or bool(
                    step.metadata.get("live_fallback")
                ):
                    new_idx = len(new_interactions)
                    new_interactions.append(
                        Interaction(
                            index=new_idx,
                            kind=kind,
                            name=step.name,
                            request=raw_in,
                            response=step.result,
                            error=step.error,
                            request_fingerprint=fp,
                            recorded_duration_ms=step.duration_ms,
                            metadata=dict(step.metadata),
                        )
                    )
                    existing_counts[key] = existing_counts.get(key, 0) + 1
            updated = existing.model_copy(update={"interactions": new_interactions})
            _atomic_write_cassette(updated, self.path)
            action = "updated"
        else:
            action = "replayed"

        _record_trace_metrics(
            self._test_state,
            trace,
            cassette_path=str(self.path),
            cassette_action=action,
            divergences=res.divergences,
            run_id=res.new_run_id,
            cassette_id=existing.id,
            session_state=self._session,
        )
        return trace

    def run(
        self,
        agent_fn: Callable[..., Any],
        *args: Any,
        policy: ReplayPolicy | str | None = None,
        overrides: dict[str, Any] | None = None,
        on_miss: Literal["error", "live", "skip"] | None = None,
        matcher: str = "fingerprint",
        **kwargs: Any,
    ) -> Trace:
        """Execute or replay `agent_fn` according to active `--agentprobe-mode` and record mode."""
        if self.mode == "live":
            trace = self._probe.run(agent_fn, *args, **kwargs)
            self.last_trace = trace
            return trace

        if self.mode == "record" or self.record_mode == "all":
            trace, cas = self._record_live(agent_fn, *args, **kwargs)
            _record_trace_metrics(
                self._test_state,
                trace,
                cassette_path=str(self.path),
                cassette_action="recorded",
                run_id=cas.source_run_id,
                cassette_id=cas.id,
                session_state=self._session,
            )
            self.last_trace = trace
            _apply_budget_marker(trace, self._marker.get("budget"))
            return trace

        if self.record_mode == "none":
            if not self.path.exists():
                pytest.fail(
                    f"AgentProbe cassette missing under record_mode='none': {self.path}\n"
                    "Commit the cassette file or re-run with --agentprobe-record-mode=once locally."
                )
            self._test_state.cassette_path = str(self.path)
            cas = self.load()
            trace = self._probe.replay(
                agent_fn,
                cas,
                policy=policy,
                overrides=overrides,
                on_miss=on_miss,
                matcher=matcher,
                input_args=list(args) if (args or kwargs) else None,
                input_kwargs=kwargs if (args or kwargs) else None,
            )
            self.last_trace = trace
            return trace

        if self.record_mode == "once":
            if self.path.exists():
                self._test_state.cassette_path = str(self.path)
                cas = self.load()
                trace = self._probe.replay(
                    agent_fn,
                    cas,
                    policy=policy,
                    overrides=overrides,
                    on_miss=on_miss,
                    matcher=matcher,
                    input_args=list(args) if (args or kwargs) else None,
                    input_kwargs=kwargs if (args or kwargs) else None,
                )
                self.last_trace = trace
                return trace
            trace, cas = self._record_live(agent_fn, *args, **kwargs)
            _record_trace_metrics(
                self._test_state,
                trace,
                cassette_path=str(self.path),
                cassette_action="recorded",
                run_id=cas.source_run_id,
                cassette_id=cas.id,
                session_state=self._session,
            )
            self.last_trace = trace
            _apply_budget_marker(trace, self._marker.get("budget"))
            return trace

        if self.record_mode == "new":
            if not self.path.exists():
                trace, cas = self._record_live(agent_fn, *args, **kwargs)
                _record_trace_metrics(
                    self._test_state,
                    trace,
                    cassette_path=str(self.path),
                    cassette_action="recorded",
                    run_id=cas.source_run_id,
                    cassette_id=cas.id,
                    session_state=self._session,
                )
                self.last_trace = trace
                _apply_budget_marker(trace, self._marker.get("budget"))
                return trace
            existing = self.load()
            trace = self._append_new_interactions(existing, agent_fn, *args, **kwargs)
            self.last_trace = trace
            _apply_budget_marker(trace, self._marker.get("budget"))
            return trace

        raise ValueError(f"Unsupported record mode: {self.record_mode!r}")

    def __call__(self, agent_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Trace:
        return self.run(agent_fn, *args, **kwargs)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register AgentProbe CLI flags and ini options."""
    group = parser.getgroup("agentprobe", "AgentProbe LLM agent behavioral testing options")
    group.addoption(
        "--agentprobe-mode",
        action="store",
        choices=["replay", "record", "live"],
        default=None,
        help="Execution mode for instrumented cassettes: replay, record, or live.",
    )
    group.addoption(
        "--agentprobe-record-mode",
        action="store",
        choices=["none", "once", "new", "all"],
        default=None,
        help="Cassette recording policy: none, once, new, or all (defaults to 'none' in CI).",
    )
    group.addoption(
        "--agentprobe-cassette-dir",
        action="store",
        default=None,
        help="Root directory for recorded test cassettes (default: tests/cassettes).",
    )
    group.addoption(
        "--agentprobe-endpoint",
        action="store",
        default=None,
        help="AgentProbe API base URL for trace/result export.",
    )
    group.addoption(
        "--agentprobe-project",
        action="store",
        default=None,
        help="AgentProbe project name (default: default).",
    )
    group.addoption(
        "--agentprobe-export",
        action="store_true",
        default=None,
        help="Export pytest suite runs and test results to the AgentProbe API.",
    )
    group.addoption(
        "--agentprobe-report",
        action="store",
        default=None,
        metavar="PATH",
        help="Write JSON AgentProbe test suite report to PATH.",
    )
    group.addoption(
        "--agentprobe-baseline-dir",
        action="store",
        default=None,
        metavar="DIR",
        help="Directory of baseline cassettes to auto-diff each test trace against.",
    )

    parser.addini(
        "agentprobe_mode", "Default AgentProbe execution mode (replay|record|live)", default=""
    )
    parser.addini(
        "agentprobe_record_mode", "Default AgentProbe record mode (none|once|new|all)", default=""
    )
    parser.addini("agentprobe_cassette_dir", "Base directory for AgentProbe cassettes", default="")
    parser.addini("agentprobe_endpoint", "AgentProbe API endpoint URL", default="")
    parser.addini("agentprobe_project", "AgentProbe project identifier", default="")
    parser.addini(
        "agentprobe_export", "Export suite run results to API", type="bool", default=False
    )
    parser.addini("agentprobe_report", "Output path for AgentProbe JSON report", default="")
    parser.addini(
        "agentprobe_baseline_dir",
        "Baseline cassette directory for automatic test behavior diffing",
        default="",
    )


def pytest_configure(config: pytest.Config) -> None:
    """Initialize plugin state and register the `agentprobe` marker."""
    config.addinivalue_line(
        "markers",
        (
            "agentprobe(cassette=None, policy=None, on_miss=None, tags=None, budget=None): "
            "Configure AgentProbe cassette name, replay policy, miss handling, tags, and budgets."
        ),
    )

    mode = str(
        _get_option(config, "--agentprobe-mode", "AGENTPROBE_MODE", "agentprobe_mode", "replay")
    ).lower()
    explicit_rec = _get_option(
        config, "--agentprobe-record-mode", "AGENTPROBE_RECORD_MODE", "agentprobe_record_mode", None
    )
    if explicit_rec is not None:
        record_mode = str(explicit_rec).lower()
    else:
        record_mode = "none" if _is_ci_env() else "once"

    cassette_dir = _get_option(
        config,
        "--agentprobe-cassette-dir",
        "AGENTPROBE_CASSETTE_DIR",
        "agentprobe_cassette_dir",
        None,
    )
    endpoint = _get_option(
        config, "--agentprobe-endpoint", "AGENTPROBE_ENDPOINT", "agentprobe_endpoint", None
    )
    project = str(
        _get_option(
            config, "--agentprobe-project", "AGENTPROBE_PROJECT", "agentprobe_project", "default"
        )
    )

    cli_export = config.getoption("--agentprobe-export", default=None)
    env_export = os.getenv("AGENTPROBE_EXPORT", "").strip().lower() in ("1", "true", "yes")
    try:
        ini_export = bool(config.getini("agentprobe_export"))
    except ValueError:
        ini_export = False
    export_enabled = bool(cli_export or env_export or ini_export)

    report_path = _get_option(
        config, "--agentprobe-report", "AGENTPROBE_REPORT", "agentprobe_report", None
    )
    baseline_dir = _get_option(
        config,
        "--agentprobe-baseline-dir",
        "AGENTPROBE_BASELINE_DIR",
        "agentprobe_baseline_dir",
        None,
    )
    api_key = os.getenv("AGENTPROBE_API_KEY")

    resolved_endpoint = str(endpoint).rstrip("/") if endpoint else None

    state = _PluginSessionState(
        mode=mode,
        record_mode=record_mode,
        cassette_dir=str(cassette_dir) if cassette_dir else None,
        endpoint=resolved_endpoint,
        project=project,
        export_enabled=export_enabled,
        report_path=str(report_path) if report_path else None,
        api_key=api_key,
        baseline_dir=str(baseline_dir) if baseline_dir else None,
        activated=bool(export_enabled or report_path or baseline_dir),
    )
    if not hasattr(config, "workerinput"):
        collector_name = f"agentprobe-collector-{id(config)}"
        config.pluginmanager.register(_SessionRecordCollector(state), name=collector_name)
        state.collector_name = collector_name
    config.stash[_STASH_KEY] = state


def pytest_unconfigure(config: pytest.Config) -> None:
    """Unregister per-session collector without writing any terminal output."""
    state = config.stash.get(_STASH_KEY, None)
    if state is not None and state.collector_name:
        plugin_obj = config.pluginmanager.get_plugin(state.collector_name)
        if plugin_obj is not None:
            config.pluginmanager.unregister(plugin_obj)
        state.collector_name = None


def pytest_sessionstart(session: pytest.Session) -> None:
    """Create remote suite run on controller when `--agentprobe-export` is enabled."""
    config = session.config
    if hasattr(config, "workerinput"):
        return  # Workers report through controller

    state = config.stash.get(_STASH_KEY, None)
    if state is None or not state.export_enabled:
        return

    git_sha, branch, ci_url = _detect_git_metadata()
    try:
        resp = state.get_client().create_suite_run(
            {
                "project": state.project,
                "name": f"pytest ({state.mode})",
                "git_sha": git_sha,
                "branch": branch,
                "ci_url": ci_url,
                "mode": state.mode,
            }
        )
        state.suite_run_id = str(resp["id"])
    except Exception as exc:
        logger.warning("AgentProbe suite export unavailable (swallowed): %s", exc)


def _resolve_cassette_base_dir(item: pytest.Item, state: _PluginSessionState) -> Path:
    if state.cassette_dir:
        p = Path(state.cassette_dir)
        return p if p.is_absolute() else (Path(item.config.rootpath) / p)

    # Locate nearest 'tests' directory relative to the test file
    test_path = Path(str(item.path)).resolve()
    for parent in test_path.parents:
        if parent.name == "tests":
            return parent / "cassettes"
    return Path(item.config.rootpath) / "tests" / "cassettes"


@pytest.fixture
def agentprobe_client(request: pytest.FixtureRequest) -> AgentProbeClient:
    """Return configured `AgentProbeClient` (or inert unconfigured client if no endpoint set)."""
    state = request.config.stash[_STASH_KEY]
    state.activated = True
    return state.get_client()


@pytest.fixture
def probe(request: pytest.FixtureRequest) -> ProbeFixture:
    """Provide `probe` helper fixture with `.run()`, `.replay()`, and `.expect()`."""
    state = request.config.stash[_STASH_KEY]
    state.activated = True
    test_state = request.node.stash.get(_TEST_STATE_KEY, None)
    if test_state is None:
        test_state = _TestExecutionState(
            node_id=request.node.nodeid,
            test_name=request.node.name,
            activated=True,
        )
        request.node.stash[_TEST_STATE_KEY] = test_state
    else:
        test_state.activated = True

    marker = request.node.get_closest_marker("agentprobe")
    marker_kwargs = dict(marker.kwargs) if marker else {}
    base_dir = _resolve_cassette_base_dir(request.node, state)
    return ProbeFixture(
        session_state=state,
        test_state=test_state,
        marker_kwargs=marker_kwargs,
        default_cassette_dir=base_dir,
    )


@pytest.fixture
def agent_cassette(request: pytest.FixtureRequest, probe: ProbeFixture) -> AgentCassetteFixture:
    """Auto-resolved per-test VCR cassette fixture respecting record modes and CI safety."""
    state = request.config.stash[_STASH_KEY]
    test_state = request.node.stash[_TEST_STATE_KEY]
    marker = request.node.get_closest_marker("agentprobe")
    marker_kwargs = dict(marker.kwargs) if marker else {}

    base_dir = _resolve_cassette_base_dir(request.node, state)
    custom_cas = marker_kwargs.get("cassette")
    if custom_cas:
        cas_name = str(custom_cas)
        if not cas_name.endswith(".cassette.json"):
            cas_name = f"{cas_name}.cassette.json"
        cassette_path = base_dir / cas_name
    else:
        module_name = Path(str(request.node.path)).stem
        safe_test = _sanitize_filename(request.node.name)
        cassette_path = base_dir / module_name / f"{safe_test}.cassette.json"

    test_state.cassette_path = str(cassette_path)
    return AgentCassetteFixture(
        path=cassette_path,
        mode=state.mode,
        record_mode=state.record_mode,
        marker_kwargs=marker_kwargs,
        probe=probe,
        session_state=state,
        test_state=test_state,
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[Any]
) -> Generator[None, Any, None]:
    """Track per-test AgentProbe telemetry and attach to TestReport for xdist compatibility."""
    outcome = yield
    report: pytest.TestReport = outcome.get_result()

    state = item.config.stash.get(_STASH_KEY, None)
    if state is None:
        return

    marker = item.get_closest_marker("agentprobe")
    used_fixture = any(
        f in getattr(item, "fixturenames", ())
        for f in ("probe", "agent_cassette", "agentprobe_client")
    )
    if not marker and not used_fixture and _TEST_STATE_KEY not in item.stash:
        return

    test_state = item.stash.get(_TEST_STATE_KEY, None)
    if test_state is None:
        test_state = _TestExecutionState(node_id=item.nodeid, test_name=item.name, activated=True)
        item.stash[_TEST_STATE_KEY] = test_state

    if report.when == "call" or (report.when == "setup" and report.failed):
        failure_msg = str(report.longrepr) if report.failed else None
        payload = {
            "node_id": test_state.node_id,
            "test_name": test_state.test_name,
            "status": report.outcome,
            "duration_ms": test_state.duration_ms or round(report.duration * 1000.0, 2),
            "steps": test_state.steps,
            "tokens": test_state.tokens,
            "cost": round(test_state.cost, 6),
            "cassette_path": test_state.cassette_path,
            "cassette_action": test_state.cassette_action,
            "assertions": list(test_state.assertions),
            "divergences": list(test_state.divergences),
            "failure_message": failure_msg,
            "run_id": test_state.run_id,
            "cassette_id": test_state.cassette_id,
            "recorded_runs": list(test_state.recorded_runs),
            "recorded_spans": list(test_state.recorded_spans),
            "diff_verdict": test_state.diff_verdict,
        }
        report.user_properties.append(("agentprobe", payload))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, Any, None]:
    """Attach assertion event hook for the duration of an AgentProbe test."""
    marker = item.get_closest_marker("agentprobe")
    used_fixture = any(
        f in getattr(item, "fixturenames", ())
        for f in ("probe", "agent_cassette", "agentprobe_client")
    )
    if not marker and not used_fixture:
        yield
        return

    from agentprobe.expect.expectation import reset_assertion_hook, set_assertion_hook

    test_state = item.stash.get(_TEST_STATE_KEY, None)
    if test_state is None:
        test_state = _TestExecutionState(node_id=item.nodeid, test_name=item.name, activated=True)
        item.stash[_TEST_STATE_KEY] = test_state

    token = set_assertion_hook(lambda evt: test_state.assertions.append(evt))
    try:
        yield
    finally:
        reset_assertion_hook(token)


class _SessionRecordCollector:
    """Per-session hook receiver collecting AgentProbe reports without module-global state."""

    def __init__(self, state: _PluginSessionState) -> None:
        self._state = state

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        for prop_name, prop_val in getattr(report, "user_properties", []):
            if prop_name == "agentprobe" and isinstance(prop_val, dict):
                self._state.records.append(prop_val)


@pytest.hookimpl(tryfirst=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Write JSON report and upload suite results/finalization to AgentProbe API."""
    config = session.config
    if hasattr(config, "workerinput"):
        return

    state = config.stash.get(_STASH_KEY, None)
    if state is None:
        return

    records = list(state.records)
    if records:
        state.activated = True

    if state.report_path and (state.activated or records):
        report_file = Path(state.report_path)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        total_cost = round(sum(r.get("cost", 0.0) for r in records), 6)
        total_tokens = sum(r.get("tokens", 0) for r in records)
        total_divs = sum(len(r.get("divergences", [])) for r in records)
        report_data = {
            "project": state.project,
            "mode": state.mode,
            "record_mode": state.record_mode,
            "exit_status": exitstatus,
            "summary": {
                "total_tests": len(records),
                "passed": sum(1 for r in records if r.get("status") == "passed"),
                "failed": sum(1 for r in records if r.get("status") in ("failed", "error")),
                "skipped": sum(1 for r in records if r.get("status") == "skipped"),
                "total_tokens": total_tokens,
                "total_cost": total_cost,
                "divergences": total_divs,
            },
            "tests": records,
        }
        report_file.write_text(json.dumps(report_data, indent=2), encoding="utf-8")

    if state.export_enabled and state.suite_run_id:
        try:
            import agentprobe as ap

            # Flush any buffered traces before linking run_ids
            ap.flush(timeout=3.0)
            all_runs: list[dict[str, Any]] = []
            all_spans: list[dict[str, Any]] = []
            for r in records:
                all_runs.extend(r.get("recorded_runs", []))
                all_spans.extend(r.get("recorded_spans", []))
            if all_runs or all_spans:
                try:
                    state.get_client().post("/v1/ingest", {"runs": all_runs, "spans": all_spans})
                except Exception as ingest_exc:
                    logger.warning("AgentProbe run trace ingest failed (swallowed): %s", ingest_exc)

            if records:
                api_results = [
                    {
                        "test_name": r["test_name"],
                        "node_id": r["node_id"],
                        "status": r["status"],
                        "duration_ms": r["duration_ms"],
                        "assertions": r["assertions"],
                        "divergences": r["divergences"],
                        "failure_message": r["failure_message"],
                        "run_id": r.get("run_id"),
                        "cassette_id": r.get("cassette_id"),
                    }
                    for r in records
                ]
                state.get_client().post_suite_results(state.suite_run_id, api_results)
            state.get_client().finalize_suite_run(state.suite_run_id)
        except Exception as exc:
            logger.warning("AgentProbe suite export finalize failed (swallowed): %s", exc)
        finally:
            state.get_client().close()


def pytest_terminal_summary(terminalreporter: Any, exitstatus: int, config: pytest.Config) -> None:
    """Render the AgentProbe summary section in pytest terminal output."""
    if hasattr(config, "workerinput"):
        return

    state = config.stash.get(_STASH_KEY, None)
    if state is None:
        return
    records = list(state.records)
    if not state.activated and not records:
        return

    terminalreporter.section("AgentProbe", sep="=")
    if not records:
        terminalreporter.write_line("No AgentProbe test records captured.")
        return

    header = (
        f"{'Test':<40}  {'Steps':>5}  {'Tokens':>6}  {'Cost($)':>9}  "
        f"{'Dur(ms)':>8}  {'Cassette':<26}  {'Status'}"
    )
    terminalreporter.write_line(header)
    terminalreporter.write_line("-" * len(header))

    total_cost = 0.0
    total_tokens = 0
    total_divs = 0
    cassettes_used: set[str] = set()
    cassettes_recorded: set[str] = set()

    for r in records:
        name = str(r.get("test_name", ""))
        if len(name) > 40:
            name = name[:37] + "..."
        steps = int(r.get("steps", 0))
        tokens = int(r.get("tokens", 0))
        cost = float(r.get("cost", 0.0))
        dur = float(r.get("duration_ms", 0.0))
        cas_path = r.get("cassette_path")
        cas_label = Path(cas_path).name if cas_path else "-"
        if len(cas_label) > 26:
            cas_label = cas_label[:23] + "..."
        action = r.get("cassette_action") or ""
        if cas_path:
            cassettes_used.add(str(cas_path))
            if action in ("recorded", "updated"):
                cassettes_recorded.add(str(cas_path))

        status = str(r.get("status", "unknown")).upper()
        diff_verdict = r.get("diff_verdict")
        if diff_verdict:
            status = f"{status} ({diff_verdict})"
        total_cost += cost
        total_tokens += tokens
        total_divs += sum(1 for d in r.get("divergences", []) if "diff" not in d)

        terminalreporter.write_line(
            f"{name:<40}  {steps:>5}  {tokens:>6}  {cost:>9.6f}  "
            f"{dur:>8.1f}  {cas_label:<26}  {status}"
        )

    terminalreporter.write_line("-" * len(header))
    terminalreporter.write_line(
        f"Summary: tests={len(records)} | tokens={total_tokens} | "
        f"total_cost=${total_cost:.6f} | divergences={total_divs} | "
        f"cassettes_used={len(cassettes_used)} (recorded={len(cassettes_recorded)})"
    )
    if state.suite_run_id:
        terminalreporter.write_line(f"Exported Suite Run ID: {state.suite_run_id}")
