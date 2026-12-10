"""Trace query layer and lightweight step views for inspection and behavioral assertions."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from agentprobe.models import ErrorDetails, Run, Span, SpanType

if TYPE_CHECKING:
    from agentprobe.replay.result import ReplayResult


def _extract_normalized_args(raw_input: Any) -> Any:
    """Normalize decorator-captured {'args': ..., 'kwargs': ...} input into ergonomic form."""
    if isinstance(raw_input, dict) and "args" in raw_input and "kwargs" in raw_input:
        pos = raw_input.get("args") or []
        kw = raw_input.get("kwargs") or {}
        if not pos and isinstance(kw, dict):
            return dict(kw)
        if pos and not kw:
            return {"args": list(pos), "kwargs": {}}
        if isinstance(kw, dict):
            merged: dict[str, Any] = dict(kw)
            merged["_args"] = list(pos)
            return merged
    return raw_input


def _extract_usage_metrics(span: Span) -> tuple[int, int, int, float]:
    """Extract (prompt_tokens, completion_tokens, total_tokens, cost) from span metadata or output."""
    usage: Any = span.metadata.get("usage")
    if not isinstance(usage, dict) and isinstance(span.output, dict):
        usage = span.output.get("usage")

    if not isinstance(usage, dict):
        return 0, 0, 0, 0.0

    prompt = int(usage.get("prompt_tokens", 0) or 0)
    completion = int(usage.get("completion_tokens", 0) or 0)
    raw_total = usage.get("total_tokens")
    total = int(raw_total) if raw_total is not None else (prompt + completion)
    cost = float(usage.get("cost", 0.0) or 0.0)
    return prompt, completion, total, cost


def _is_client_like(val: Any) -> bool:
    """Return True for client/self object references or angle-bracket object repr strings."""
    if isinstance(val, str):
        stripped = val.strip()
        return stripped.startswith("<") and stripped.endswith(">") and " " not in stripped
    return not isinstance(val, (type(None), bool, int, float, str, list, tuple, dict, set))


def _extract_llm_messages(step: StepView) -> list[dict[str, Any]] | None:
    """Locate a chat messages list inside normalized or raw LLM step inputs."""
    candidates: list[Any] = []
    if isinstance(step.args, dict):
        candidates.append(step.args.get("messages"))
        if isinstance(step.args.get("args"), list):
            candidates.extend(step.args["args"])
    if isinstance(step.raw_args, dict):
        kw = step.raw_args.get("kwargs")
        if isinstance(kw, dict):
            candidates.append(kw.get("messages"))
        pos = step.raw_args.get("args")
        if isinstance(pos, list):
            candidates.extend(pos)
    for item in candidates:
        if (
            isinstance(item, list)
            and item
            and all(isinstance(m, dict) and ("role" in m or "content" in m) for m in item)
        ):
            return item
    return None


def _summarize_llm_args(step: StepView, max_len: int = 44) -> str:
    """Summarize LLM steps cleanly as model + last message (truncated, role-prefixed)."""
    model = step.metadata.get("model")
    if (not model or model == "unknown_model") and isinstance(step.args, dict):
        model = step.args.get("model")
    model_str = str(model) if model and str(model) != "unknown_model" else ""

    msgs = _extract_llm_messages(step)
    msg_part = ""
    if msgs:
        last = msgs[-1]
        role = str(last.get("role", "user")).strip().lower()
        content = last.get("content")
        if content is None and last.get("tool_calls"):
            msg_part = f"{role}: <tool_calls>"
        else:
            clean = " ".join(str(content if content is not None else "").split())
            msg_part = f"{role}: {clean}" if clean else f"{role}: -"

    if model_str and msg_part:
        summary = f"{model_str} | {msg_part}"
    elif msg_part:
        summary = msg_part
    elif model_str:
        summary = model_str
    else:
        summary = _summarize_value(step.args, max_len=max_len, filter_clients=True)

    summary = summary.replace("\n", " ")
    if len(summary) > max_len:
        return summary[: max_len - 3] + "..."
    return summary


def _summarize_value(val: Any, max_len: int = 44, *, filter_clients: bool = True) -> str:
    """Render a compact one-line summary of call arguments for trace tables."""
    if val is None:
        return "-"
    if isinstance(val, dict):
        parts: list[str] = []
        for k, v in val.items():
            if filter_clients and k in ("self", "llm", "client", "model_client"):
                continue
            if filter_clients and _is_client_like(v):
                continue
            if k == "args" and isinstance(v, list):
                cleaned = [item for item in v if not (filter_clients and _is_client_like(item))]
                if not cleaned:
                    continue
                v = cleaned
            if k == "kwargs" and v == {}:
                continue
            if k in ("tools", "tool_definitions") and isinstance(v, list):
                parts.append(f"{k}=[{len(v)} items]")
            elif k == "messages" and isinstance(v, list):
                parts.append(f"messages=[{len(v)} msgs]")
            else:
                v_repr = repr(v)
                if len(v_repr) > 22:
                    v_repr = v_repr[:19] + "..."
                parts.append(f"{k}={v_repr}")
        summary = ", ".join(parts) if parts else "-"
    elif filter_clients and _is_client_like(val):
        summary = "-"
    else:
        summary = repr(val)

    summary = summary.replace("\n", " ")
    if len(summary) > max_len:
        return summary[: max_len - 3] + "..."
    return summary


def _summarize_step_args(step: StepView, max_len: int = 44) -> str:
    """Render clean step argument summary tailored to step kind (LLM vs tool)."""
    if step.kind == "llm":
        return _summarize_llm_args(step, max_len=max_len)
    return _summarize_value(step.args, max_len=max_len, filter_clients=True)


class StepView:
    """Lightweight read-only view over an execution Span inside a Trace."""

    def __init__(
        self,
        span: Span,
        index: int,
        parent: StepView | None = None,
    ) -> None:
        self._span = span
        self.index = index
        self.parent = parent

    @property
    def span(self) -> Span:
        """Underlying SDK Span model."""
        return self._span

    @property
    def id(self) -> str:
        return self._span.id

    @property
    def run_id(self) -> str:
        return self._span.run_id

    @property
    def parent_id(self) -> str | None:
        return self._span.parent_id

    @property
    def type(self) -> SpanType:
        return self._span.type

    @property
    def kind(self) -> str:
        """Normalized step kind: 'llm', 'tool', 'capture', or 'agent'."""
        if self._span.metadata.get("kind") == "capture":
            return "capture"
        return (
            self._span.type.value if isinstance(self._span.type, SpanType) else str(self._span.type)
        )

    @property
    def name(self) -> str:
        return self._span.name

    @property
    def args(self) -> Any:
        """Normalized input arguments for convenient inspection and matching."""
        return _extract_normalized_args(self._span.input)

    @property
    def raw_args(self) -> Any:
        """Raw unmodified span input payload."""
        return self._span.input

    @property
    def input(self) -> Any:
        return self._span.input

    @property
    def result(self) -> Any:
        """Return value / output produced by this step."""
        return self._span.output

    @property
    def output(self) -> Any:
        return self._span.output

    @property
    def error(self) -> ErrorDetails | None:
        return self._span.error

    @property
    def duration_ms(self) -> float:
        return float(self._span.duration_ms or 0.0)

    @property
    def tokens(self) -> int:
        _, _, total, _ = _extract_usage_metrics(self._span)
        return total

    @property
    def prompt_tokens(self) -> int:
        prompt, _, _, _ = _extract_usage_metrics(self._span)
        return prompt

    @property
    def completion_tokens(self) -> int:
        _, comp, _, _ = _extract_usage_metrics(self._span)
        return comp

    @property
    def cost(self) -> float:
        _, _, _, cost_val = _extract_usage_metrics(self._span)
        return cost_val

    @property
    def metadata(self) -> dict[str, Any]:
        return self._span.metadata

    @property
    def started_at(self) -> Any:
        return self._span.started_at

    @property
    def ended_at(self) -> Any:
        return self._span.ended_at

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(index={self.index}, name={self.name!r}, error={self.error is not None})"


class ToolCall(StepView):
    """Lightweight view over a tool invocation span."""


class LLMCall(StepView):
    """Lightweight view over an LLM inference span."""

    @property
    def model(self) -> str | None:
        model_val = self._span.metadata.get("model")
        return str(model_val) if model_val is not None else None


def _is_step_span(span: Span) -> bool:
    if span.metadata.get("kind") == "capture":
        return True
    span_type = span.type.value if isinstance(span.type, SpanType) else str(span.type)
    return span_type in ("llm", "tool")


class Trace:
    """Read-only query interface over an agent execution's spans and outputs."""

    def __init__(
        self,
        spans: list[Span],
        output: Any = None,
        run: Run | None = None,
    ) -> None:
        self._spans = sorted(spans, key=lambda s: s.started_at)
        self._explicit_output = output
        self._run = run
        self._steps: list[StepView] = []
        self._span_view_by_id: dict[str, StepView] = {}
        self._build_views()

    def _build_views(self) -> None:
        raw_steps = [s for s in self._spans if _is_step_span(s)]
        views: list[StepView] = []
        by_id: dict[str, StepView] = {}

        for idx, sp in enumerate(raw_steps):
            span_type = sp.type.value if isinstance(sp.type, SpanType) else str(sp.type)
            if sp.metadata.get("kind") == "capture":
                view: StepView = StepView(sp, index=idx)
            elif span_type == "llm":
                view = LLMCall(sp, index=idx)
            elif span_type == "tool":
                view = ToolCall(sp, index=idx)
            else:
                view = StepView(sp, index=idx)
            views.append(view)
            by_id[sp.id] = view

        for view in views:
            if view.parent_id and view.parent_id in by_id:
                view.parent = by_id[view.parent_id]

        self._steps = views
        self._span_view_by_id = by_id

    @classmethod
    def from_replay_result(cls, result: ReplayResult) -> Trace:
        """Construct a Trace from a Phase 2 ReplayResult."""
        return cls(
            spans=result.trace.spans,
            output=result.output,
            run=result.trace._run,
        )

    @classmethod
    def from_run(cls, run: Run, spans: list[Span]) -> Trace:
        """Construct a Trace from a recorded Run and its Spans."""
        return cls(spans=spans, run=run)

    @classmethod
    def from_spans(
        cls,
        spans: list[Span],
        output: Any = None,
        run: Run | None = None,
    ) -> Trace:
        """Construct a Trace directly from spans and optional explicit output."""
        return cls(spans=spans, output=output, run=run)

    @classmethod
    def from_run_id(cls, client: Any, run_id: str) -> Trace:
        """Fetch a persisted Run and its Spans from the AgentProbe API and build a Trace."""
        if hasattr(client, "get_run") and hasattr(client, "get_run_spans"):
            run_data = client.get_run(run_id)
            spans_data = client.get_run_spans(run_id)
        else:
            r_resp = client.get(f"/v1/runs/{run_id}")
            r_resp.raise_for_status()
            run_data = r_resp.json()
            s_resp = client.get(f"/v1/runs/{run_id}/spans")
            s_resp.raise_for_status()
            spans_data = s_resp.json()

        spans = [Span.model_validate(item) for item in spans_data]
        # Map API RunResponse cleanly to SDK Run when possible
        run_obj: Run | None = None
        if isinstance(run_data, dict):
            run_payload = {
                "id": str(run_data.get("id", run_id)),
                "project": run_data.get("project_name", "default"),
                "agent_name": run_data.get("agent_name", "unknown"),
                "agent_version": run_data.get("agent_version"),
                "status": run_data.get("status", "success"),
                "tags": run_data.get("tags", []),
                "started_at": run_data.get("started_at"),
                "ended_at": run_data.get("ended_at"),
                "totals": run_data.get("totals", {}),
                "metadata": run_data.get("metadata", {}),
            }
            run_obj = Run.model_validate(run_payload)
        return cls(spans=spans, run=run_obj)

    @property
    def spans(self) -> list[Span]:
        """All spans recorded during execution (including root agent spans)."""
        return list(self._spans)

    @property
    def steps(self) -> list[StepView]:
        """Ordered sequence of execution steps (LLM, tool, capture)."""
        return list(self._steps)

    @property
    def step_count(self) -> int:
        """Total number of recorded execution steps."""
        return len(self._steps)

    def llm_calls(
        self,
        name: str | None = None,
        where: Callable[[LLMCall], bool] | None = None,
    ) -> list[LLMCall]:
        """Return LLM call views, optionally filtered by name and predicate."""
        calls = [s for s in self._steps if isinstance(s, LLMCall)]
        if name is not None:
            calls = [c for c in calls if c.name == name]
        if where is not None:
            calls = [c for c in calls if where(c)]
        return calls

    def tool_calls(
        self,
        name: str | None = None,
        where: Callable[[ToolCall], bool] | None = None,
    ) -> list[ToolCall]:
        """Return tool call views, optionally filtered by name and predicate."""
        calls = [s for s in self._steps if isinstance(s, ToolCall)]
        if name is not None:
            calls = [c for c in calls if c.name == name]
        if where is not None:
            calls = [c for c in calls if where(c)]
        return calls

    def tool_names(self) -> list[str]:
        """Return the ordered list of tool names executed during the run."""
        return [c.name for c in self.tool_calls()]

    @property
    def final_output(self) -> Any:
        """Final output produced by the root agent span or explicit run result."""
        if self._explicit_output is not None:
            return self._explicit_output

        root_agents = [
            s
            for s in self._spans
            if s.type in (SpanType.AGENT, "agent")
            and s.metadata.get("kind") != "capture"
            and s.parent_id is None
        ]
        if root_agents:
            return root_agents[0].output

        any_agents = [
            s
            for s in self._spans
            if s.type in (SpanType.AGENT, "agent") and s.metadata.get("kind") != "capture"
        ]
        if any_agents:
            return any_agents[0].output

        if self._steps:
            return self._steps[-1].result
        return None

    def errors(self) -> list[StepView]:
        """Return all steps (or fallback non-step spans) that captured an error."""
        step_errs = [s for s in self._steps if s.error is not None]
        if step_errs:
            return step_errs
        # Check root agent spans if no step-level error was found
        other_errs: list[StepView] = []
        for sp in self._spans:
            if not _is_step_span(sp) and sp.error is not None:
                other_errs.append(StepView(sp, index=-1))
        return other_errs

    def find_spans(
        self,
        name: str | None = None,
        span_type: SpanType | str | None = None,
    ) -> list[Span]:
        """Filter raw spans by name or type."""
        res = self._spans
        if name is not None:
            res = [s for s in res if s.name == name]
        if span_type is not None:
            expected = span_type.value if isinstance(span_type, SpanType) else span_type
            res = [
                s
                for s in res
                if (s.type.value if isinstance(s.type, SpanType) else s.type) == expected
            ]
        return res

    @property
    def total_tokens(self) -> int:
        """Sum of total tokens across spans (falling back to run totals if needed)."""
        span_sum = sum(_extract_usage_metrics(s)[2] for s in self._spans)
        if span_sum == 0 and self._run is not None:
            return int(self._run.totals.total_tokens)
        return span_sum

    @property
    def total_cost(self) -> float:
        """Sum of estimated USD costs across spans (falling back to run totals)."""
        span_cost = sum(_extract_usage_metrics(s)[3] for s in self._spans)
        if span_cost == 0.0 and self._run is not None:
            return float(self._run.totals.cost)
        return span_cost

    @property
    def duration_ms(self) -> float:
        """Total duration of the run in milliseconds."""
        root_agents = [
            s
            for s in self._spans
            if s.type in (SpanType.AGENT, "agent")
            and s.metadata.get("kind") != "capture"
            and s.parent_id is None
            and s.duration_ms is not None
        ]
        if root_agents and root_agents[0].duration_ms is not None:
            return float(root_agents[0].duration_ms)

        if self._run is not None and self._run.ended_at and self._run.started_at:
            return max(
                0.0,
                (self._run.ended_at - self._run.started_at).total_seconds() * 1000.0,
            )

        if self._steps:
            return sum(s.duration_ms for s in self._steps)

        return sum(float(s.duration_ms or 0.0) for s in self._spans)

    def render(self, highlight_steps: set[int] | None = None) -> str:
        """Render a compact numbered step table highlighting any offending step indices."""
        highlights = highlight_steps or set()
        if not self._steps:
            return "(empty trace: 0 steps)"

        header = (
            f"{'':3} {'#':>3}  {'Type':<7}  {'Name':<22}  {'Args':<44}  "
            f"{'Status':<6}  {'Tokens':>6}  {'ms':>8}"
        )
        sep = "-" * len(header)
        lines: list[str] = [header, sep]

        for step in self._steps:
            marker = ">>>" if step.index in highlights else "   "
            suffix = "  <--" if step.index in highlights else ""
            status = "ERR" if step.error is not None else "ok"
            args_str = _summarize_step_args(step, max_len=44)
            name_disp = step.name if len(step.name) <= 22 else step.name[:19] + "..."
            lines.append(
                f"{marker} {step.index:>3}  {step.kind.upper():<7}  {name_disp:<22}  "
                f"{args_str:<44}  {status:<6}  {step.tokens:>6}  {step.duration_ms:>8.1f}{suffix}"
            )

        return "\n".join(lines)

    def __str__(self) -> str:
        return self.render()

    def __len__(self) -> int:
        return len(self._spans)

    def __iter__(self) -> Iterator[Span]:
        return iter(self._spans)

    def __repr__(self) -> str:
        return (
            f"Trace(spans={len(self._spans)}, steps={self.step_count}, tools={self.tool_names()})"
        )
