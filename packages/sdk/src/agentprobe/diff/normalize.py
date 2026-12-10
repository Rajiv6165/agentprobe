"""Input adapters normalizing Trace, Cassette, JSONL files, and API run IDs for diffing."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentprobe.cassette.builder import from_jsonl
from agentprobe.cassette.fingerprint import (
    DEFAULT_IGNORE_KEYS,
    DEFAULT_REGEX_NORMALIZERS,
    FingerprintNormalizer,
    compute_fingerprint,
)
from agentprobe.cassette.models import Cassette
from agentprobe.client import AgentProbeClient
from agentprobe.diff.models import RunDescriptor, StepDescriptor
from agentprobe.models import ErrorDetails, Run, Span, SpanType
from agentprobe.replay.result import ReplayResult
from agentprobe.replay.trace import (
    LLMCall,
    Trace,
    _extract_llm_messages,
    _extract_normalized_args,
    _summarize_step_args,
)


@dataclass
class NormalizedRun:
    """Normalized trace + descriptors ready for deterministic alignment and diffing."""

    descriptor: RunDescriptor
    steps: list[StepDescriptor]
    trace: Trace


def _strip_client_args(raw: Any) -> Any:
    """Remove non-serializable client/self objects before canonical diff comparison."""
    if isinstance(raw, dict):
        cleaned: dict[str, Any] = {}
        for k, v in raw.items():
            if k in ("self", "llm", "client", "model_client"):
                continue
            if isinstance(v, str) and v.startswith("<") and v.endswith(">") and " " not in v:
                continue
            if k == "args" and isinstance(v, list):
                kept = [
                    item
                    for item in v
                    if not (
                        isinstance(item, str)
                        and item.startswith("<")
                        and item.endswith(">")
                        and " " not in item
                    )
                ]
                cleaned[k] = [_strip_client_args(x) for x in kept]
                continue
            cleaned[k] = _strip_client_args(v)
        return cleaned
    if isinstance(raw, list):
        return [_strip_client_args(x) for x in raw]
    return raw


def build_normalizer(
    ignore_keys: list[str] | set[str] | None = None,
    regex_masks: list[tuple[str, str]] | None = None,
) -> FingerprintNormalizer:
    """Build a FingerprintNormalizer respecting policy ignore keys and custom regex masks."""
    keys = set(DEFAULT_IGNORE_KEYS)
    if ignore_keys is not None:
        keys = {str(k).lower() for k in ignore_keys}
    masks = list(DEFAULT_REGEX_NORMALIZERS)
    if regex_masks:
        for pat, repl in regex_masks:
            masks.append((re.compile(pat), repl))
    return FingerprintNormalizer(ignore_keys=keys, regex_normalizers=masks)


def cassette_to_trace(cassette: Cassette) -> Trace:
    """Convert a Cassette into a Trace over synthetic spans preserving all interactions."""
    spans: list[Span] = []
    id_by_idx: dict[int, str] = {}

    for item in cassette.interactions:
        span_type = SpanType.AGENT
        meta = dict(item.metadata)
        if item.kind == "llm":
            span_type = SpanType.LLM
        elif item.kind == "tool":
            span_type = SpanType.TOOL
        elif item.kind == "capture":
            span_type = SpanType.AGENT
            meta["kind"] = "capture"

        parent_span_id = id_by_idx.get(item.parent_index) if item.parent_index is not None else None
        err = ErrorDetails.model_validate(item.error) if isinstance(item.error, dict) else None
        sp = Span(
            run_id=cassette.source_run_id or cassette.id,
            parent_id=parent_span_id,
            type=span_type,
            name=item.name,
            input=item.request,
            output=item.response,
            error=err,
            duration_ms=item.recorded_duration_ms,
            metadata=meta,
        )
        id_by_idx[item.index] = sp.id
        spans.append(sp)

    run = Run(
        id=cassette.source_run_id or cassette.id,
        agent_name=cassette.agent_name,
        agent_version=cassette.agent_version,
    )
    return Trace(spans=spans, output=cassette.agent_output, run=run)


def _extract_llm_details(
    step: LLMCall, norm: FingerprintNormalizer
) -> tuple[str | None, int, str | None, list[str]]:
    model = step.model
    msgs = _extract_llm_messages(step) or []
    msg_count = len(msgs)
    last_msg: str | None = None
    if msgs:
        last = msgs[-1]
        role = str(last.get("role", "user")).strip().lower()
        content = last.get("content")
        last_msg = (
            str(norm.normalize(f"{role}: {content}")) if content is not None else f"{role}: -"
        )

    tool_calls_req: list[str] = []
    if isinstance(step.result, dict):
        raw_tcs = step.result.get("tool_calls") or []
        if isinstance(raw_tcs, list):
            for tc in raw_tcs:
                if isinstance(tc, dict) and tc.get("name"):
                    tool_calls_req.append(str(tc["name"]))
    return model, msg_count, last_msg, tool_calls_req


def _resolve_client(client: AgentProbeClient | None) -> AgentProbeClient:
    if client is not None and client.is_configured:
        return client
    endpoint = os.getenv("AGENTPROBE_ENDPOINT")
    api_key = os.getenv("AGENTPROBE_API_KEY")
    if endpoint:
        return AgentProbeClient(endpoint=endpoint, api_key=api_key)
    raise ValueError(
        "Resolving a run_id requires an AgentProbeClient with an endpoint or AGENTPROBE_ENDPOINT set."
    )


def normalize_input(
    source: Trace | ReplayResult | Cassette | str | Path,
    *,
    normalizer: FingerprintNormalizer | None = None,
    client: AgentProbeClient | None = None,
) -> NormalizedRun:
    """Normalize any supported run representation (`Trace`, `Cassette`, file path, or `run_id`)."""
    norm = normalizer or FingerprintNormalizer.default()
    source_type: str = "trace"
    cas_id: str | None = None
    name: str | None = None

    if isinstance(source, ReplayResult):
        trace = Trace.from_replay_result(source)
        source_type = "trace"
    elif isinstance(source, Trace):
        trace = source
        source_type = "trace"
    elif isinstance(source, Cassette):
        trace = cassette_to_trace(source)
        source_type = "cassette"
        cas_id = source.id
        name = source.name
    elif isinstance(source, (str, Path)):
        raw_str = str(source)
        p = Path(raw_str)
        if p.exists() and p.is_file():
            if raw_str.endswith(".jsonl"):
                cas = from_jsonl(p)
                trace = cassette_to_trace(cas)
                source_type = "jsonl"
                name = p.name
            else:
                cas = Cassette.load(p)
                trace = cassette_to_trace(cas)
                source_type = "cassette"
                cas_id = cas.id
                name = cas.name
        elif isinstance(source, str):
            active_client = _resolve_client(client)
            trace = Trace.from_run_id(active_client, raw_str)
            source_type = "run_id"
        else:
            raise FileNotFoundError(f"Diff input file not found: {p}")
    else:
        raise TypeError(f"Unsupported diff input type: {type(source).__name__}")

    run_obj = trace._run
    steps_out: list[StepDescriptor] = []
    for step in trace.steps:
        clean_raw = _strip_client_args(step.args)
        if step.kind == "llm":
            # Exclude huge static tool schema definitions from args diffing unless explicitly relevant
            if isinstance(clean_raw, dict):
                clean_args = {
                    k: v for k, v in clean_raw.items() if k not in ("tools", "tool_definitions")
                }
            else:
                clean_args = _extract_normalized_args(clean_raw)
        else:
            clean_args = clean_raw

        norm_args = norm.normalize(clean_args)
        norm_result = norm.normalize(step.result)
        fp = compute_fingerprint(
            {"kind": step.kind, "name": step.name, "args": norm_args}, normalizer=norm
        )

        model: str | None = None
        msg_count = 0
        last_msg: str | None = None
        req_tools: list[str] = []
        if isinstance(step, LLMCall):
            model, msg_count, last_msg, req_tools = _extract_llm_details(step, norm)

        steps_out.append(
            StepDescriptor(
                index=step.index,
                kind=step.kind,
                name=step.name,
                args=norm_args,
                result=norm_result,
                error=step.error.message if step.error else None,
                error_type=step.error.type if step.error else None,
                model=model,
                prompt_message_count=msg_count,
                last_prompt_message=last_msg,
                tool_calls_requested=req_tools,
                tokens=step.tokens,
                cost=step.cost,
                duration_ms=step.duration_ms,
                fingerprint=fp,
                args_summary=_summarize_step_args(step, max_len=36),
            )
        )

    descriptor = RunDescriptor(
        source_type=source_type,  # type: ignore[arg-type]
        run_id=run_obj.id if run_obj else (trace.spans[0].run_id if trace.spans else None),
        cassette_id=cas_id,
        name=name or (run_obj.agent_name if run_obj else None),
        agent_name=run_obj.agent_name if run_obj else None,
        agent_version=run_obj.agent_version if run_obj else None,
        status=run_obj.status.value if run_obj else ("error" if trace.errors() else "success"),
        step_count=trace.step_count,
        total_tokens=trace.total_tokens,
        total_cost=round(trace.total_cost, 6),
        duration_ms=round(trace.duration_ms, 2),
        final_output=norm.normalize(trace.final_output),
    )

    return NormalizedRun(descriptor=descriptor, steps=steps_out, trace=trace)
