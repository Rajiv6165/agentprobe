"""Database-backed single-run behavior diff and multi-run statistical comparison service."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.config import settings
from app.models import Comparison, Project, Run, RunDiff, Span
from app.schemas import (
    ComparisonCreateRequest,
    ComparisonListResponse,
    ComparisonResponse,
    RunDiffCreateRequest,
    RunDiffListResponse,
    RunDiffResponse,
)

# Ensure SDK package is importable when running straight from the monorepo checkout
try:
    import agentprobe.diff  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover
    _sdk_src = Path(__file__).resolve().parents[4] / "packages" / "sdk" / "src"
    if _sdk_src.exists() and str(_sdk_src) not in sys.path:
        sys.path.insert(0, str(_sdk_src))

from agentprobe.cassette.fingerprint import canonical_json  # noqa: E402
from agentprobe.diff import DiffPolicy, DiffResult, compare, diff, resolve_policy  # noqa: E402
from agentprobe.diff.render import render_diff_markdown  # noqa: E402
from agentprobe.models import ErrorDetails, RunStatus, RunTotals, SpanType  # noqa: E402
from agentprobe.models import Run as SdkRun
from agentprobe.models import Span as SdkSpan
from agentprobe.replay.trace import Trace  # noqa: E402


def _policy_hash(pol: DiffPolicy) -> str:
    payload = canonical_json(pol.to_dict())
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _resolve_api_policy(policy_spec: str | dict[str, Any] | None) -> tuple[DiffPolicy, str]:
    try:
        if isinstance(policy_spec, str) and policy_spec.strip().lower() not in (
            "strict",
            "default",
            "lenient",
        ):
            raise ValueError(
                f"API policy string must be a preset name ('strict'|'default'|'lenient'), got {policy_spec!r}."
            )
        pol = resolve_policy(policy_spec)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "INVALID_POLICY", "message": str(exc)},
        ) from exc
    return pol, _policy_hash(pol)


def _orm_run_to_sdk_trace(run: Run, spans: list[Span]) -> Trace:
    """Adapt SQLAlchemy ORM Run & Span rows into an SDK Trace object."""
    proj_name = run.project.name if run.project else "default"
    sdk_run = SdkRun(
        id=str(run.id),
        project=proj_name,
        agent_name=run.agent_name,
        agent_version=run.agent_version,
        status=RunStatus(run.status)
        if run.status in ("running", "success", "error")
        else RunStatus.SUCCESS,
        tags=list(run.tags or []),
        started_at=run.started_at,
        ended_at=run.ended_at,
        totals=RunTotals(
            prompt_tokens=run.prompt_tokens,
            completion_tokens=run.completion_tokens,
            total_tokens=run.total_tokens,
            cost=run.cost,
            latency_ms=run.latency_ms,
            step_count=run.step_count,
        ),
        metadata=dict(run.metadata_json or {}),
    )
    sdk_spans: list[SdkSpan] = []
    for sp in spans:
        err = (
            ErrorDetails(
                type=str(sp.error.get("type", "Error")),
                message=str(sp.error.get("message", "")),
                traceback=sp.error.get("traceback"),
            )
            if isinstance(sp.error, dict)
            else None
        )
        sp_type = SpanType(sp.type) if sp.type in ("llm", "tool", "agent") else SpanType.TOOL
        sdk_spans.append(
            SdkSpan(
                id=str(sp.id),
                run_id=str(sp.run_id),
                parent_id=str(sp.parent_id) if sp.parent_id else None,
                type=sp_type,
                name=sp.name,
                input=sp.input,
                output=sp.output,
                error=err,
                started_at=sp.started_at,
                ended_at=sp.ended_at,
                duration_ms=sp.duration_ms,
                metadata=dict(sp.metadata_json or {}),
            )
        )
    return Trace.from_run(sdk_run, sdk_spans)


async def _load_run_and_trace(db: AsyncSession, run_id: uuid.UUID) -> tuple[Run, Trace]:
    run_stmt = select(Run).options(selectinload(Run.project)).where(Run.id == run_id)
    run_res = await db.execute(run_stmt)
    run = run_res.scalar_one_or_none()
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "RUN_NOT_FOUND", "message": f"Run {run_id} not found"},
        )
    span_stmt = (
        select(Span).where(Span.run_id == run_id).order_by(Span.started_at.asc(), Span.id.asc())
    )
    span_res = await db.execute(span_stmt)
    spans = list(span_res.scalars().all())
    if len(spans) > settings.MAX_DIFF_STEPS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": "MAX_DIFF_STEPS_EXCEEDED",
                "message": f"Run {run_id} has {len(spans)} spans exceeding limit of {settings.MAX_DIFF_STEPS}.",
            },
        )
    return run, _orm_run_to_sdk_trace(run, spans)


def _encode_cursor(created_at: datetime, item_id: uuid.UUID) -> str:
    payload = {"ts": created_at.isoformat(), "id": str(item_id)}
    return base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")


def _decode_cursor(cursor: str) -> tuple[datetime, uuid.UUID] | None:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii")).decode("utf-8")
        data = json.loads(raw)
        return datetime.fromisoformat(data["ts"]), uuid.UUID(data["id"])
    except Exception:
        return None


def _diff_to_response(row: RunDiff) -> RunDiffResponse:
    return RunDiffResponse(
        id=row.id,
        project_id=row.project_id,
        project_name=row.project.name if row.project else None,
        run_a_id=row.run_a_id,
        run_b_id=row.run_b_id,
        policy_hash=row.policy_hash,
        classification=row.classification,
        summary=dict(row.summary or {}),
        policy=dict(row.policy or {}),
        result=dict(row.result or {}),
        created_at=row.created_at,
    )


def _comparison_to_response(row: Comparison) -> ComparisonResponse:
    return ComparisonResponse(
        id=row.id,
        project_id=row.project_id,
        project_name=row.project.name if row.project else None,
        name=row.name,
        group_a_run_ids=list(row.group_a_run_ids or []),
        group_b_run_ids=list(row.group_b_run_ids or []),
        policy_hash=row.policy_hash,
        verdict=row.verdict,
        policy=dict(row.policy or {}),
        result=dict(row.result or {}),
        created_at=row.created_at,
    )


async def create_or_get_run_diff(
    db: AsyncSession,
    payload: RunDiffCreateRequest,
    *,
    force: bool = False,
) -> tuple[RunDiffResponse, bool]:
    """Compute and persist a single-run diff, or return cached result for (run_a, run_b, policy_hash)."""
    pol, p_hash = _resolve_api_policy(payload.policy)

    existing_stmt = (
        select(RunDiff)
        .options(selectinload(RunDiff.project))
        .where(
            RunDiff.run_a_id == payload.run_a_id,
            RunDiff.run_b_id == payload.run_b_id,
            RunDiff.policy_hash == p_hash,
        )
    )
    existing_res = await db.execute(existing_stmt)
    existing = existing_res.scalar_one_or_none()
    if existing is not None and not force:
        return _diff_to_response(existing), False

    run_a, trace_a = await _load_run_and_trace(db, payload.run_a_id)
    _run_b, trace_b = await _load_run_and_trace(db, payload.run_b_id)

    diff_res = diff(trace_a, trace_b, policy=pol)
    result_dump = diff_res.model_dump(mode="json")
    summary_dump = dict(diff_res.summary)

    if existing is not None:
        existing.policy = pol.to_dict()
        existing.classification = diff_res.classification.value
        existing.summary = summary_dump
        existing.result = result_dump
        await db.commit()
        await db.refresh(existing)
        return _diff_to_response(existing), False

    row = RunDiff(
        id=uuid.uuid4(),
        project_id=run_a.project_id,
        run_a_id=payload.run_a_id,
        run_b_id=payload.run_b_id,
        policy=pol.to_dict(),
        policy_hash=p_hash,
        classification=diff_res.classification.value,
        summary=summary_dump,
        result=result_dump,
    )
    db.add(row)
    await db.commit()

    stmt_reload = select(RunDiff).options(selectinload(RunDiff.project)).where(RunDiff.id == row.id)
    reloaded = (await db.execute(stmt_reload)).scalar_one()
    return _diff_to_response(reloaded), True


async def get_run_diff(db: AsyncSession, diff_id: uuid.UUID) -> RunDiffResponse | None:
    stmt = select(RunDiff).options(selectinload(RunDiff.project)).where(RunDiff.id == diff_id)
    row = (await db.execute(stmt)).scalar_one_or_none()
    return _diff_to_response(row) if row is not None else None


async def get_run_diff_markdown(db: AsyncSession, diff_id: uuid.UUID) -> str | None:
    stmt = select(RunDiff).where(RunDiff.id == diff_id)
    row = (await db.execute(stmt)).scalar_one_or_none()
    if row is None:
        return None
    diff_res = DiffResult.model_validate(row.result)
    return render_diff_markdown(diff_res)


async def list_run_diffs(
    db: AsyncSession,
    *,
    project: str | None = None,
    run_id: uuid.UUID | None = None,
    classification: str | None = None,
    limit: int = 50,
    cursor: str | None = None,
) -> RunDiffListResponse:
    query = (
        select(RunDiff)
        .join(Project, RunDiff.project_id == Project.id)
        .options(selectinload(RunDiff.project))
    )
    filters = []
    if project:
        try:
            proj_uuid = uuid.UUID(project)
            filters.append(or_(Project.id == proj_uuid, Project.name == project))
        except ValueError:
            filters.append(Project.name == project)
    if run_id is not None:
        filters.append(or_(RunDiff.run_a_id == run_id, RunDiff.run_b_id == run_id))
    if classification:
        filters.append(RunDiff.classification == classification.upper())
    if cursor:
        decoded = _decode_cursor(cursor)
        if decoded:
            c_dt, c_id = decoded
            filters.append(
                or_(
                    RunDiff.created_at < c_dt,
                    and_(RunDiff.created_at == c_dt, RunDiff.id < c_id),
                )
            )
    if filters:
        query = query.where(*filters)

    query = query.order_by(RunDiff.created_at.desc(), RunDiff.id.desc()).limit(limit + 1)
    rows = list((await db.execute(query)).scalars().all())
    has_more = len(rows) > limit
    items = rows[:limit]
    next_cursor = _encode_cursor(items[-1].created_at, items[-1].id) if has_more and items else None
    return RunDiffListResponse(
        diffs=[_diff_to_response(r) for r in items],
        next_cursor=next_cursor,
        has_more=has_more,
    )


async def create_comparison(
    db: AsyncSession,
    payload: ComparisonCreateRequest,
) -> ComparisonResponse:
    max_group = settings.MAX_COMPARISON_GROUP_SIZE
    if len(payload.group_a_run_ids) > max_group or len(payload.group_b_run_ids) > max_group:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": "MAX_COMPARISON_GROUP_SIZE_EXCEEDED",
                "message": f"Each comparison group may contain at most {max_group} runs.",
            },
        )

    pol, p_hash = _resolve_api_policy(payload.policy)

    traces_a: list[Trace] = []
    project_id: uuid.UUID | None = None
    for rid in payload.group_a_run_ids:
        run_obj, tr = await _load_run_and_trace(db, rid)
        if project_id is None:
            project_id = run_obj.project_id
        traces_a.append(tr)

    traces_b: list[Trace] = []
    for rid in payload.group_b_run_ids:
        _run_obj, tr = await _load_run_and_trace(db, rid)
        traces_b.append(tr)

    assert project_id is not None
    comp_res = compare(
        traces_a,
        traces_b,
        policy=pol,
        alpha=payload.alpha,
        iterations=payload.iterations,
        seed=payload.seed,
        label_a=payload.label_a,
        label_b=payload.label_b,
    )

    row = Comparison(
        id=uuid.uuid4(),
        project_id=project_id,
        name=payload.name,
        group_a_run_ids=list(payload.group_a_run_ids),
        group_b_run_ids=list(payload.group_b_run_ids),
        policy=pol.to_dict(),
        policy_hash=p_hash,
        verdict=comp_res.verdict.value,
        result=comp_res.model_dump(mode="json"),
    )
    db.add(row)
    await db.commit()

    stmt_reload = (
        select(Comparison).options(selectinload(Comparison.project)).where(Comparison.id == row.id)
    )
    reloaded = (await db.execute(stmt_reload)).scalar_one()
    return _comparison_to_response(reloaded)


async def get_comparison(db: AsyncSession, comparison_id: uuid.UUID) -> ComparisonResponse | None:
    stmt = (
        select(Comparison)
        .options(selectinload(Comparison.project))
        .where(Comparison.id == comparison_id)
    )
    row = (await db.execute(stmt)).scalar_one_or_none()
    return _comparison_to_response(row) if row is not None else None


async def list_comparisons(
    db: AsyncSession,
    *,
    project: str | None = None,
    verdict: str | None = None,
    limit: int = 50,
    cursor: str | None = None,
) -> ComparisonListResponse:
    query = (
        select(Comparison)
        .join(Project, Comparison.project_id == Project.id)
        .options(selectinload(Comparison.project))
    )
    filters = []
    if project:
        try:
            proj_uuid = uuid.UUID(project)
            filters.append(or_(Project.id == proj_uuid, Project.name == project))
        except ValueError:
            filters.append(Project.name == project)
    if verdict:
        filters.append(Comparison.verdict == verdict.upper())
    if cursor:
        decoded = _decode_cursor(cursor)
        if decoded:
            c_dt, c_id = decoded
            filters.append(
                or_(
                    Comparison.created_at < c_dt,
                    and_(Comparison.created_at == c_dt, Comparison.id < c_id),
                )
            )
    if filters:
        query = query.where(*filters)

    query = query.order_by(Comparison.created_at.desc(), Comparison.id.desc()).limit(limit + 1)
    rows = list((await db.execute(query)).scalars().all())
    has_more = len(rows) > limit
    items = rows[:limit]
    next_cursor = _encode_cursor(items[-1].created_at, items[-1].id) if has_more and items else None
    return ComparisonListResponse(
        comparisons=[_comparison_to_response(r) for r in items],
        next_cursor=next_cursor,
        has_more=has_more,
    )
