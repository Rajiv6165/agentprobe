"""Business logic for suite runs, idempotent test results ingestion, and test history."""

from __future__ import annotations

import base64
import json
import uuid
from datetime import datetime, timezone

from fastapi import HTTPException, status
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models import Cassette, Project, Run, SuiteRun, TestResult
from app.schemas import (
    SuiteResultsBatchRequest,
    SuiteResultsBatchResponse,
    SuiteRunCreateRequest,
    SuiteRunDetailResponse,
    SuiteRunFinalizeRequest,
    SuiteRunListResponse,
    SuiteRunResponse,
    TestHistoryEntry,
    TestHistoryResponse,
    TestResultResponse,
)
from app.services.project_service import get_or_create_project

_VALID_TEST_STATUSES = {"passed", "failed", "skipped", "error"}


def _encode_suite_cursor(started_at: datetime, suite_id: uuid.UUID) -> str:
    payload = {"t": started_at.isoformat(), "id": str(suite_id)}
    return base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")


def _decode_suite_cursor(cursor: str) -> tuple[datetime, uuid.UUID] | None:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
        payload = json.loads(raw.decode("utf-8"))
        return datetime.fromisoformat(payload["t"]), uuid.UUID(payload["id"])
    except Exception:
        return None


def _suite_to_response(suite: SuiteRun) -> SuiteRunResponse:
    project_name = suite.project.name if suite.project else "unknown"
    return SuiteRunResponse(
        id=suite.id,
        project_id=suite.project_id,
        project_name=project_name,
        name=suite.name,
        git_sha=suite.git_sha,
        branch=suite.branch,
        ci_url=suite.ci_url,
        mode=suite.mode,
        started_at=suite.started_at,
        ended_at=suite.ended_at,
        status=suite.status,
        total_tests=suite.total_tests,
        passed=suite.passed,
        failed=suite.failed,
        skipped=suite.skipped,
        total_cost=suite.total_cost,
        total_tokens=suite.total_tokens,
        created_at=suite.created_at,
    )


def _result_to_response(res: TestResult) -> TestResultResponse:
    return TestResultResponse(
        id=res.id,
        suite_run_id=res.suite_run_id,
        run_id=res.run_id,
        test_name=res.test_name,
        node_id=res.node_id,
        status=res.status,
        duration_ms=res.duration_ms,
        assertions=list(res.assertions or []),
        divergences=list(res.divergences or []),
        failure_message=res.failure_message,
        cassette_id=res.cassette_id,
        created_at=res.created_at,
    )


async def create_suite_run(db: AsyncSession, payload: SuiteRunCreateRequest) -> SuiteRunResponse:
    """Create and persist a new SuiteRun record."""
    project = await get_or_create_project(db, payload.project)
    suite = SuiteRun(
        project_id=project.id,
        name=payload.name,
        git_sha=payload.git_sha,
        branch=payload.branch,
        ci_url=payload.ci_url,
        mode=payload.mode,
        started_at=datetime.now(timezone.utc),
        status="running",
    )
    db.add(suite)
    await db.commit()

    stmt = select(SuiteRun).where(SuiteRun.id == suite.id).options(selectinload(SuiteRun.project))
    refreshed = (await db.execute(stmt)).scalar_one()
    return _suite_to_response(refreshed)


async def ingest_suite_results(
    db: AsyncSession,
    suite_run_id: uuid.UUID,
    payload: SuiteResultsBatchRequest,
) -> SuiteResultsBatchResponse:
    """Batch-ingest test results idempotently per (suite_run_id, node_id)."""
    suite_stmt = select(SuiteRun).where(SuiteRun.id == suite_run_id)
    suite = (await db.execute(suite_stmt)).scalar_one_or_none()
    if suite is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "SUITE_RUN_NOT_FOUND",
                "message": f"SuiteRun {suite_run_id} not found",
            },
        )

    # Deduplicate items in incoming batch by node_id (last write wins)
    deduped = {item.node_id: item for item in payload.results}
    if not deduped:
        return SuiteResultsBatchResponse(accepted=0)

    # Validate optional foreign keys so offline local runs/cassettes never cause FK 500s
    candidate_run_ids = {item.run_id for item in deduped.values() if item.run_id is not None}
    valid_run_ids: set[uuid.UUID] = set()
    if candidate_run_ids:
        r_stmt = select(Run.id).where(Run.id.in_(candidate_run_ids))
        valid_run_ids = set((await db.execute(r_stmt)).scalars().all())

    candidate_cas_ids = {
        item.cassette_id for item in deduped.values() if item.cassette_id is not None
    }
    valid_cas_ids: set[uuid.UUID] = set()
    if candidate_cas_ids:
        c_stmt = select(Cassette.id).where(Cassette.id.in_(candidate_cas_ids))
        valid_cas_ids = set((await db.execute(c_stmt)).scalars().all())

    # Fetch existing results for idempotent upsert by node_id
    existing_stmt = select(TestResult).where(
        TestResult.suite_run_id == suite_run_id,
        TestResult.node_id.in_(list(deduped.keys())),
    )
    existing_rows = {r.node_id: r for r in (await db.execute(existing_stmt)).scalars().all()}

    accepted = 0
    for node_id, item in deduped.items():
        norm_status = item.status.lower().strip()
        if norm_status not in _VALID_TEST_STATUSES:
            norm_status = "error"

        resolved_run_id = item.run_id if item.run_id in valid_run_ids else None
        resolved_cas_id = item.cassette_id if item.cassette_id in valid_cas_ids else None
        assertions_data = [a.model_dump(mode="json") for a in item.assertions]

        if node_id in existing_rows:
            row = existing_rows[node_id]
            row.test_name = item.test_name
            row.status = norm_status
            row.duration_ms = item.duration_ms
            row.assertions = assertions_data
            row.divergences = list(item.divergences)
            row.failure_message = item.failure_message
            if resolved_run_id is not None:
                row.run_id = resolved_run_id
            if resolved_cas_id is not None:
                row.cassette_id = resolved_cas_id
        else:
            db.add(
                TestResult(
                    suite_run_id=suite_run_id,
                    run_id=resolved_run_id,
                    test_name=item.test_name,
                    node_id=node_id,
                    status=norm_status,
                    duration_ms=item.duration_ms,
                    assertions=assertions_data,
                    divergences=list(item.divergences),
                    failure_message=item.failure_message,
                    cassette_id=resolved_cas_id,
                )
            )
        accepted += 1

    await db.commit()
    return SuiteResultsBatchResponse(accepted=accepted)


async def finalize_suite_run(
    db: AsyncSession,
    suite_run_id: uuid.UUID,
    payload: SuiteRunFinalizeRequest | None = None,
) -> SuiteRunResponse:
    """Finalize a suite run and recompute totals strictly server-side from persisted TestResults."""
    stmt = (
        select(SuiteRun)
        .where(SuiteRun.id == suite_run_id)
        .options(
            selectinload(SuiteRun.project),
            selectinload(SuiteRun.results).selectinload(TestResult.run),
        )
    )
    suite = (await db.execute(stmt)).scalar_one_or_none()
    if suite is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "SUITE_RUN_NOT_FOUND",
                "message": f"SuiteRun {suite_run_id} not found",
            },
        )

    results = list(suite.results)
    total_tests = len(results)
    passed = sum(1 for r in results if r.status == "passed")
    failed = sum(1 for r in results if r.status in ("failed", "error"))
    skipped = sum(1 for r in results if r.status == "skipped")

    seen_runs: set[uuid.UUID] = set()
    total_cost = 0.0
    total_tokens = 0
    for r in results:
        if r.run is not None and r.run.id not in seen_runs:
            seen_runs.add(r.run.id)
            total_cost += float(r.run.cost or 0.0)
            total_tokens += int(r.run.total_tokens or 0)

    suite.total_tests = total_tests
    suite.passed = passed
    suite.failed = failed
    suite.skipped = skipped
    suite.total_cost = round(total_cost, 6)
    suite.total_tokens = total_tokens

    end_time = payload.ended_at if (payload and payload.ended_at) else datetime.now(timezone.utc)
    if end_time < suite.started_at:
        end_time = suite.started_at
    suite.ended_at = end_time

    if payload and payload.status:
        suite.status = payload.status
    elif failed > 0:
        suite.status = "failed"
    else:
        suite.status = "passed"

    await db.commit()
    await db.refresh(suite)
    return _suite_to_response(suite)


async def list_suite_runs(
    db: AsyncSession,
    project: str | None = None,
    branch: str | None = None,
    status_filter: str | None = None,
    limit: int = 50,
    cursor: str | None = None,
) -> SuiteRunListResponse:
    """List suite runs with cursor pagination and filtering by project, branch, and status."""
    query = (
        select(SuiteRun)
        .join(Project, SuiteRun.project_id == Project.id)
        .options(selectinload(SuiteRun.project))
    )

    filters = []
    if project:
        try:
            proj_uuid = uuid.UUID(project)
            filters.append(or_(Project.id == proj_uuid, Project.name == project))
        except ValueError:
            filters.append(Project.name == project)
    if branch:
        filters.append(SuiteRun.branch == branch)
    if status_filter:
        filters.append(SuiteRun.status == status_filter.lower())
    if cursor:
        decoded = _decode_suite_cursor(cursor)
        if decoded:
            c_dt, c_id = decoded
            filters.append(
                or_(
                    SuiteRun.started_at < c_dt,
                    and_(SuiteRun.started_at == c_dt, SuiteRun.id < c_id),
                )
            )

    if filters:
        query = query.where(and_(*filters))

    query = query.order_by(SuiteRun.started_at.desc(), SuiteRun.id.desc())
    query = query.limit(min(limit, 100) + 1)
    rows = list((await db.execute(query)).scalars().all())

    has_more = len(rows) > limit
    if has_more:
        rows = rows[:limit]

    next_cursor = None
    if has_more and rows:
        last = rows[-1]
        next_cursor = _encode_suite_cursor(last.started_at, last.id)

    return SuiteRunListResponse(
        suite_runs=[_suite_to_response(r) for r in rows],
        next_cursor=next_cursor,
        has_more=has_more,
    )


async def get_suite_run_detail(
    db: AsyncSession, suite_run_id: uuid.UUID
) -> SuiteRunDetailResponse | None:
    """Fetch a single SuiteRun along with all persisted TestResults."""
    stmt = (
        select(SuiteRun)
        .where(SuiteRun.id == suite_run_id)
        .options(
            selectinload(SuiteRun.project),
            selectinload(SuiteRun.results),
        )
    )
    suite = (await db.execute(stmt)).scalar_one_or_none()
    if suite is None:
        return None

    base = _suite_to_response(suite)
    return SuiteRunDetailResponse(
        **base.model_dump(),
        results=[_result_to_response(r) for r in suite.results],
    )


async def get_test_history(
    db: AsyncSession,
    test_name: str,
    project: str | None = None,
    limit: int = 50,
) -> TestHistoryResponse:
    """Retrieve pass/fail and cost history over time for a specific test name."""
    stmt = (
        select(TestResult)
        .join(SuiteRun, TestResult.suite_run_id == SuiteRun.id)
        .join(Project, SuiteRun.project_id == Project.id)
        .where(TestResult.test_name == test_name)
        .options(
            selectinload(TestResult.suite_run).selectinload(SuiteRun.project),
            selectinload(TestResult.run),
        )
    )

    if project:
        try:
            proj_uuid = uuid.UUID(project)
            stmt = stmt.where(or_(Project.id == proj_uuid, Project.name == project))
        except ValueError:
            stmt = stmt.where(Project.name == project)

    stmt = stmt.order_by(SuiteRun.started_at.desc(), TestResult.created_at.desc()).limit(
        min(limit, 200)
    )
    rows = list((await db.execute(stmt)).scalars().all())

    entries: list[TestHistoryEntry] = []
    for row in rows:
        sr = row.suite_run
        proj_name = sr.project.name if sr.project else "unknown"
        cost_val = float(row.run.cost or 0.0) if row.run else 0.0
        tokens_val = int(row.run.total_tokens or 0) if row.run else 0
        entries.append(
            TestHistoryEntry(
                suite_run_id=sr.id,
                run_id=row.run_id,
                project_name=proj_name,
                branch=sr.branch,
                git_sha=sr.git_sha,
                mode=sr.mode,
                status=row.status,
                duration_ms=row.duration_ms,
                cost=cost_val,
                total_tokens=tokens_val,
                started_at=sr.started_at,
            )
        )

    return TestHistoryResponse(test_name=test_name, entries=entries)
