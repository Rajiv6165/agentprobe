"""Endpoints for managing pytest suite runs, results, and per-test history."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_db
from app.schemas import (
    SuiteResultsBatchRequest,
    SuiteResultsBatchResponse,
    SuiteRunCreateRequest,
    SuiteRunDetailResponse,
    SuiteRunFinalizeRequest,
    SuiteRunListResponse,
    SuiteRunResponse,
    TestHistoryResponse,
)
from app.services.auth import verify_api_key
from app.services.suite_service import (
    create_suite_run,
    finalize_suite_run,
    get_suite_run_detail,
    get_test_history,
    ingest_suite_results,
    list_suite_runs,
)

router = APIRouter(tags=["Suite Runs"], dependencies=[Depends(verify_api_key)])


@router.post(
    "/v1/suite-runs",
    response_model=SuiteRunResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new pytest suite run",
)
async def start_suite_run(
    payload: SuiteRunCreateRequest,
    db: AsyncSession = Depends(get_db),
) -> SuiteRunResponse:
    """Create a suite run record tracking git metadata, CI URL, and execution mode."""
    return await create_suite_run(db=db, payload=payload)


@router.post(
    "/v1/suite-runs/{suite_run_id}/results",
    response_model=SuiteResultsBatchResponse,
    summary="Submit test results batch (idempotent per node_id)",
)
async def upload_suite_results(
    suite_run_id: uuid.UUID,
    payload: SuiteResultsBatchRequest,
    db: AsyncSession = Depends(get_db),
) -> SuiteResultsBatchResponse:
    """Batch-ingest test case outcomes, assertions, and divergences for a suite run."""
    return await ingest_suite_results(db=db, suite_run_id=suite_run_id, payload=payload)


@router.patch(
    "/v1/suite-runs/{suite_run_id}",
    response_model=SuiteRunResponse,
    summary="Finalize a suite run and recompute totals server-side",
)
async def complete_suite_run(
    suite_run_id: uuid.UUID,
    payload: SuiteRunFinalizeRequest | None = None,
    db: AsyncSession = Depends(get_db),
) -> SuiteRunResponse:
    """Finalize a suite run and compute total tests, pass/fail counts, cost, and tokens."""
    return await finalize_suite_run(db=db, suite_run_id=suite_run_id, payload=payload)


@router.get(
    "/v1/suite-runs",
    response_model=SuiteRunListResponse,
    summary="List suite runs with pagination and filtering",
)
async def query_suite_runs(
    project: str | None = Query(default=None, description="Filter by project name or ID"),
    branch: str | None = Query(default=None, description="Filter by git branch"),
    status_filter: str | None = Query(
        default=None, alias="status", description="Filter by suite status"
    ),
    limit: int = Query(default=50, ge=1, le=100, description="Items per page"),
    cursor: str | None = Query(default=None, description="Opaque pagination cursor"),
    db: AsyncSession = Depends(get_db),
) -> SuiteRunListResponse:
    """Retrieve cursor-paginated suite runs."""
    return await list_suite_runs(
        db=db,
        project=project,
        branch=branch,
        status_filter=status_filter,
        limit=limit,
        cursor=cursor,
    )


@router.get(
    "/v1/suite-runs/{suite_run_id}",
    response_model=SuiteRunDetailResponse,
    summary="Get suite run details including test results",
)
async def get_suite_run(
    suite_run_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> SuiteRunDetailResponse:
    """Fetch complete suite run metadata and individual test result records."""
    detail = await get_suite_run_detail(db=db, suite_run_id=suite_run_id)
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "SUITE_RUN_NOT_FOUND",
                "message": f"SuiteRun {suite_run_id} not found",
            },
        )
    return detail


@router.get(
    "/v1/tests/{test_name}/history",
    response_model=TestHistoryResponse,
    summary="Get pass/fail and cost history for a named test",
)
async def query_test_history(
    test_name: str,
    project: str | None = Query(default=None, description="Filter by project name or ID"),
    limit: int = Query(default=50, ge=1, le=200, description="Max history entries"),
    db: AsyncSession = Depends(get_db),
) -> TestHistoryResponse:
    """Retrieve historical pass/fail outcomes, duration, and cost for a specific test name."""
    return await get_test_history(db=db, test_name=test_name, project=project, limit=limit)
