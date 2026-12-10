"""Endpoints for single-run behavioral diffing and multi-run statistical comparisons."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import get_db
from app.schemas import (
    ComparisonCreateRequest,
    ComparisonListResponse,
    ComparisonResponse,
    RunDiffCreateRequest,
    RunDiffListResponse,
    RunDiffResponse,
)
from app.services.auth import verify_api_key
from app.services.diff_service import (
    create_comparison,
    create_or_get_run_diff,
    get_comparison,
    get_run_diff,
    get_run_diff_markdown,
    list_comparisons,
    list_run_diffs,
)
from app.services.run_service import get_run_by_id

router = APIRouter(tags=["Diffs & Comparisons"], dependencies=[Depends(verify_api_key)])


@router.post(
    "/v1/diffs",
    response_model=RunDiffResponse,
    summary="Compute and persist (or retrieve cached) single-run behavior diff",
)
async def post_diff(
    payload: RunDiffCreateRequest,
    force: bool = Query(default=False, description="Force recomputation even if cached"),
    response: Response = ...,  # type: ignore[assignment]
    db: AsyncSession = Depends(get_db),
) -> RunDiffResponse:
    """Compute a behavioral diff between run_a_id and run_b_id under the given policy."""
    diff_resp, created = await create_or_get_run_diff(db=db, payload=payload, force=force)
    response.status_code = status.HTTP_201_CREATED if created else status.HTTP_200_OK
    return diff_resp


@router.get("/v1/diffs", response_model=RunDiffListResponse, summary="List persisted diffs")
async def get_diffs(
    project: str | None = Query(default=None, description="Filter by project name or ID"),
    run_id: uuid.UUID | None = Query(default=None, description="Filter diffs involving run ID"),
    classification: str | None = Query(default=None, description="Filter by classification"),
    limit: int = Query(default=50, ge=1, le=100),
    cursor: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
) -> RunDiffListResponse:
    """Retrieve cursor-paginated behavioral diffs."""
    return await list_run_diffs(
        db=db,
        project=project,
        run_id=run_id,
        classification=classification,
        limit=limit,
        cursor=cursor,
    )


@router.get("/v1/diffs/{diff_id}", response_model=RunDiffResponse, summary="Get diff by ID")
async def get_diff_by_id(
    diff_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> RunDiffResponse:
    """Fetch a persisted behavioral diff by ID."""
    item = await get_run_diff(db, diff_id)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "DIFF_NOT_FOUND", "message": f"Diff {diff_id} not found"},
        )
    return item


@router.get(
    "/v1/diffs/{diff_id}/markdown",
    summary="Render diff as GitHub PR Markdown",
    responses={200: {"content": {"text/markdown": {}}}},
)
async def get_diff_markdown_by_id(
    diff_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Render a persisted behavioral diff as text/markdown suitable for PR comments."""
    md = await get_run_diff_markdown(db, diff_id)
    if md is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "DIFF_NOT_FOUND", "message": f"Diff {diff_id} not found"},
        )
    return Response(content=md, media_type="text/markdown")


@router.get(
    "/v1/runs/{run_id}/diffs",
    response_model=RunDiffListResponse,
    summary="List all diffs involving a specific run",
)
async def get_diffs_for_run(
    run_id: uuid.UUID,
    limit: int = Query(default=50, ge=1, le=100),
    cursor: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
) -> RunDiffListResponse:
    """List persisted diffs where run_id is either baseline or candidate."""
    run = await get_run_by_id(db, run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "RUN_NOT_FOUND", "message": f"Run {run_id} not found"},
        )
    return await list_run_diffs(db=db, run_id=run_id, limit=limit, cursor=cursor)


@router.post(
    "/v1/comparisons",
    response_model=ComparisonResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Compare two cohorts of runs statistically",
)
async def post_comparison(
    payload: ComparisonCreateRequest,
    db: AsyncSession = Depends(get_db),
) -> ComparisonResponse:
    """Compute and persist a statistical comparison across group_a and group_b run IDs."""
    return await create_comparison(db=db, payload=payload)


@router.get(
    "/v1/comparisons",
    response_model=ComparisonListResponse,
    summary="List persisted multi-run comparisons",
)
async def get_comparisons(
    project: str | None = Query(default=None, description="Filter by project name or ID"),
    verdict: str | None = Query(default=None, description="Filter by comparison verdict"),
    limit: int = Query(default=50, ge=1, le=100),
    cursor: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
) -> ComparisonListResponse:
    """Retrieve cursor-paginated multi-run comparisons."""
    return await list_comparisons(
        db=db,
        project=project,
        verdict=verdict,
        limit=limit,
        cursor=cursor,
    )


@router.get(
    "/v1/comparisons/{comparison_id}",
    response_model=ComparisonResponse,
    summary="Get comparison by ID",
)
async def get_comparison_by_id(
    comparison_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> ComparisonResponse:
    """Fetch a persisted multi-run comparison by ID."""
    item = await get_comparison(db, comparison_id)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={
                "code": "COMPARISON_NOT_FOUND",
                "message": f"Comparison {comparison_id} not found",
            },
        )
    return item
