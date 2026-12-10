"""Pydantic request and response schemas for AgentProbe REST API."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ErrorDetail(BaseModel):
    """Structured error information."""

    code: str
    message: str
    details: Any | None = None


class ErrorResponse(BaseModel):
    """Standardized error envelope returned across all API endpoints."""

    error: ErrorDetail


class ProjectResponse(BaseModel):
    """Project entity summary."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    created_at: datetime
    run_count: int = 0


class ProjectListResponse(BaseModel):
    """Collection of projects."""

    projects: list[ProjectResponse]


class RunTotalsSchema(BaseModel):
    """Aggregated usage and latency totals."""

    model_config = ConfigDict(from_attributes=True)

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0
    latency_ms: float = 0.0
    step_count: int = 0


class RunIngestItem(BaseModel):
    """Run update or registration item submitted during trace ingestion."""

    id: uuid.UUID
    project: str = "default"
    agent_name: str
    agent_version: str | None = None
    status: str = "running"
    tags: list[str] = Field(default_factory=list)
    started_at: datetime
    ended_at: datetime | None = None
    totals: RunTotalsSchema = Field(default_factory=RunTotalsSchema)
    metadata: dict[str, Any] = Field(default_factory=dict)
    replay_of_run_id: uuid.UUID | None = None
    cassette_id: uuid.UUID | None = None
    replay_policy: dict[str, Any] | None = None


class SpanIngestItem(BaseModel):
    """Span registration item submitted during trace ingestion."""

    id: uuid.UUID
    run_id: uuid.UUID
    parent_id: uuid.UUID | None = None
    type: str  # llm | tool | agent
    name: str
    input: Any = None
    output: Any = None
    error: dict[str, Any] | None = None
    started_at: datetime
    ended_at: datetime | None = None
    duration_ms: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    """Batch payload submitted to /v1/ingest."""

    runs: list[RunIngestItem] = Field(default_factory=list)
    spans: list[SpanIngestItem] = Field(default_factory=list)


class IngestResponse(BaseModel):
    """Response confirming processed counts from ingestion."""

    accepted_runs: int
    accepted_spans: int
    rejected: int = 0


class RunResponse(BaseModel):
    """Run details including computed aggregates and replay linkage."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    project_name: str
    agent_name: str
    agent_version: str | None = None
    status: str
    tags: list[str]
    started_at: datetime
    ended_at: datetime | None = None
    duration_ms: float | None = None
    totals: RunTotalsSchema
    metadata: dict[str, Any] = Field(default_factory=dict)
    replay_of_run_id: uuid.UUID | None = None
    cassette_id: uuid.UUID | None = None
    replay_policy: dict[str, Any] | None = None
    created_at: datetime


class RunListResponse(BaseModel):
    """Cursor-paginated runs query response."""

    runs: list[RunResponse]
    next_cursor: str | None = None
    has_more: bool = False


class SpanResponse(BaseModel):
    """Flat span representation."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    run_id: uuid.UUID
    parent_id: uuid.UUID | None = None
    type: str
    name: str
    input: Any = None
    output: Any = None
    error: dict[str, Any] | None = None
    started_at: datetime
    ended_at: datetime | None = None
    duration_ms: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class SpanTreeNode(BaseModel):
    """Nested hierarchy node representing a span and its nested children."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    run_id: uuid.UUID
    parent_id: uuid.UUID | None = None
    type: str
    name: str
    input: Any = None
    output: Any = None
    error: dict[str, Any] | None = None
    started_at: datetime
    ended_at: datetime | None = None
    duration_ms: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    children: list[SpanTreeNode] = Field(default_factory=list)


class CassetteCreateRequest(BaseModel):
    """Optional configuration for building a cassette from a recorded run."""

    name: str | None = None


class CassetteSummaryResponse(BaseModel):
    """Summary metadata for a cassette in query lists."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    source_run_id: uuid.UUID | None = None
    name: str
    schema_version: str
    fingerprint: str
    size_bytes: int
    created_at: datetime


class CassetteResponse(BaseModel):
    """Full cassette payload including content JSON."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    source_run_id: uuid.UUID | None = None
    name: str
    schema_version: str
    fingerprint: str
    content: dict[str, Any]
    size_bytes: int
    created_at: datetime


class CassetteListResponse(BaseModel):
    """Paginated cassette search response."""

    cassettes: list[CassetteSummaryResponse]
    total: int
    next_cursor: str | None = None


class AssertionRecordSchema(BaseModel):
    """Structured behavioral assertion result attached to a test result."""

    name: str
    passed: bool
    message: str = ""
    step_indices: list[int] = Field(default_factory=list)


class SuiteRunCreateRequest(BaseModel):
    """Payload to start a new behavioral suite run."""

    project: str = "default"
    name: str = "pytest"
    git_sha: str | None = None
    branch: str | None = None
    ci_url: str | None = None
    mode: str = "replay"


class SuiteRunFinalizeRequest(BaseModel):
    """Optional overrides when finalizing a suite run (totals are recomputed server-side)."""

    status: str | None = None
    ended_at: datetime | None = None


class SuiteResultItem(BaseModel):
    """Single test case result submitted inside a suite results batch."""

    test_name: str
    node_id: str
    status: str  # passed | failed | skipped | error
    duration_ms: float = 0.0
    assertions: list[AssertionRecordSchema] = Field(default_factory=list)
    divergences: list[dict[str, Any]] = Field(default_factory=list)
    failure_message: str | None = None
    run_id: uuid.UUID | None = None
    cassette_id: uuid.UUID | None = None


class SuiteResultsBatchRequest(BaseModel):
    """Batch upload of test case results for a suite run."""

    results: list[SuiteResultItem] = Field(default_factory=list)


class SuiteResultsBatchResponse(BaseModel):
    """Confirmation of accepted/upserted test results."""

    accepted: int


class TestResultResponse(BaseModel):
    """Persisted test result payload returned in suite details."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    suite_run_id: uuid.UUID
    run_id: uuid.UUID | None = None
    test_name: str
    node_id: str
    status: str
    duration_ms: float
    assertions: list[dict[str, Any]] = Field(default_factory=list)
    divergences: list[dict[str, Any]] = Field(default_factory=list)
    failure_message: str | None = None
    cassette_id: uuid.UUID | None = None
    created_at: datetime


class SuiteRunResponse(BaseModel):
    """Summary metadata and aggregated metrics for a suite run."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    project_name: str
    name: str
    git_sha: str | None = None
    branch: str | None = None
    ci_url: str | None = None
    mode: str
    started_at: datetime
    ended_at: datetime | None = None
    status: str
    total_tests: int
    passed: int
    failed: int
    skipped: int
    total_cost: float
    total_tokens: int
    created_at: datetime


class SuiteRunDetailResponse(SuiteRunResponse):
    """Suite run summary bundled with individual test case results."""

    results: list[TestResultResponse] = Field(default_factory=list)


class SuiteRunListResponse(BaseModel):
    """Cursor-paginated suite runs response."""

    suite_runs: list[SuiteRunResponse]
    next_cursor: str | None = None
    has_more: bool = False


class TestHistoryEntry(BaseModel):
    """Historical execution record for a specific named test across suite runs."""

    suite_run_id: uuid.UUID
    run_id: uuid.UUID | None = None
    project_name: str
    branch: str | None = None
    git_sha: str | None = None
    mode: str
    status: str
    duration_ms: float
    cost: float = 0.0
    total_tokens: int = 0
    started_at: datetime


class TestHistoryResponse(BaseModel):
    """Pass/fail and cost history over time for a test name."""

    test_name: str
    entries: list[TestHistoryEntry] = Field(default_factory=list)


# --- Phase 4 Behavior Diff & Comparison Schemas ---


class RunDiffCreateRequest(BaseModel):
    """Request to compute (or retrieve cached) single-run behavior diff."""

    run_a_id: uuid.UUID
    run_b_id: uuid.UUID
    policy: str | dict[str, Any] | None = Field(
        default=None, description="Policy preset name ('strict'|'default'|'lenient') or inline dict"
    )


class RunDiffResponse(BaseModel):
    """Persisted single-run behavior diff record."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    project_name: str | None = None
    run_a_id: uuid.UUID
    run_b_id: uuid.UUID
    policy_hash: str
    classification: str
    summary: dict[str, Any] = Field(default_factory=dict)
    policy: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class RunDiffListResponse(BaseModel):
    """Cursor-paginated list of persisted single-run diffs."""

    diffs: list[RunDiffResponse]
    next_cursor: str | None = None
    has_more: bool = False


class ComparisonCreateRequest(BaseModel):
    """Request to statistically compare two groups of persisted runs."""

    name: str = Field(default="cohort-comparison", min_length=1, max_length=255)
    group_a_run_ids: list[uuid.UUID] = Field(..., min_length=1)
    group_b_run_ids: list[uuid.UUID] = Field(..., min_length=1)
    policy: str | dict[str, Any] | None = Field(default=None)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    iterations: int = Field(default=2000, ge=100, le=10000)
    seed: int = Field(default=42)
    label_a: str = Field(default="baseline", min_length=1, max_length=64)
    label_b: str = Field(default="candidate", min_length=1, max_length=64)


class ComparisonResponse(BaseModel):
    """Persisted multi-run comparison record."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    project_id: uuid.UUID
    project_name: str | None = None
    name: str
    group_a_run_ids: list[uuid.UUID]
    group_b_run_ids: list[uuid.UUID]
    policy_hash: str
    verdict: str
    policy: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class ComparisonListResponse(BaseModel):
    """Cursor-paginated list of persisted multi-run comparisons."""

    comparisons: list[ComparisonResponse]
    next_cursor: str | None = None
    has_more: bool = False
