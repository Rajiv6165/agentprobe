"""Integration tests for suite_runs, idempotent test_results, totals recomputation, and test history."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_suite_run_lifecycle_idempotency_and_recomputation(client: AsyncClient) -> None:
    run1_id = uuid.uuid4()
    run2_id = uuid.uuid4()
    now = datetime.now(timezone.utc).isoformat()

    # Ingest two agent runs with token & cost usage
    ingest_payload = {
        "runs": [
            {
                "id": str(run1_id),
                "project": "suite-proj",
                "agent_name": "support_bot",
                "status": "success",
                "started_at": now,
                "ended_at": now,
                "totals": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "total_tokens": 150,
                    "cost": 0.0025,
                    "step_count": 3,
                    "latency_ms": 120.0,
                },
            },
            {
                "id": str(run2_id),
                "project": "suite-proj",
                "agent_name": "support_bot",
                "status": "error",
                "started_at": now,
                "ended_at": now,
                "totals": {
                    "prompt_tokens": 200,
                    "completion_tokens": 100,
                    "total_tokens": 300,
                    "cost": 0.0050,
                    "step_count": 4,
                    "latency_ms": 240.0,
                },
            },
        ],
        "spans": [],
    }
    ing_resp = await client.post("/v1/ingest", json=ingest_payload)
    assert ing_resp.status_code == 200

    # 1. Create SuiteRun
    create_resp = await client.post(
        "/v1/suite-runs",
        json={
            "project": "suite-proj",
            "name": "nightly-regression",
            "git_sha": "abc1234",
            "branch": "main",
            "ci_url": "https://github.com/org/repo/actions/runs/99",
            "mode": "replay",
        },
    )
    assert create_resp.status_code == 201
    suite_data = create_resp.json()
    suite_id = suite_data["id"]
    assert suite_data["status"] == "running"
    assert suite_data["project_name"] == "suite-proj"
    assert suite_data["branch"] == "main"

    # 2. Submit batch of test results (including an unknown local cassette_id)
    results_resp = await client.post(
        f"/v1/suite-runs/{suite_id}/results",
        json={
            "results": [
                {
                    "test_name": "test_order_lookup",
                    "node_id": "tests/test_bot.py::test_order_lookup",
                    "status": "passed",
                    "duration_ms": 42.5,
                    "assertions": [
                        {"name": "called", "passed": True, "message": "ok", "step_indices": [1]}
                    ],
                    "divergences": [],
                    "run_id": str(run1_id),
                    "cassette_id": str(uuid.uuid4()),  # offline cassette UUID -> safely set NULL
                },
                {
                    "test_name": "test_damaged_order",
                    "node_id": "tests/test_bot.py::test_damaged_order",
                    "status": "passed",  # will be updated idempotently below!
                    "duration_ms": 55.0,
                    "run_id": str(run2_id),
                },
                {
                    "test_name": "test_skipped_case",
                    "node_id": "tests/test_bot.py::test_skipped_case",
                    "status": "skipped",
                    "duration_ms": 0.0,
                },
            ]
        },
    )
    assert results_resp.status_code == 200
    assert results_resp.json()["accepted"] == 3

    # 3. Re-submit test_damaged_order with same node_id (idempotent upsert -> updates status to failed)
    upsert_resp = await client.post(
        f"/v1/suite-runs/{suite_id}/results",
        json={
            "results": [
                {
                    "test_name": "test_damaged_order",
                    "node_id": "tests/test_bot.py::test_damaged_order",
                    "status": "failed",
                    "duration_ms": 88.2,
                    "assertions": [
                        {
                            "name": "never_called_before",
                            "passed": False,
                            "message": "send_email called before get_order_status",
                            "step_indices": [1, 2],
                        }
                    ],
                    "failure_message": "Safety violation at step #1",
                    "run_id": str(run2_id),
                }
            ]
        },
    )
    assert upsert_resp.status_code == 200
    assert upsert_resp.json()["accepted"] == 1

    # 4. Finalize suite run -> server recomputes totals strictly from persisted results & linked runs
    fin_resp = await client.patch(f"/v1/suite-runs/{suite_id}", json={})
    assert fin_resp.status_code == 200
    fin = fin_resp.json()
    assert fin["status"] == "failed"
    assert fin["total_tests"] == 3  # NOT 4! Upsert deduplicated node_id cleanly
    assert fin["passed"] == 1
    assert fin["failed"] == 1
    assert fin["skipped"] == 1
    assert fin["total_tokens"] == 450  # 150 + 300 from run1 + run2
    assert fin["total_cost"] == pytest.approx(0.0075)
    assert fin["ended_at"] is not None

    # 5. GET /v1/suite-runs/{id} detail
    detail_resp = await client.get(f"/v1/suite-runs/{suite_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert len(detail["results"]) == 3
    failed_item = next(r for r in detail["results"] if r["test_name"] == "test_damaged_order")
    assert failed_item["status"] == "failed"
    assert failed_item["failure_message"] == "Safety violation at step #1"
    assert failed_item["assertions"][0]["step_indices"] == [1, 2]

    # 6. GET /v1/suite-runs paginated & filtered
    list_resp = await client.get("/v1/suite-runs?project=suite-proj&branch=main&status=failed")
    assert list_resp.status_code == 200
    assert any(sr["id"] == suite_id for sr in list_resp.json()["suite_runs"])

    # 7. GET /v1/tests/{test_name}/history across a second suite run
    s2_resp = await client.post(
        "/v1/suite-runs",
        json={"project": "suite-proj", "name": "ci-rerun", "branch": "main", "git_sha": "def5678"},
    )
    s2_id = s2_resp.json()["id"]
    await client.post(
        f"/v1/suite-runs/{s2_id}/results",
        json={
            "results": [
                {
                    "test_name": "test_damaged_order",
                    "node_id": "tests/test_bot.py::test_damaged_order",
                    "status": "passed",
                    "duration_ms": 40.0,
                    "run_id": str(run1_id),
                }
            ]
        },
    )
    await client.patch(f"/v1/suite-runs/{s2_id}", json={})

    hist_resp = await client.get("/v1/tests/test_damaged_order/history?project=suite-proj")
    assert hist_resp.status_code == 200
    hist = hist_resp.json()
    assert hist["test_name"] == "test_damaged_order"
    assert len(hist["entries"]) == 2
    # Most recent first
    assert hist["entries"][0]["suite_run_id"] == s2_id
    assert hist["entries"][0]["status"] == "passed"
    assert hist["entries"][0]["cost"] == pytest.approx(0.0025)
    assert hist["entries"][1]["suite_run_id"] == suite_id
    assert hist["entries"][1]["status"] == "failed"
    assert hist["entries"][1]["cost"] == pytest.approx(0.0050)


@pytest.mark.asyncio
async def test_suite_run_not_found_errors_and_pagination(client: AsyncClient) -> None:
    missing = uuid.uuid4()
    assert (await client.get(f"/v1/suite-runs/{missing}")).status_code == 404
    assert (await client.patch(f"/v1/suite-runs/{missing}", json={})).status_code == 404
    assert (
        await client.post(f"/v1/suite-runs/{missing}/results", json={"results": []})
    ).status_code == 404

    # Create two suite runs to verify cursor pagination
    r1 = await client.post("/v1/suite-runs", json={"project": "pg-suite", "name": "s1"})
    r2 = await client.post("/v1/suite-runs", json={"project": "pg-suite", "name": "s2"})
    assert r1.status_code == 201 and r2.status_code == 201

    p1 = await client.get("/v1/suite-runs?project=pg-suite&limit=1")
    assert p1.status_code == 200
    d1 = p1.json()
    assert len(d1["suite_runs"]) == 1
    assert d1["has_more"] is True
    assert d1["next_cursor"] is not None

    p2 = await client.get(f"/v1/suite-runs?project=pg-suite&limit=1&cursor={d1['next_cursor']}")
    assert p2.status_code == 200
    d2 = p2.json()
    assert len(d2["suite_runs"]) == 1
    assert d1["suite_runs"][0]["id"] != d2["suite_runs"][0]["id"]
