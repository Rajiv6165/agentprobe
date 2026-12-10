"""Integration tests for /v1/diffs, /v1/comparisons, idempotency, limits, and CASCADE deletion."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from httpx import AsyncClient


async def _ingest_sample_run(
    client: AsyncClient,
    *,
    project: str = "diff-proj",
    tools: list[tuple[str, dict[str, Any], Any]] | None = None,
    output: str = "Order verified.",
    tokens: int = 200,
    cost: float = 0.002,
) -> uuid.UUID:
    run_id = uuid.uuid4()
    t0 = datetime(2026, 5, 1, 10, 0, 0, tzinfo=timezone.utc)
    root_id = uuid.uuid4()

    spans: list[dict[str, Any]] = [
        {
            "id": str(root_id),
            "run_id": str(run_id),
            "parent_id": None,
            "type": "agent",
            "name": "support_bot",
            "input": {"question": "Order ORD-1"},
            "output": output,
            "started_at": t0.isoformat(),
            "ended_at": (t0 + timedelta(milliseconds=80)).isoformat(),
            "duration_ms": 80.0,
            "metadata": {},
        }
    ]
    seq = tools or [
        ("get_order_status", {"order_id": "ORD-1"}, {"status": "Delivered"}),
        ("send_email", {"recipient": "a@b.com"}, {"ok": True}),
    ]
    for idx, (t_name, t_in, t_out) in enumerate(seq):
        spans.append(
            {
                "id": str(uuid.uuid4()),
                "run_id": str(run_id),
                "parent_id": str(root_id),
                "type": "tool",
                "name": t_name,
                "input": {"args": [], "kwargs": t_in},
                "output": t_out,
                "started_at": (t0 + timedelta(milliseconds=10 + idx * 15)).isoformat(),
                "ended_at": (t0 + timedelta(milliseconds=20 + idx * 15)).isoformat(),
                "duration_ms": 10.0,
                "metadata": {},
            }
        )

    payload = {
        "runs": [
            {
                "id": str(run_id),
                "project": project,
                "agent_name": "support_bot",
                "status": "success",
                "started_at": t0.isoformat(),
                "ended_at": (t0 + timedelta(milliseconds=80)).isoformat(),
                "totals": {
                    "prompt_tokens": tokens // 2,
                    "completion_tokens": tokens - (tokens // 2),
                    "total_tokens": tokens,
                    "cost": cost,
                    "step_count": len(spans),
                    "latency_ms": 80.0,
                },
            }
        ],
        "spans": spans,
    }
    resp = await client.post("/v1/ingest", json=payload)
    assert resp.status_code == 200
    return run_id


@pytest.mark.asyncio
async def test_diffs_lifecycle_idempotency_markdown_and_cascade_delete(client: AsyncClient) -> None:
    run_a = await _ingest_sample_run(client)
    run_b = await _ingest_sample_run(
        client,
        tools=[
            ("send_email", {"recipient": "a@b.com"}, {"ok": True}),
            ("get_order_status", {"order_id": "ORD-1"}, {"status": "Delivered"}),
        ],
        tokens=500,
        cost=0.006,
    )

    policy = {
        "name": "safety",
        "ordering_constraints": ["get_order_status before send_email"],
    }

    # 1. Compute & store diff -> 201
    r1 = await client.post(
        "/v1/diffs",
        json={"run_a_id": str(run_a), "run_b_id": str(run_b), "policy": policy},
    )
    assert r1.status_code == 201
    d1 = r1.json()
    diff_id = d1["id"]
    assert d1["classification"] == "REGRESSION"
    assert d1["summary"]["regression_findings"] >= 1

    # 2. Idempotent cache hit -> 200 with identical ID
    r2 = await client.post(
        "/v1/diffs",
        json={"run_a_id": str(run_a), "run_b_id": str(run_b), "policy": policy},
    )
    assert r2.status_code == 200
    assert r2.json()["id"] == diff_id

    # 3. ?force=true recomputes cleanly
    r_force = await client.post(
        "/v1/diffs?force=true",
        json={"run_a_id": str(run_a), "run_b_id": str(run_b), "policy": policy},
    )
    assert r_force.status_code == 200
    assert r_force.json()["id"] == diff_id

    # 4. GET endpoints & Markdown rendering
    r_get = await client.get(f"/v1/diffs/{diff_id}")
    assert r_get.status_code == 200

    r_md = await client.get(f"/v1/diffs/{diff_id}/markdown")
    assert r_md.status_code == 200
    assert r_md.headers["content-type"].startswith("text/markdown")
    assert "🚨 **REGRESSION**" in r_md.text

    r_list = await client.get("/v1/diffs?project=diff-proj&classification=REGRESSION")
    assert r_list.status_code == 200
    assert any(item["id"] == diff_id for item in r_list.json()["diffs"])

    r_by_run = await client.get(f"/v1/runs/{run_a}/diffs")
    assert r_by_run.status_code == 200
    assert len(r_by_run.json()["diffs"]) == 1

    # 5. Deleting a run cascades and leaves ZERO dangling diffs
    del_resp = await client.delete(f"/v1/runs/{run_a}")
    assert del_resp.status_code == 204
    assert (await client.get(f"/v1/diffs/{diff_id}")).status_code == 404
    assert (await client.get(f"/v1/runs/{run_b}/diffs")).json()["diffs"] == []


@pytest.mark.asyncio
async def test_comparisons_endpoints_and_limits(client: AsyncClient) -> None:
    group_a = [str(await _ingest_sample_run(client, tokens=200 + i * 5)) for i in range(4)]
    group_b = [
        str(
            await _ingest_sample_run(
                client,
                tools=[
                    ("send_email", {"recipient": "a@b.com"}, {"ok": True}),
                    ("get_order_status", {"order_id": "ORD-1"}, {"status": "Delivered"}),
                ],
                tokens=700 + i * 5,
                cost=0.008,
            )
        )
        for i in range(4)
    ]

    resp = await client.post(
        "/v1/comparisons",
        json={
            "name": "v1-vs-v2",
            "group_a_run_ids": group_a,
            "group_b_run_ids": group_b,
            "policy": {
                "name": "safety",
                "ordering_constraints": ["get_order_status before send_email"],
            },
            "seed": 42,
            "iterations": 500,
        },
    )
    assert resp.status_code == 201
    comp = resp.json()
    comp_id = comp["id"]
    assert comp["verdict"] == "REGRESSION"

    assert (await client.get(f"/v1/comparisons/{comp_id}")).status_code == 200
    listed = (await client.get("/v1/comparisons?project=diff-proj&verdict=REGRESSION")).json()
    assert any(c["id"] == comp_id for c in listed["comparisons"])

    # Limit enforcement: group size > MAX_COMPARISON_GROUP_SIZE -> 422
    too_many = [group_a[0]] * 60
    bad_resp = await client.post(
        "/v1/comparisons",
        json={"name": "too-big", "group_a_run_ids": too_many, "group_b_run_ids": group_b},
    )
    assert bad_resp.status_code == 422

    # Non-existent diff / comparison -> 404
    missing = uuid.uuid4()
    assert (await client.get(f"/v1/diffs/{missing}")).status_code == 404
    assert (await client.get(f"/v1/diffs/{missing}/markdown")).status_code == 404
    assert (await client.get(f"/v1/comparisons/{missing}")).status_code == 404
