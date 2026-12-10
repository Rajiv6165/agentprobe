#!/usr/bin/env python3
"""End-to-end Docker Compose smoke verification for AgentProbe (stdlib only).

Starts the postgres + api stack with `docker compose up --build -d`, waits for
readiness, ingests a trace run, fetches its span tree, exercises suite-runs
endpoints, and tears the stack down in a finally block.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BASE_URL = "http://localhost:8000"


def _run_compose(args: list[str]) -> int:
    cmd = ["docker", "compose", *args]
    print(f"--> {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=str(ROOT_DIR))
    return res.returncode


def _http_json(
    method: str,
    path: str,
    payload: dict[str, object] | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, object]]:
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        return resp.status, json.loads(body) if body else {}


def _wait_for_ready(timeout_s: float = 90.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err = "unknown error"
    while time.monotonic() < deadline:
        try:
            code, data = _http_json("GET", "/ready", timeout=2.5)
            if code == 200 and data.get("status") == "ready":
                print(f"✔ API ready: {data}")
                return
            last_err = f"HTTP {code}: {data}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(2.0)
    raise TimeoutError(f"API /ready did not become healthy within {timeout_s}s ({last_err})")


def main() -> int:
    up_rc = _run_compose(["up", "--build", "-d"])
    if up_rc != 0:
        print(f"docker compose up failed with exit code {up_rc}", file=sys.stderr)
        return up_rc or 1

    try:
        _wait_for_ready()

        run_id = str(uuid.uuid4())
        root_span_id = str(uuid.uuid4())
        tool_span_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()

        ingest_payload: dict[str, object] = {
            "runs": [
                {
                    "id": run_id,
                    "project": "docker-smoke",
                    "agent_name": "smoke_agent",
                    "agent_version": "1.0",
                    "status": "success",
                    "tags": ["smoke"],
                    "started_at": now,
                    "ended_at": now,
                    "totals": {
                        "prompt_tokens": 100,
                        "completion_tokens": 25,
                        "total_tokens": 125,
                        "cost": 0.001,
                        "latency_ms": 42.0,
                        "step_count": 2,
                    },
                    "metadata": {},
                }
            ],
            "spans": [
                {
                    "id": root_span_id,
                    "run_id": run_id,
                    "parent_id": None,
                    "type": "agent",
                    "name": "smoke_agent",
                    "input": {"question": "Order ORD-88123"},
                    "output": "Verified order ORD-88123.",
                    "started_at": now,
                    "ended_at": now,
                    "duration_ms": 42.0,
                    "metadata": {},
                },
                {
                    "id": tool_span_id,
                    "run_id": run_id,
                    "parent_id": root_span_id,
                    "type": "tool",
                    "name": "get_order_status",
                    "input": {"order_id": "ORD-88123"},
                    "output": {"found": True, "status": "Delivered"},
                    "started_at": now,
                    "ended_at": now,
                    "duration_ms": 12.0,
                    "metadata": {},
                },
            ],
        }
        code, ingest_resp = _http_json("POST", "/v1/ingest", ingest_payload)
        assert code == 200 and ingest_resp.get("accepted_spans") == 2, ingest_resp
        print(f"✔ Ingested run {run_id}: {ingest_resp}")

        req = urllib.request.Request(f"{BASE_URL}/v1/runs/{run_id}/tree")
        with urllib.request.urlopen(req, timeout=5.0) as tree_resp:
            tree_data = json.loads(tree_resp.read().decode("utf-8"))
        assert len(tree_data) == 1 and len(tree_data[0].get("children", [])) == 1, tree_data
        print(f"✔ Fetched run tree for {run_id} ({len(tree_data)} root, 1 child)")

        code, suite = _http_json(
            "POST",
            "/v1/suite-runs",
            {"project": "docker-smoke", "name": "smoke-suite", "mode": "live"},
        )
        assert code == 201 and "id" in suite, suite
        suite_id = str(suite["id"])
        _http_json(
            "POST",
            f"/v1/suite-runs/{suite_id}/results",
            {
                "results": [
                    {
                        "test_name": "test_smoke",
                        "node_id": "smoke::test_smoke",
                        "status": "passed",
                        "duration_ms": 42.0,
                        "assertions": [
                            {"name": "called", "passed": True, "message": "ok", "step_indices": [0]}
                        ],
                        "divergences": [],
                        "run_id": run_id,
                    }
                ]
            },
        )
        _http_json("PATCH", f"/v1/suite-runs/{suite_id}", {})
        _, fetched_suite = _http_json("GET", f"/v1/suite-runs/{suite_id}")
        assert fetched_suite.get("status") == "passed" and fetched_suite.get("passed") == 1, (
            fetched_suite
        )
        print(f"✔ Verified suite run {suite_id} (status=passed, total_tests=1)")
        return 0
    except Exception as exc:
        print(f"✘ Docker smoke failed: {exc}", file=sys.stderr)
        return 1
    finally:
        down_rc = _run_compose(["down"])
        if down_rc != 0:
            print(f"Warning: docker compose down returned {down_rc}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
