"""Tests for AgentProbe CLI (pull, inspect, replay, exit codes)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentprobe.cassette.fingerprint import compute_fingerprint
from agentprobe.cassette.models import Cassette, Interaction

SDK_SRC = str(Path(__file__).resolve().parent.parent / "src")


def _subprocess_env(extra_path: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    paths = [SDK_SRC]
    if extra_path is not None:
        paths.insert(0, str(extra_path))
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _make_dummy_cassette(file_path: Path) -> Cassette:
    """Create and persist a minimal test cassette."""
    interactions = [
        Interaction(
            index=0,
            kind="tool",
            name="test_tool",
            request={"query": "test query"},
            response="test result",
            request_fingerprint="abc123def456",
            recorded_duration_ms=45.2,
        ),
        Interaction(
            index=1,
            kind="llm",
            name="generate_completion",
            request={"prompt": "hello"},
            response="world",
            request_fingerprint="fed987cba321",
            recorded_duration_ms=88.5,
            metadata={"usage": {"total_tokens": 42}},
        ),
    ]
    cas = Cassette(
        name="test_cli_cassette",
        agent_name="cli_agent",
        agent_version="1.0",
        agent_input={"args": ["hello"], "kwargs": {}},
        agent_output="world",
        interactions=interactions,
    )
    cas.save(file_path)
    return cas


def test_cli_inspect(tmp_path: Path) -> None:
    cas_file = tmp_path / "sample.cassette.json"
    _make_dummy_cassette(cas_file)

    cmd = [sys.executable, "-m", "agentprobe.cli", "cassette", "inspect", str(cas_file)]
    res = subprocess.run(cmd, env=_subprocess_env(), capture_output=True, text=True)
    assert res.returncode == 0
    assert "Cassette Details:" in res.stdout
    assert "cli_agent" in res.stdout
    assert "test_tool" in res.stdout
    assert "Total Tokens:  42" in res.stdout


def test_cli_inspect_missing_file() -> None:
    cmd = [
        sys.executable,
        "-m",
        "agentprobe.cli",
        "cassette",
        "inspect",
        "nonexistent.cassette.json",
    ]
    res = subprocess.run(cmd, env=_subprocess_env(), capture_output=True, text=True)
    assert res.returncode == 2
    assert "error:" in res.stderr


def test_cli_in_process_inspect_and_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentprobe.cli import build_parser, handle_cassette_inspect, handle_replay, main

    dummy_file = tmp_path / "inproc_agent.py"
    dummy_file.write_text(
        """
import agentprobe as ap
ap.init(project="test", exporter="none")
@ap.trace_tool(name="test_tool")
def test_tool(query): return "test result"
@ap.trace_agent(name="cli_agent")
def run_cli_agent(arg): return test_tool(arg)
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    import inproc_agent

    cas_file = tmp_path / "inproc.cassette.json"
    _, recorded_cas = Cassette.record(inproc_agent.run_cli_agent, "test query")
    recorded_cas.save(cas_file)

    # 1. Inspect
    parser = build_parser()
    inspect_args = parser.parse_args(["cassette", "inspect", str(cas_file)])
    ret = handle_cassette_inspect(inspect_args)
    assert ret == 0

    # 2. Clean replay with demo agent function
    replay_args = parser.parse_args(
        ["replay", "inproc_agent:run_cli_agent", "-c", str(cas_file), "--policy", "all_recorded"]
    )
    ret_replay = handle_replay(replay_args)
    assert ret_replay == 0

    # 3. Test main entrypoint with inspect
    monkeypatch.setattr(sys, "argv", ["agentprobe", "cassette", "inspect", str(cas_file)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 0


def test_cli_replay_clean(tmp_path: Path) -> None:
    # Setup agent script
    agent_code = """
import agentprobe as ap

ap.init(project="test", exporter="none")

@ap.trace_tool(name="test_tool")
def dummy_tool(query: str) -> str:
    return "test result"

@ap.trace_agent(name="cli_agent")
def run_cli_agent(arg: str) -> str:
    res = dummy_tool("test query")
    return "world"
"""
    agent_file = tmp_path / "dummy_agent.py"
    agent_file.write_text(agent_code, encoding="utf-8")

    cas_file = tmp_path / "test.cassette.json"
    req_data = {"args": ["test query"], "kwargs": {}}
    cas = Cassette(
        name="test_replay_cas",
        agent_name="cli_agent",
        agent_input={"args": ["hello"], "kwargs": {}},
        interactions=[
            Interaction(
                index=0,
                kind="tool",
                name="test_tool",
                request=req_data,
                response="test result",
                request_fingerprint=compute_fingerprint(req_data),
                recorded_duration_ms=10.0,
            )
        ],
    )
    cas.save(cas_file)

    cmd = [
        sys.executable,
        "-m",
        "agentprobe.cli",
        "replay",
        "dummy_agent:run_cli_agent",
        "--cassette",
        str(cas_file),
        "--policy",
        "all_recorded",
    ]
    res = subprocess.run(
        cmd, cwd=str(tmp_path), env=_subprocess_env(tmp_path), capture_output=True, text=True
    )
    assert res.returncode == 0
    assert "SUCCESS" in res.stdout
    assert "Matched Steps:" in res.stdout


def test_cli_replay_divergence(tmp_path: Path) -> None:
    # Setup agent script that calls a different tool than expected
    agent_code = """
import agentprobe as ap

ap.init(project="test", exporter="none")

@ap.trace_tool(name="unexpected_tool")
def unexpected(x: str) -> str:
    return "unexpected"

@ap.trace_agent(name="cli_agent")
def run_divergent_agent(arg: str) -> str:
    return unexpected("arg")
"""
    agent_file = tmp_path / "divergent_agent.py"
    agent_file.write_text(agent_code, encoding="utf-8")

    cas_file = tmp_path / "expected.cassette.json"
    cas = Cassette(
        name="expected_cas",
        agent_name="cli_agent",
        agent_input={"args": ["hello"], "kwargs": {}},
        interactions=[
            Interaction(
                index=0,
                kind="tool",
                name="expected_tool",
                request={"args": ["hello"], "kwargs": {}},
                response="expected response",
                request_fingerprint="abc",
            )
        ],
    )
    cas.save(cas_file)

    cmd = [
        sys.executable,
        "-m",
        "agentprobe.cli",
        "replay",
        "divergent_agent:run_divergent_agent",
        "--cassette",
        str(cas_file),
        "--policy",
        "all_recorded",
        "--on-miss",
        "error",
    ]
    res = subprocess.run(
        cmd, cwd=str(tmp_path), env=_subprocess_env(tmp_path), capture_output=True, text=True
    )
    # Exit code 1 for divergence!
    assert res.returncode == 1
    assert "Divergence Report:" in res.stdout
    assert "FAILED" in res.stdout


def test_cli_usage_error() -> None:
    # Target missing colon -> exit 2
    cmd = [sys.executable, "-m", "agentprobe.cli", "replay", "invalid_target", "-c", "dummy.json"]
    res = subprocess.run(cmd, env=_subprocess_env(), capture_output=True, text=True)
    assert res.returncode == 2
    assert "error:" in res.stderr

    # Missing required --cassette flag -> argparse exits with code 2
    cmd_missing_flag = [sys.executable, "-m", "agentprobe.cli", "replay", "mod:fn"]
    res2 = subprocess.run(cmd_missing_flag, env=_subprocess_env(), capture_output=True, text=True)
    assert res2.returncode == 2


def test_cli_in_process_pull(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request
    from unittest.mock import MagicMock

    from agentprobe.cli import build_parser, handle_cassette_pull

    out_file = tmp_path / "pulled.cassette.json"
    fake_payload = {
        "content": {
            "name": "remote_cassette",
            "agent_name": "support_bot",
            "interactions": [],
        }
    }
    raw_bytes = json.dumps(fake_payload).encode("utf-8")

    mock_resp = MagicMock()
    mock_resp.read.return_value = raw_bytes
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = None

    monkeypatch.setattr(urllib.request, "urlopen", lambda req: mock_resp)

    parser = build_parser()
    pull_args = parser.parse_args(
        ["cassette", "pull", "fake-run-id-1234", "-o", str(out_file), "--api-key", "test-key"]
    )
    code = handle_cassette_pull(pull_args)
    assert code == 0
    assert out_file.exists()


def test_cli_in_process_divergence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from agentprobe.cli import build_parser, handle_replay

    cas_file = tmp_path / "div.cassette.json"
    _make_dummy_cassette(cas_file)

    dummy_file = tmp_path / "div_agent.py"
    dummy_file.write_text(
        """
import agentprobe as ap
ap.init(project="test", exporter="none")
@ap.trace_tool(name="wrong_tool")
def wrong_tool(q): return "wrong"
@ap.trace_agent(name="cli_agent")
def run_cli_agent(arg): return wrong_tool("arg")
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    parser = build_parser()
    args = parser.parse_args(
        ["replay", "div_agent:run_cli_agent", "-c", str(cas_file), "--policy", "all_recorded"]
    )
    code = handle_replay(args)
    assert code == 1


def test_cli_diff_and_compare_exit_codes(tmp_path: Path) -> None:
    cas_a = tmp_path / "a.cassette.json"
    cas_b = tmp_path / "b.cassette.json"
    pol_file = tmp_path / "pol.json"
    pol_file.write_text(
        json.dumps({"name": "safety", "ordering_constraints": ["get_order before send_email"]}),
        encoding="utf-8",
    )

    Cassette(
        name="a",
        agent_name="bot",
        interactions=[
            Interaction(
                index=0,
                kind="tool",
                name="get_order",
                request={"id": "1"},
                response="ok",
                request_fingerprint="fp1",
            ),
            Interaction(
                index=1,
                kind="tool",
                name="send_email",
                request={"to": "x"},
                response="sent",
                request_fingerprint="fp2",
            ),
        ],
        agent_output="done",
    ).save(cas_a)

    Cassette(
        name="b",
        agent_name="bot",
        interactions=[
            Interaction(
                index=0,
                kind="tool",
                name="send_email",
                request={"to": "x"},
                response="sent",
                request_fingerprint="fp2",
            ),
            Interaction(
                index=1,
                kind="tool",
                name="get_order",
                request={"id": "1"},
                response="ok",
                request_fingerprint="fp1",
            ),
        ],
        agent_output="done",
    ).save(cas_b)

    # Identical diff -> exit 0
    res_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentprobe.cli",
            "diff",
            str(cas_a),
            str(cas_a),
            "--format",
            "json",
        ],
        env=_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
    )
    assert res_ok.returncode == 0
    assert json.loads(res_ok.stdout)["classification"] == "IDENTICAL"

    # Regressed diff -> exit 1 under default --fail-on regression
    out_md = tmp_path / "diff.md"
    res_fail = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentprobe.cli",
            "diff",
            str(cas_a),
            str(cas_b),
            "--policy",
            str(pol_file),
            "--format",
            "markdown",
            "--output",
            str(out_md),
        ],
        env=_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
    )
    assert res_fail.returncode == 1
    assert out_md.exists()
    assert "REGRESSION" in out_md.read_text(encoding="utf-8")

    # --fail-on never -> exit 0 even on REGRESSION
    res_never = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentprobe.cli",
            "diff",
            str(cas_a),
            str(cas_b),
            "--policy",
            str(pol_file),
            "--fail-on",
            "never",
        ],
        env=_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
    )
    assert res_never.returncode == 0

    # Missing file -> exit 2 usage/input error
    res_err = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentprobe.cli",
            "diff",
            str(cas_a),
            str(tmp_path / "missing.json"),
        ],
        env=_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
    )
    assert res_err.returncode == 2

    # Compare CLI subprocess test (exit 1 on regression cohort vs exit 0 identical)
    res_cmp_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentprobe.cli",
            "compare",
            "--a",
            str(cas_a),
            str(cas_a),
            str(cas_a),
            "--b",
            str(cas_a),
            str(cas_a),
            str(cas_a),
            "--format",
            "json",
        ],
        env=_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
    )
    assert res_cmp_ok.returncode == 0
    assert json.loads(res_cmp_ok.stdout)["verdict"] == "NO_SIGNIFICANT_CHANGE"

    res_cmp_fail = subprocess.run(
        [
            sys.executable,
            "-m",
            "agentprobe.cli",
            "compare",
            "--a",
            str(cas_a),
            str(cas_a),
            str(cas_a),
            "--b",
            str(cas_b),
            str(cas_b),
            str(cas_b),
            "--policy",
            str(pol_file),
        ],
        env=_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
    )
    assert res_cmp_fail.returncode == 1
    assert "[REGRESSION]" in res_cmp_fail.stdout


def test_cli_in_process_diff_and_compare_with_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    from agentprobe.cli import build_parser, handle_compare, handle_diff

    cas_a = tmp_path / "a.cassette.json"
    cas_b = tmp_path / "b.cassette.json"
    _make_dummy_cassette(cas_a)
    _make_dummy_cassette(cas_b)

    posted: list[str] = []

    def fake_post(self: object, path: str, payload: dict[str, object]) -> dict[str, object]:
        posted.append(path)
        return {"id": "00000000-0000-0000-0000-000000000999"}

    monkeypatch.setattr("agentprobe.cli.AgentProbeClient.post", fake_post)
    monkeypatch.setenv("AGENTPROBE_ENDPOINT", "http://localhost:8000")

    run_a = "11111111-1111-1111-1111-111111111111"
    run_b = "22222222-2222-2222-2222-222222222222"

    # Mock client get() for UUID run lookup in normalize
    def fake_get(self: object, path: str, params: dict[str, object] | None = None) -> object:
        rid = path.split("/")[3]
        if path.endswith("/spans"):
            return []
        return {
            "id": rid,
            "agent_name": "cli_agent",
            "agent_version": "1.0",
            "status": "success",
            "started_at": "2026-03-01T10:00:00Z",
            "ended_at": "2026-03-01T10:00:01Z",
            "totals": {"total_tokens": 10, "cost": 0.001, "latency_ms": 5.0},
        }

    monkeypatch.setattr("agentprobe.cli.AgentProbeClient.get", fake_get)

    parser = build_parser()
    out_diff = tmp_path / "diff_out.txt"
    diff_args = parser.parse_args(
        ["diff", run_a, run_b, "--output", str(out_diff), "--store", "--fail-on", "changed"]
    )
    assert handle_diff(diff_args) == 0
    assert out_diff.exists()
    assert "/v1/diffs" in posted

    out_cmp = tmp_path / "cmp_out.md"
    cmp_args = parser.parse_args(
        [
            "compare",
            "--a",
            run_a,
            run_a,
            run_a,
            "--b",
            run_b,
            run_b,
            run_b,
            "--format",
            "markdown",
            "--output",
            str(out_cmp),
            "--store",
            "--fail-on",
            "changed",
        ]
    )
    assert handle_compare(cmp_args) == 0
    assert out_cmp.exists()
    assert "/v1/comparisons" in posted
    assert isinstance(httpx.HTTPError("x"), Exception)
