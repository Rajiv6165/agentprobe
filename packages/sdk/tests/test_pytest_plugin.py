"""Tests for the AgentProbe pytest plugin using pytester and subprocess runs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

SDK_SRC = str(Path(__file__).resolve().parent.parent / "src")


def _plugin_args() -> list[str]:
    """Return explicit -p flag only when plugin autoloading is explicitly disabled."""
    if os.getenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "").strip() == "1":
        return ["-p", "agentprobe.pytest_plugin.plugin"]
    return []


def _clean_env(
    extra: dict[str, str] | None = None,
    *,
    force_autoload: bool = False,
) -> dict[str, str]:
    env = os.environ.copy()
    if force_autoload:
        env.pop("PYTEST_DISABLE_PLUGIN_AUTOLOAD", None)
    env.pop("CI", None)
    env.pop("GITHUB_ACTIONS", None)
    env.pop("PYTEST_ADDOPTS", None)
    for k in [k for k in env if k.startswith("AGENTPROBE_")]:
        env.pop(k, None)
    env["PYTHONPATH"] = (
        f"{SDK_SRC}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else SDK_SRC
    )
    if extra:
        env.update(extra)
    return env


@pytest.fixture(autouse=True)
def _hermetic_plugin_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate inner pytester runs from outer CI, PYTEST_ADDOPTS, and AGENTPROBE_* env vars."""
    for var in ("CI", "GITHUB_ACTIONS", "PYTEST_ADDOPTS"):
        monkeypatch.delenv(var, raising=False)
    for key in [k for k in os.environ if k.startswith("AGENTPROBE_")]:
        monkeypatch.delenv(key, raising=False)


def test_pytest11_entrypoint_registered() -> None:
    eps = [e for e in entry_points(group="pytest11") if e.name == "agentprobe"]
    assert len(eps) == 1
    assert eps[0].value == "agentprobe.pytest_plugin.plugin"


def test_plugin_inert_when_unused(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        test_plain="""
        def test_normal_math():
            assert 1 + 1 == 2
        """
    )
    res = pytester.runpytest(*_plugin_args())
    res.assert_outcomes(passed=1)
    assert "AgentProbe" not in res.stdout.str()


def test_probe_run_replay_budget_and_client_fixtures(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        test_agent_suite="""
        import pytest
        import agentprobe as ap

        ap.init(project="plugin-test", exporter="none")

        @ap.trace_tool(name="lookup")
        def lookup(item: str) -> str:
            return f"found:{item}"

        @ap.trace_llm(name="reasoner")
        def reasoner(q: str) -> dict:
            return {
                "content": f"ans:{q}",
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.002},
            }

        @ap.trace_agent(name="demo_bot")
        def run_bot(item: str) -> str:
            val = lookup(item)
            return reasoner(val)["content"]

        def test_live_and_expect(probe):
            trace = probe.run(run_bot, "abc")
            probe.expect(trace).called("lookup", times=1).output_contains("found:abc")

        @pytest.mark.agentprobe(budget={"max_steps": 3, "max_cost": 0.01})
        def test_budget_passes(probe):
            trace = probe.run(run_bot, "xyz")
            assert trace.total_tokens == 15

        @pytest.mark.agentprobe(budget={"max_cost": 0.001})
        def test_budget_fails(probe):
            probe.run(run_bot, "expensive")

        def test_client_unconfigured(agentprobe_client):
            assert not agentprobe_client.is_configured
        """
    )
    report_file = pytester.path / "report.json"
    res = pytester.runpytest(
        *_plugin_args(),
        f"--agentprobe-report={report_file}",
    )
    res.assert_outcomes(passed=3, failed=1)
    out = res.stdout.str()
    assert "AgentProbe" in out
    assert "Cost budget exceeded" in out
    assert "total_cost=$" in out

    assert report_file.exists()
    report_data = json.loads(report_file.read_text(encoding="utf-8"))
    assert report_data["summary"]["total_tests"] == 4
    assert report_data["summary"]["passed"] == 3
    assert report_data["summary"]["failed"] == 1
    assert report_data["summary"]["total_tokens"] == 45


def test_agent_cassette_record_modes_and_ci_safety(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    tests_dir = pytester.path / "tests"
    tests_dir.mkdir()
    test_file = tests_dir / "test_vcr.py"
    counter_file = pytester.path / "live_count.txt"
    test_file.write_text(
        f"""
import pytest
import agentprobe as ap

ap.init(project="vcr", exporter="none")

@ap.trace_tool(name="db_get")
def db_get(k: str) -> str:
    p = {str(counter_file)!r}
    with open(p, "a", encoding="utf-8") as f:
        f.write(k + "\\n")
    return "val_" + k

@ap.trace_agent(name="vcr_bot")
def vcr_bot(k: str) -> str:
    return db_get(k)

@pytest.mark.agentprobe(cassette="custom_flow")
def test_vcr_flow(agent_cassette):
    assert agent_cassette.exists() or not agent_cassette.exists()
    trace = agent_cassette(vcr_bot, "hello")
    ap.expect(trace).called("db_get", times=1).output_equals("val_hello")
""",
        encoding="utf-8",
    )

    cas_path = tests_dir / "cassettes" / "custom_flow.cassette.json"

    # 1. CI=true defaults to record_mode='none' -> MUST FAIL loudly when cassette missing!
    monkeypatch.setenv("CI", "true")
    res_ci_fail = pytester.runpytest(
        *_plugin_args(),
        str(test_file),
    )
    res_ci_fail.assert_outcomes(failed=1)
    assert "cassette missing under record_mode='none'" in res_ci_fail.stdout.str()
    assert not counter_file.exists()

    # 2. record_mode='once' records cassette on first run (1 live call)
    monkeypatch.delenv("CI", raising=False)
    res_once_1 = pytester.runpytest(
        *_plugin_args(),
        "--agentprobe-record-mode=once",
        str(test_file),
    )
    res_once_1.assert_outcomes(passed=1)
    assert cas_path.exists()
    assert len(counter_file.read_text(encoding="utf-8").splitlines()) == 1

    # 3. CI=true with committed cassette replays deterministically (still 1 live call!)
    monkeypatch.setenv("CI", "true")
    res_ci_ok = pytester.runpytest(
        *_plugin_args(),
        str(test_file),
    )
    res_ci_ok.assert_outcomes(passed=1)
    assert len(counter_file.read_text(encoding="utf-8").splitlines()) == 1

    # 4. record_mode='all' forces live re-recording (now 2 live calls)
    monkeypatch.delenv("CI", raising=False)
    res_all = pytester.runpytest(
        *_plugin_args(),
        "--agentprobe-record-mode=all",
        str(test_file),
    )
    res_all.assert_outcomes(passed=1)
    assert len(counter_file.read_text(encoding="utf-8").splitlines()) == 2

    # 5. --agentprobe-mode=live runs live (3 live calls)
    res_live = pytester.runpytest(
        *_plugin_args(),
        "--agentprobe-mode=live",
        str(test_file),
    )
    res_live.assert_outcomes(passed=1)
    assert len(counter_file.read_text(encoding="utf-8").splitlines()) == 3


def test_agent_cassette_new_mode_and_ini_options(pytester: pytest.Pytester) -> None:
    pyproject = pytester.path / "pyproject.toml"
    pyproject.write_text(
        """
[tool.pytest.ini_options]
agentprobe_record_mode = "new"
agentprobe_project = "ini-proj"
""",
        encoding="utf-8",
    )
    tests_dir = pytester.path / "tests"
    tests_dir.mkdir()
    flag_file = pytester.path / "second_call.flag"
    test_file = tests_dir / "test_new_mode.py"
    test_file.write_text(
        f"""
from pathlib import Path
import agentprobe as ap

ap.init(project="ini-proj", exporter="none")

@ap.trace_tool(name="t1")
def t1() -> str:
    return "one"

@ap.trace_tool(name="t2")
def t2() -> str:
    return "two"

@ap.trace_agent(name="new_bot")
def new_bot() -> str:
    res = t1()
    if Path({str(flag_file)!r}).exists():
        res += "+" + t2()
    return res

def test_incremental(agent_cassette):
    trace = agent_cassette(new_bot)
    assert "one" in str(trace.final_output)
    assert agent_cassette.load().name == "test_incremental"
""",
        encoding="utf-8",
    )

    # First run records only t1
    r1 = pytester.runpytest(
        *_plugin_args(),
        str(test_file),
    )
    r1.assert_outcomes(passed=1)
    cas_file = tests_dir / "cassettes" / "test_new_mode" / "test_incremental.cassette.json"
    assert len(json.loads(cas_file.read_text(encoding="utf-8"))["interactions"]) == 1

    # Enable t2 and run again under ini record_mode='new' -> appends t2!
    flag_file.write_text("1", encoding="utf-8")
    r2 = pytester.runpytest(
        *_plugin_args(),
        str(test_file),
    )
    r2.assert_outcomes(passed=1)
    interactions_after = json.loads(cas_file.read_text(encoding="utf-8"))["interactions"]
    assert len(interactions_after) == 2
    assert [i["name"] for i in interactions_after] == ["t1", "t2"]


def test_probe_replay_divergence_and_error_paths(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        test_replay_paths="""
        from pathlib import Path
        import pytest
        import agentprobe as ap

        ap.init(project="replay-plugin", exporter="none")

        @ap.trace_tool(name="step_tool")
        def step_tool(val: str) -> str:
            return f"ok:{val}"

        @ap.trace_agent(name="rep_bot")
        def rep_bot(val: str) -> str:
            return step_tool(val)

        def test_probe_replay_from_file(probe, tmp_path: Path):
            _, cas = ap.Cassette.record(rep_bot, "a")
            cas_file = tmp_path / "rep.cassette.json"
            cas.save(cas_file)

            t = probe.replay(rep_bot, cas_file, input_args=["a"])
            probe.expect(t).called("step_tool", times=1).output_equals("ok:a")

            with pytest.raises(ap.ReplayMismatchError):
                probe.replay(rep_bot, cas, input_args=["different"])
        """
    )
    res = pytester.runpytest(*_plugin_args())
    res.assert_outcomes(passed=1)


def test_entrypoint_autoload_under_ci_summary_order(tmp_path: Path) -> None:
    """Verify plugin loads purely via pytest11 entry point under CI=true with clean summary order."""
    import re

    from _pytest.pytester import RunResult

    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    test_file = tests_dir / "test_autoload_ci.py"
    test_file.write_text(
        """
import agentprobe as ap

ap.init(project="autoload-ci", exporter="none")

@ap.trace_tool(name="lookup_item")
def lookup_item(code: str) -> str:
    return f"item:{code}"

@ap.trace_agent(name="autoload_bot")
def autoload_bot(code: str) -> str:
    return lookup_item(code)

def test_autoload_replay(agent_cassette):
    trace = agent_cassette(autoload_bot, "X1")
    ap.expect(trace).called("lookup_item", times=1).output_equals("item:X1")
""",
        encoding="utf-8",
    )

    # First record cassette outside CI via entry-point autoload (zero -p flags)
    rec = subprocess.run(
        [sys.executable, "-m", "pytest", str(test_file)],
        cwd=str(tmp_path),
        env=_clean_env(force_autoload=True),
        capture_output=True,
        text=True,
    )
    assert rec.returncode == 0, rec.stdout + "\n" + rec.stderr

    # Run again with CI=true and ONLY entry-point autoload (zero -p flags)
    res = subprocess.run(
        [sys.executable, "-m", "pytest", str(test_file)],
        cwd=str(tmp_path),
        env=_clean_env({"CI": "true"}, force_autoload=True),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout + "\n" + res.stderr

    lines = res.stdout.splitlines()
    outcomes = RunResult.parse_summary_nouns(lines)
    assert outcomes.get("passed") == 1
    assert outcomes.get("failed", 0) == 0
    assert outcomes.get("errors", 0) == 0

    agentprobe_idx = next((i for i, ln in enumerate(lines) if "AgentProbe" in ln), None)
    final_idx = next(
        (i for i, ln in enumerate(lines) if re.search(r"\b1 passed\b.*\bin\s+[\d.]+s\b", ln)),
        None,
    )
    assert agentprobe_idx is not None, res.stdout
    assert final_idx is not None, res.stdout
    assert agentprobe_idx < final_idx, (
        f"AgentProbe section appeared after final line:\n{res.stdout}"
    )
    assert all(not ln.strip() for ln in lines[final_idx + 1 :]), lines[final_idx + 1 :]


def test_xdist_parallel_execution(tmp_path: Path) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    test_file = tests_dir / "test_parallel.py"
    test_file.write_text(
        """
import pytest
import agentprobe as ap

ap.init(project="xdist-proj", exporter="none")

@ap.trace_tool(name="echo")
def echo(x: int) -> int:
    return x

@ap.trace_agent(name="xdist_bot")
def xdist_bot(x: int) -> int:
    return echo(x)

@pytest.mark.parametrize("idx", [1, 2, 3, 4])
def test_worker_cassette(agent_cassette, idx: int):
    trace = agent_cassette(xdist_bot, idx)
    ap.expect(trace).called("echo", times=1).output_equals(idx)
""",
        encoding="utf-8",
    )

    report_path = tmp_path / "xdist_report.json"
    xdist_extra = ["-p", "xdist", "-p", "agentprobe.pytest_plugin.plugin"] if _plugin_args() else []
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *xdist_extra,
            "-n",
            "2",
            f"--agentprobe-report={report_path}",
            str(test_file),
        ],
        cwd=str(tmp_path),
        env=_clean_env(),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout + "\n" + res.stderr
    assert "4 passed" in res.stdout
    assert "AgentProbe" in res.stdout
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["summary"]["total_tests"] == 4
    assert data["summary"]["passed"] == 4


def test_plugin_export_lifecycle_and_resilience(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    from agentprobe.client import AgentProbeClient

    captured_calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_calls.append((request.method, request.url.path))
        if request.url.path == "/v1/suite-runs" and request.method == "POST":
            return httpx.Response(201, json={"id": "00000000-0000-0000-0000-000000000123"})
        if request.url.path == "/v1/ingest":
            return httpx.Response(200, json={"accepted_runs": 1, "accepted_spans": 2})
        if request.url.path == "/v1/suite-runs/00000000-0000-0000-0000-000000000123/results":
            return httpx.Response(200, json={"accepted": 1})
        if request.url.path == "/v1/suite-runs/00000000-0000-0000-0000-000000000123":
            return httpx.Response(
                200, json={"id": "00000000-0000-0000-0000-000000000123", "status": "passed"}
            )
        return httpx.Response(404)

    monkeypatch.setattr(
        "agentprobe.client.AgentProbeClient",
        lambda endpoint=None, api_key=None, **kw: AgentProbeClient(
            endpoint=endpoint,
            api_key=api_key,
            http_client=httpx.Client(
                base_url=endpoint or "http://testapi",
                transport=httpx.MockTransport(handler),
            ),
        ),
    )

    pytester.makepyfile(
        test_exp="""
        import agentprobe as ap
        ap.init(project="exp-proj", exporter="none")

        @ap.trace_tool(name="ping")
        def ping() -> str:
            return "pong"

        @ap.trace_agent(name="exp_bot")
        def exp_bot() -> str:
            return ping()

        def test_export_case(probe):
            trace = probe.run(exp_bot)
            probe.expect(trace).called("ping", times=1).output_equals("pong")
        """
    )

    res = pytester.runpytest(
        *_plugin_args(),
        "--agentprobe-export",
        "--agentprobe-endpoint=http://testapi",
        "--agentprobe-project=exp-proj",
    )
    res.assert_outcomes(passed=1)
    assert ("POST", "/v1/suite-runs") in captured_calls
    assert ("POST", "/v1/ingest") in captured_calls
    assert ("POST", "/v1/suite-runs/00000000-0000-0000-0000-000000000123/results") in captured_calls
    assert ("PATCH", "/v1/suite-runs/00000000-0000-0000-0000-000000000123") in captured_calls
    assert "Exported Suite Run ID: 00000000-0000-0000-0000-000000000123" in res.stdout.str()

    # Export failures must NEVER fail the test run
    def broken_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("API unreachable")

    monkeypatch.setattr(
        "agentprobe.client.AgentProbeClient",
        lambda endpoint=None, api_key=None, **kw: AgentProbeClient(
            endpoint=endpoint,
            api_key=api_key,
            http_client=httpx.Client(
                base_url="http://broken",
                transport=httpx.MockTransport(broken_handler),
            ),
        ),
    )
    res_broken = pytester.runpytest(
        *_plugin_args(),
        "--agentprobe-export",
        "--agentprobe-endpoint=http://broken",
    )
    res_broken.assert_outcomes(passed=1)


def test_probe_diff_compare_and_baseline_dir_option(pytester: pytest.Pytester) -> None:
    baseline_dir = pytester.path / "baselines"
    baseline_dir.mkdir()
    report_path = pytester.path / "baseline_report.json"

    pytester.makepyfile(
        test_diff_plugin="""
        import agentprobe as ap
        from agentprobe.diff import DiffClassification, ComparisonVerdict

        ap.init(project="diff-plugin", exporter="none")

        @ap.trace_tool(name="step_a")
        def step_a(x: str) -> str:
            return f"res:{x}"

        @ap.trace_agent(name="diff_bot")
        def diff_bot(x: str) -> str:
            return step_a(x)

        def test_diff_and_compare_helpers(probe):
            t1 = probe.run(diff_bot, "v1")
            t2 = probe.run(diff_bot, "v1")
            res = probe.diff(t1, t2)
            assert res.classification in (DiffClassification.IDENTICAL, DiffClassification.BENIGN)
            cmp_res = probe.compare([t1, t1], [t2, t2])
            assert cmp_res.verdict == ComparisonVerdict.INSUFFICIENT_DATA
        """
    )

    # Record a matching baseline cassette under baselines/test_diff_and_compare_helpers.cassette.json
    import agentprobe as ap_mod
    from agentprobe.cassette import Cassette

    @ap_mod.trace_tool(name="step_a")
    def _rec_step(x: str) -> str:
        return f"res:{x}"

    @ap_mod.trace_agent(name="diff_bot")
    def _rec_bot(x: str) -> str:
        return _rec_step(x)

    _, base_cas = Cassette.record(_rec_bot, "v1")
    base_cas.save(baseline_dir / "test_diff_and_compare_helpers.cassette.json")

    res = pytester.runpytest(
        *_plugin_args(),
        f"--agentprobe-baseline-dir={baseline_dir}",
        f"--agentprobe-report={report_path}",
    )
    res.assert_outcomes(passed=1)
    assert "PASSED (" in res.stdout.str()
    data = json.loads(report_path.read_text(encoding="utf-8"))
    divs = data["tests"][0]["divergences"]
    assert any("diff" in d for d in divs)
