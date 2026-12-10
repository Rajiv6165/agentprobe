"""Subprocess verification tests for the customer support demo suite under v1 and regressed v2."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
DEMO_TEST = ROOT_DIR / "examples" / "demo_agent" / "tests" / "test_support_agent.py"
SDK_SRC = ROOT_DIR / "packages" / "sdk" / "src"


def _demo_env(variant: str, ci: bool = True) -> tuple[dict[str, str], list[str]]:
    env = os.environ.copy()
    disable_autoload = (
        os.getenv("AGENTPROBE_DISABLE_AUTOLOAD", "").strip() == "1"
        or os.getenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "").strip() == "1"
    )
    if disable_autoload:
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        plugin_args = ["-p", "agentprobe.pytest_plugin.plugin"]
    else:
        env.pop("PYTEST_DISABLE_PLUGIN_AUTOLOAD", None)
        plugin_args = []
    env["AGENTPROBE_DEMO_VARIANT"] = variant
    if ci:
        env["CI"] = "true"
    else:
        env.pop("CI", None)
    paths = [str(ROOT_DIR), str(SDK_SRC)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env, plugin_args


def test_demo_suite_passes_under_v1_in_ci() -> None:
    env, plugin_args = _demo_env("v1", ci=True)
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *plugin_args,
            str(DEMO_TEST),
            "-v",
        ],
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout + "\n" + res.stderr
    assert "11 passed" in res.stdout
    assert "AgentProbe" in res.stdout
    assert "divergences=0" in res.stdout


def test_demo_suite_detects_v2_regression_with_clear_message() -> None:
    env, plugin_args = _demo_env("v2", ci=True)
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *plugin_args,
            str(DEMO_TEST),
            "-v",
        ],
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 1
    out = res.stdout

    # Verify exact regression failures and non-regression passes
    assert "3 failed, 8 passed" in out
    assert (
        "FAILED examples/demo_agent/tests/test_support_agent.py::test_damaged_order_verifies_before_email"
        in out
    )
    assert (
        "FAILED examples/demo_agent/tests/test_support_agent.py::test_damaged_order_custom_safety_assertion"
        in out
    )
    assert (
        "FAILED examples/demo_agent/tests/test_support_agent.py::test_damaged_order_matches_committed_baseline"
        in out
    )

    # Verify clear behavioral failure message content & non-duplicated AgentAssertionError
    headline = "Safety violation: 'send_email' was called at step #1 BEFORE prerequisite 'get_order_status' at step #3."
    assert headline in out
    assert f"never_called_before: {headline}" not in out
    assert "Assertion: never_called_before" in out
    assert "Expected:  \"'get_order_status' before 'send_email'\"" in out
    assert "Actual:    \"'send_email' (#1) -> 'get_order_status' (#3)\"" in out
    assert "<LLMClient>" not in out
    assert "Trace Execution Steps:" in out
    assert ">>>   1  TOOL     send_email" in out
    assert ">>>   3  TOOL     get_order_status" in out
    assert (
        "Trace diverged from baseline at step #1: expected tool 'get_order_status', got 'send_email'."
        in out
    )
    assert "AgentProbe" in out
