"""End to end: a real pytest run inside pytest, with the plugin loaded."""

import json
from pathlib import Path

import pytest

TEST = """
import pytest

@pytest.mark.parametrize("case,score", [("a", 0.9), ("b", {low})])
def test_quality(eval_gate, case, score):
    eval_gate.record(case, "helpfulness", score, "because")
"""


def run(pytester: pytest.Pytester, plugin_args: list[str], low: float, *extra: str):
    pytester.makepyfile(test_q=TEST.format(low=low))
    pytester.makefile(".toml", eval="[helpfulness]\nmin_mean = 0.8\n")
    return pytester.runpytest_subprocess(*plugin_args, "--eval-thresholds", "eval.toml", *extra)


def test_gate_failure_fails_the_run_though_every_test_passed(
    pytester: pytest.Pytester, plugin_args: list[str]
) -> None:
    result = run(pytester, plugin_args, 0.3)
    result.assert_outcomes(passed=2)
    assert result.ret == 1
    result.stdout.fnmatch_lines(["*GATE FAILED: helpfulness: mean 0.600*"])


def test_gate_pass_keeps_the_run_green(pytester: pytest.Pytester, plugin_args: list[str]) -> None:
    result = run(pytester, plugin_args, 0.8)
    assert result.ret == 0
    result.stdout.fnmatch_lines(["*gate passed*"])


def test_report_scores_and_baseline_are_written(
    pytester: pytest.Pytester, plugin_args: list[str]
) -> None:
    result = run(
        pytester,
        plugin_args,
        0.9,
        "--eval-report",
        "summary.md",
        "--eval-scores-out",
        "scores.json",
        "--eval-baseline",
        "base.json",
        "--eval-update-baseline",
    )
    assert result.ret == 0
    root = Path(pytester.path)
    assert "passed" in (root / "summary.md").read_text(encoding="utf-8")
    assert len(json.loads((root / "scores.json").read_text(encoding="utf-8"))) == 2
    assert json.loads((root / "base.json").read_text(encoding="utf-8")) == {"helpfulness": 0.9}


def test_baseline_is_not_overwritten_by_a_failing_run(
    pytester: pytest.Pytester, plugin_args: list[str]
) -> None:
    pytester.makefile(".json", base='{"helpfulness": 0.95}')
    result = run(
        pytester, plugin_args, 0.3, "--eval-baseline", "base.json", "--eval-update-baseline"
    )
    assert result.ret == 1
    assert json.loads((Path(pytester.path) / "base.json").read_text("utf-8")) == {
        "helpfulness": 0.95
    }


def test_a_session_that_scores_nothing_is_left_alone(
    pytester: pytest.Pytester, plugin_args: list[str]
) -> None:
    pytester.makepyfile("def test_x():\n    assert True\n")
    result = pytester.runpytest_subprocess(*plugin_args, "--eval-thresholds", "missing.toml")
    assert result.ret == 0
