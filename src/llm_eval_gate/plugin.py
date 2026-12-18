"""The pytest plugin.

    pytest --eval-thresholds eval.toml --eval-baseline baseline.json --eval-report summary.md

Tests record scores through the `eval_gate` fixture. When the session ends the gate is checked
against the thresholds and the baseline, and the run fails if any limit is broken, even though
every individual test passed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_eval_gate.gate import Gate, GateResult, Threshold, load_baseline, load_thresholds
from llm_eval_gate.report import markdown

_KEY = pytest.StashKey[Gate]()
_RESULT = pytest.StashKey[GateResult]()


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("llm-eval-gate")
    group.addoption("--eval-thresholds", help="TOML or JSON file of per-metric limits")
    group.addoption("--eval-baseline", help="JSON file of metric means from an accepted run")
    group.addoption("--eval-update-baseline", action="store_true", help="write the baseline")
    group.addoption("--eval-report", help="write a Markdown summary here")
    group.addoption("--eval-scores-out", help="write every score as JSON here")


def pytest_configure(config: pytest.Config) -> None:
    config.stash[_KEY] = Gate()
    config.addinivalue_line("markers", "llm_eval: a test that records LLM quality scores")


@pytest.fixture(scope="session")
def eval_gate(request: pytest.FixtureRequest) -> Gate:
    return request.config.stash[_KEY]


def _thresholds(config: pytest.Config) -> dict[str, Threshold]:
    path = config.getoption("--eval-thresholds")
    return load_thresholds(path) if path else {}


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    config = session.config
    gate = config.stash[_KEY]
    if not gate.scores:
        return
    baseline_path = config.getoption("--eval-baseline")
    result = gate.check(_thresholds(config), load_baseline(baseline_path))
    config.stash[_RESULT] = result
    if report := config.getoption("--eval-report"):
        with Path(report).open("a", encoding="utf-8") as fh:  # appends: $GITHUB_STEP_SUMMARY
            fh.write(markdown(result, gate))
    if out := config.getoption("--eval-scores-out"):
        gate.dump(out)
    if result.passed and config.getoption("--eval-update-baseline") and baseline_path:
        import json

        means = {m: round(s.mean, 6) for m, s in result.stats.items()}
        Path(baseline_path).write_text(json.dumps(means, indent=1, sort_keys=True), "utf-8")
    if not result.passed and exitstatus == 0:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter, config: pytest.Config
) -> None:
    result = config.stash.get(_RESULT, None)
    if result is None:
        return
    terminalreporter.section("LLM quality gate")
    for st in result.stats.values():
        terminalreporter.write_line(
            f"{st.metric}: mean {st.mean:.3f}, lowest {st.lowest:.3f}, "
            f"pass rate {st.pass_rate:.0%} over {st.n} cases"
        )
    if result.passed:
        terminalreporter.write_line("gate passed", green=True)
    else:
        for violation in result.violations:
            terminalreporter.write_line(f"GATE FAILED: {violation}", red=True)
