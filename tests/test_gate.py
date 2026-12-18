import json
from pathlib import Path

import pytest

from llm_eval_gate import Gate, Threshold, load_baseline, load_thresholds
from llm_eval_gate.cli import main
from llm_eval_gate.report import markdown


def gate_with(values: list[float], metric: str = "faithfulness") -> Gate:
    gate = Gate()
    for i, v in enumerate(values):
        gate.record(f"case{i}", metric, v, f"reason {i}")
    return gate


def test_passes_when_every_limit_is_met() -> None:
    gate = gate_with([0.9, 0.8, 0.85])
    limits = {"faithfulness": Threshold(min_mean=0.8, min_each=0.7, min_pass_rate=1.0)}
    assert gate.check(limits).passed


def test_each_limit_fails_on_its_own() -> None:
    gate = gate_with([0.9, 0.2, 0.9])
    result = gate.check({"faithfulness": Threshold(min_mean=0.9)})
    assert "mean 0.667" in result.violations[0]
    result = gate.check({"faithfulness": Threshold(min_each=0.5)})
    assert "case1" in result.violations[0]
    result = gate.check({"faithfulness": Threshold(min_pass_rate=0.9)})
    assert "pass rate 67%" in result.violations[0]


def test_regression_against_baseline() -> None:
    gate = gate_with([0.7, 0.7])
    limits = {"faithfulness": Threshold(max_regression=0.05)}
    assert not gate.check(limits, {"faithfulness": 0.8}).passed
    assert gate.check(limits, {"faithfulness": 0.74}).passed
    assert gate.check(limits, {}).passed  # nothing to compare with yet


def test_a_metric_with_a_limit_but_no_scores_fails() -> None:
    result = Gate().check({"faithfulness": Threshold(min_mean=0.5)})
    assert result.violations == ["faithfulness: no cases were scored"]


def test_judge_errors_fail_the_gate_even_with_no_limits() -> None:
    gate = gate_with([0.9])
    gate.record_error("bad", "faithfulness", "judge replied with prose")
    result = gate.check({})
    assert not result.passed and "could not be judged" in result.violations[0]


def test_scores_must_be_between_zero_and_one() -> None:
    with pytest.raises(ValueError):
        Gate().record("c", "m", 1.5)


def test_thresholds_load_from_toml_and_json_and_reject_mistakes(tmp_path: Path) -> None:
    toml = tmp_path / "eval.toml"
    toml.write_text("[faithfulness]\nmin_mean = 0.8\n", encoding="utf-8")
    assert load_thresholds(toml)["faithfulness"].min_mean == 0.8
    js = tmp_path / "eval.json"
    js.write_text(json.dumps({"x": {"min_each": 0.1}}), encoding="utf-8")
    assert load_thresholds(js)["x"].min_each == 0.1
    js.write_text(json.dumps({"x": {"min_mena": 0.1}}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        load_thresholds(js)
    js.write_text(json.dumps({"x": {"min_mean": 80}}), encoding="utf-8")
    with pytest.raises(ValueError, match="between 0 and 1"):
        load_thresholds(js)


def test_missing_baseline_file_means_no_baseline(tmp_path: Path) -> None:
    assert load_baseline(tmp_path / "none.json") == {}
    assert load_baseline(None) == {}


def test_report_lists_why_and_the_worst_cases() -> None:
    gate = gate_with([0.9, 0.1])
    result = gate.check({"faithfulness": Threshold(min_mean=0.8)}, {"faithfulness": 0.9})
    text = markdown(result, gate)
    assert "FAILED" in text and "Why it failed" in text and "`case1`" in text and "-0.400" in text


def test_cli_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    scores = tmp_path / "scores.json"
    gate_with([0.9, 0.3]).dump(scores)
    limits = tmp_path / "t.json"
    limits.write_text(json.dumps({"faithfulness": {"min_mean": 0.8}}), encoding="utf-8")
    assert main(["check", str(scores), "--thresholds", str(limits)]) == 1
    assert "FAILED" in capsys.readouterr().out
    limits.write_text(json.dumps({"faithfulness": {"min_mean": 0.5}}), encoding="utf-8")
    assert main(["check", str(scores), "--thresholds", str(limits)]) == 0
