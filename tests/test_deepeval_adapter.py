import pytest

pytest.importorskip("deepeval")

from llm_eval_gate.deepeval_adapter import deepeval_scorer  # noqa: E402


class StubMetric:
    """Has the shape of a DeepEval metric: measure(test_case), then .score and .reason."""

    def __init__(self) -> None:
        self.seen = None
        self.score = 0.0
        self.reason = ""

    def measure(self, test_case) -> float:  # type: ignore[no-untyped-def]
        self.seen = test_case
        self.score, self.reason = 0.75, "mostly right"
        return self.score


def test_wraps_a_deepeval_metric() -> None:
    metric = StubMetric()
    verdict = deepeval_scorer(metric)("what is 2+2?", "4", "4")
    assert (verdict.value, verdict.reason) == (0.75, "mostly right")
    assert metric.seen.input == "what is 2+2?" and metric.seen.actual_output == "4"
