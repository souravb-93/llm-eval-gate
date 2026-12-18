"""Use a DeepEval metric (for example GEval) as the scorer. DeepEval is optional."""

from __future__ import annotations

from typing import Any

from llm_eval_gate.judge import Verdict


def deepeval_scorer(metric: Any) -> Any:
    """Wrap a DeepEval metric as `score(input_text, output, expected=None) -> Verdict`.

    The metric is run as `metric.measure(LLMTestCase(...))`; its `score` and `reason` are read
    back. DeepEval scores are already 0 to 1.
    """
    from deepeval.test_case import LLMTestCase

    def score(input_text: str, output: str, expected: str | None = None) -> Verdict:
        case = LLMTestCase(input=input_text, actual_output=output, expected_output=expected)
        metric.measure(case)
        return Verdict(float(metric.score), str(getattr(metric, "reason", "") or "")[:500])

    return score
