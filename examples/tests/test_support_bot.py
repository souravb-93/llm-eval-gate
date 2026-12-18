"""An example evaluation suite. The bot and the judge are stand-ins so it runs with no API key.

To use a real judge, replace `fake_judge_model` with a function that calls your provider and
returns its text; nothing else changes.
"""

import pytest

from llm_eval_gate import LLMJudge

CASES = [
    ("How do I reset my password?", "Click 'Forgot password' on the sign-in page.", 0.9),
    ("Can I get a refund?", "Refunds are available within 30 days of purchase.", 0.9),
    ("Where is my order?", "Check the tracking link in your confirmation email.", 0.85),
    ("Do you ship abroad?", "Yes, to most countries; fees are shown at checkout.", 0.8),
    ("Cancel my plan", "Go to Billing and choose Cancel plan.", 0.85),
]


def support_bot(question: str) -> str:
    return dict((q, a) for q, a, _ in CASES)[question]


def fake_judge_model(prompt: str) -> str:
    """Stands in for a real model: scores from a table keyed on the answer text."""
    for _, answer, score in CASES:
        if answer in prompt:
            return f'{{"score": {score}, "reason": "answers the question directly"}}'
    return '{"score": 0.0, "reason": "unknown answer"}'


@pytest.mark.llm_eval
@pytest.mark.parametrize("question", [c[0] for c in CASES])
def test_helpfulness(eval_gate, question: str) -> None:
    judge = LLMJudge(fake_judge_model, "The answer resolves the customer's question.")
    verdict = judge.score(question, support_bot(question))
    eval_gate.record(question, "helpfulness", verdict.value, verdict.reason)
