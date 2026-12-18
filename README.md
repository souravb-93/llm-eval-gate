# llm-eval-gate

A pytest plugin and GitHub Action that **fails a pull request when LLM output quality drops**.

Unit tests tell you the code still runs. They don't tell you the answers got worse. This turns
LLM-as-judge scores into a gate: you set limits per metric, and the build fails when the average
falls, when one case falls too far, or when quality drops against the last accepted run.

## How it works
1. Your tests call your app and have a judge score each answer (0 to 1). They record the score
   with the `eval_gate` fixture. Every test can pass on its own.
2. When the session ends, the plugin checks all scores against `eval.toml` and, optionally, a
   baseline from an earlier accepted run.
3. If any limit is broken, **the run fails** and the summary says which limit and which cases.

```python
from llm_eval_gate import LLMJudge


def test_helpfulness(eval_gate):
    judge = LLMJudge(my_model_call, "The answer resolves the customer's question.", samples=3)
    verdict = judge.score(question, my_app(question))
    eval_gate.record(question, "helpfulness", verdict.value, verdict.reason)
```

`my_model_call` is any function that takes a prompt and returns text, so it works with any
provider. A DeepEval metric can be used instead: `deepeval_scorer(GEval(...))` (`pip install
"llm-eval-gate[deepeval]"`).

```toml
# eval.toml: every key is optional
[helpfulness]
min_mean = 0.80        # average over all cases
min_each = 0.50        # no single case lower than this
min_pass_rate = 0.80   # share of cases at or above pass_mark
pass_mark = 0.70
max_regression = 0.05  # may not fall more than this below the baseline
```

```
pytest tests/evals --eval-thresholds eval.toml --eval-baseline baseline.json
  --eval-report summary.md --eval-scores-out scores.json [--eval-update-baseline]
```
`--eval-update-baseline` writes the new means, but only when the gate passed, so a bad run can
never become the standard. `llm-eval-gate check scores.json --thresholds eval.toml` applies the
same rules to a saved scores file.

## GitHub Action
```yaml
- uses: actions/checkout@v4
- uses: souravb-93/llm-eval-gate@main
  with:
    pytest-args: tests/evals
    thresholds: eval.toml
    baseline: eval-baseline.json
    install: pip install -e ".[test]"
```
The table of scores goes to the job summary and the scores file is kept as an artifact.

## Design choices
- **The gate fails the run even if every test passed.** A quality drop is not a test failure,
  and it should not need a hand-written assert in each test.
- **A judge error is a failure, never a skipped case.** An unparseable reply counts against the
  gate, so a broken judge cannot make the numbers look better.
- **A missing metric fails.** If a metric has limits but nothing scored it, the gate fails.
- **Same-family judges are refused on request.** `assert_independent(generator, judge)` raises
  when both are the same model family, because models grade their own family too kindly.
- **Judge text is treated as data.** The prompt frames the output being graded as material to
  judge, not instructions, and the reply is parsed strictly. Several samples are reduced to the
  median so one wild answer does not move the score.

## Status: what is and is not verified
- Verified: 24 tests pass locally (thresholds, baseline, judge parsing, and real pytest runs
  inside pytest through `pytester`, including the failing exit code). Lint is clean.
- Verified on GitHub Actions: the test matrix (Python 3.11, 3.12, 3.13) passes, and the
  `gate-example` job runs this repository's own composite action end to end against
  `examples/` on an Ubuntu runner: it installs the package, runs pytest with the plugin, passes
  the gate and uploads the scores artifact.
- **Not verified:** no real LLM judge was called: the tests and the example use a stand-in model,
  so judge quality and cost are unmeasured. The DeepEval adapter is tested with a stub metric
  that has the shape of a DeepEval metric, not with a real `GEval` call. The action has not been
  tried on a pull request that *fails* the gate in a real repository (the plugin's failing exit
  code is tested through pytest, not through the action).
- Not built: a pull request comment (the job summary is used instead), per-case history, and
  statistical tests for "is this drop real or noise". With few cases and a noisy judge, set
  `samples` above 1 and leave a margin in `max_regression`.

## Development
```
pip install -e ".[dev]"
ruff check . && pytest
```
MIT licensed.
