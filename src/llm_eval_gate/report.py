"""A Markdown summary for the GitHub Actions job page and for pull request comments."""

from __future__ import annotations

from llm_eval_gate.gate import Gate, GateResult


def markdown(result: GateResult, gate: Gate) -> str:
    status = "passed" if result.passed else "FAILED"
    lines = [
        f"## LLM quality gate: {status}",
        "",
        "| metric | cases | mean | lowest | pass rate | baseline | change |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for st in result.stats.values():
        base = "-" if st.baseline is None else f"{st.baseline:.3f}"
        delta = "-" if st.baseline is None else f"{st.mean - st.baseline:+.3f}"
        lines.append(
            f"| {st.metric} | {st.n} | {st.mean:.3f} | {st.lowest:.3f} | {st.pass_rate:.0%} "
            f"| {base} | {delta} |"
        )
    if result.violations:
        lines += ["", "### Why it failed", *[f"- {v}" for v in result.violations]]
        worst = sorted(gate.scores, key=lambda s: s.value)[:5]
        lines += ["", "### Lowest scoring cases"]
        lines += [
            f"- `{s.case}` ({s.metric}) {s.value:.2f}: {s.reason or 'no reason given'}"
            for s in worst
        ]
    return "\n".join(lines) + "\n"
