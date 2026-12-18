"""Check a saved scores file outside pytest:

llm-eval-gate check scores.json --thresholds eval.toml [--baseline baseline.json]
"""

from __future__ import annotations

import argparse
import sys

from llm_eval_gate.gate import Gate, load_baseline, load_thresholds
from llm_eval_gate.report import markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-eval-gate")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="apply thresholds to a scores file")
    check.add_argument("scores")
    check.add_argument("--thresholds", required=True)
    check.add_argument("--baseline")
    args = parser.parse_args(argv)

    gate = Gate.load(args.scores)
    result = gate.check(load_thresholds(args.thresholds), load_baseline(args.baseline))
    sys.stdout.write(markdown(result, gate))
    return 0 if result.passed else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
