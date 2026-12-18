"""Scores, thresholds and the pass/fail decision. No model calls and no pytest here."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]


@dataclass(frozen=True)
class Score:
    case: str
    metric: str
    value: float  # 0.0 (worst) to 1.0 (best)
    reason: str = ""
    error: bool = False  # the judge could not score this case; counts as a failure


@dataclass(frozen=True)
class Threshold:
    """What one metric must satisfy. Every field left as None is not checked."""

    min_mean: float | None = None  # average over all cases
    min_each: float | None = None  # no single case may be lower
    min_pass_rate: float | None = None  # share of cases at or above `pass_mark`
    pass_mark: float = 0.5
    max_regression: float | None = None  # allowed drop in the mean against the baseline

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Threshold:
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown threshold keys: {sorted(unknown)}")
        for key, value in data.items():
            if not isinstance(value, int | float) or isinstance(value, bool):
                raise ValueError(f"threshold {key} must be a number")
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"threshold {key} must be between 0 and 1")
        return cls(**data)


@dataclass
class MetricStats:
    metric: str
    n: int
    mean: float
    lowest: float
    pass_rate: float
    errors: int
    baseline: float | None = None


@dataclass
class GateResult:
    stats: dict[str, MetricStats]
    violations: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.violations


def load_thresholds(path: str | Path) -> dict[str, Threshold]:
    """Read thresholds from a .toml or .json file: {metric: {min_mean: 0.8, ...}}."""
    p = Path(path)
    raw = p.read_bytes()
    if p.suffix == ".toml":
        if tomllib is None:  # pragma: no cover
            raise RuntimeError("TOML needs Python 3.11 or newer")
        data = tomllib.loads(raw.decode("utf-8"))
    else:
        data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("thresholds must map metric names to settings")
    return {name: Threshold.from_dict(settings) for name, settings in data.items()}


def load_baseline(path: str | Path | None) -> dict[str, float]:
    """The mean per metric from an earlier accepted run. A missing file means no baseline."""
    if path is None or not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(k): float(v) for k, v in data.items()}


class Gate:
    """Collects scores during a test session and decides at the end."""

    def __init__(self) -> None:
        self.scores: list[Score] = []

    def record(self, case: str, metric: str, value: float, reason: str = "") -> Score:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"score for {case}/{metric} must be between 0 and 1, got {value}")
        score = Score(case, metric, float(value), reason)
        self.scores.append(score)
        return score

    def record_error(self, case: str, metric: str, reason: str) -> Score:
        score = Score(case, metric, 0.0, reason, error=True)
        self.scores.append(score)
        return score

    def stats(self, thresholds: dict[str, Threshold]) -> dict[str, MetricStats]:
        out: dict[str, MetricStats] = {}
        for metric in sorted({s.metric for s in self.scores}):
            rows = [s for s in self.scores if s.metric == metric]
            mark = thresholds[metric].pass_mark if metric in thresholds else 0.5
            out[metric] = MetricStats(
                metric=metric,
                n=len(rows),
                mean=fmean(r.value for r in rows),
                lowest=min(r.value for r in rows),
                pass_rate=sum(r.value >= mark and not r.error for r in rows) / len(rows),
                errors=sum(r.error for r in rows),
            )
        return out

    def check(
        self, thresholds: dict[str, Threshold], baseline: dict[str, float] | None = None
    ) -> GateResult:
        baseline = baseline or {}
        stats = self.stats(thresholds)
        result = GateResult(stats)
        for metric in thresholds:
            if metric not in stats:
                result.violations.append(f"{metric}: no cases were scored")
        for metric, st in stats.items():
            st.baseline = baseline.get(metric)
            if st.errors:
                result.violations.append(f"{metric}: {st.errors} case(s) could not be judged")
            limit = thresholds.get(metric)
            if limit is None:
                continue
            if limit.min_mean is not None and st.mean < limit.min_mean:
                result.violations.append(
                    f"{metric}: mean {st.mean:.3f} is below the minimum {limit.min_mean:.3f}"
                )
            if limit.min_each is not None and st.lowest < limit.min_each:
                worst = min((s for s in self.scores if s.metric == metric), key=lambda s: s.value)
                result.violations.append(
                    f"{metric}: case {worst.case!r} scored {worst.value:.3f}, "
                    f"below {limit.min_each:.3f}"
                )
            if limit.min_pass_rate is not None and st.pass_rate < limit.min_pass_rate:
                result.violations.append(
                    f"{metric}: pass rate {st.pass_rate:.0%} is below {limit.min_pass_rate:.0%}"
                )
            if limit.max_regression is not None and st.baseline is not None:
                if st.mean < st.baseline - limit.max_regression:
                    result.violations.append(
                        f"{metric}: mean fell {st.baseline - st.mean:.3f} from the baseline "
                        f"{st.baseline:.3f} (allowed {limit.max_regression:.3f})"
                    )
        return result

    def dump(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps([asdict(s) for s in self.scores], indent=1), "utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Gate:
        gate = cls()
        for row in json.loads(Path(path).read_text(encoding="utf-8")):
            gate.scores.append(Score(**row))
        return gate
