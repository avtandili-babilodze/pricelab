"""Aggregate Monte Carlo replications into bias, RMSE and coverage, and judge them.

For a parameter with true value β and estimates b_1..b_R from R simulated markets:

    bias = mean(b_r) - β,   relative bias = bias / |β|,   RMSE = sqrt(mean((b_r - β)²)),
    coverage = share of markets whose 95% interval contains β.

An honest 95% interval contains the truth in about 95% of markets. Coverage far below 95%
means the intervals are too narrow or centred in the wrong place (bias); far above means they
are needlessly wide.

Pass criteria (PLAN 7.6), averaged over the own-price elasticities:

- a model theory expects to be unbiased passes when its mean coverage is in [0.90, 0.98] and
  its mean |relative bias| is at most 5%;
- any other model "passes" when it is visibly biased: mean |relative bias| >= 10% or mean
  coverage <= 80%.

With fewer than 50 markets both bands are widened by two Monte Carlo standard errors (of the
coverage share and of the bias), so that a small study is not failed for noise alone.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from pricelab.models.forward.terms import term_info
from pricelab.montecarlo.scenarios import EXPECTED_UNBIASED
from pricelab.montecarlo.worker import MarketOutcome
from pricelab.schema import (
    ModelId,
    MonteCarloRow,
    MonteCarloSummary,
    ValidationCheck,
    ValidationScenario,
)
from pricelab.text import count, percent

UNBIASED_REL_BIAS = 0.05
COVERAGE_BAND = (0.90, 0.98)
VISIBLE_REL_BIAS = 0.10
VISIBLE_COVERAGE = 0.80
LARGE_STUDY = 50
MIN_RUNS_TO_JUDGE = 5


@dataclass(frozen=True)
class ParameterStats:
    true_value: float
    estimates: np.ndarray
    covered: np.ndarray | None

    @property
    def n(self) -> int:
        return len(self.estimates)

    @property
    def bias(self) -> float:
        return float(self.estimates.mean() - self.true_value)

    @property
    def relative_bias(self) -> float | None:
        return self.bias / abs(self.true_value) if self.true_value != 0 else None

    @property
    def rmse(self) -> float:
        return float(np.sqrt(np.mean((self.estimates - self.true_value) ** 2)))

    @property
    def coverage(self) -> float | None:
        return float(self.covered.mean()) if self.covered is not None else None

    @property
    def bias_standard_error(self) -> float:
        return float(self.estimates.std(ddof=1) / np.sqrt(self.n)) if self.n > 1 else 0.0


def collect(
    outcomes: list[MarketOutcome],
) -> dict[tuple[ValidationScenario, ModelId, str], ParameterStats]:
    """Per (scenario, model, parameter): the estimates and coverage flags over the markets."""
    values: dict[tuple[ValidationScenario, ModelId, str], list[tuple[float, bool | None]]] = (
        defaultdict(list)
    )
    truths: dict[tuple[ValidationScenario, str], float] = {}
    for outcome in sorted(outcomes, key=lambda o: (o.scenario, o.index)):
        for term, value in outcome.truth.items():
            truths[(outcome.scenario, term)] = value
        for model_id, estimates in outcome.estimates.items():
            for term, (estimate, lo, hi) in estimates.items():
                truth = outcome.truth[term]
                covered = None if lo is None or hi is None else bool(lo <= truth <= hi)
                values[(outcome.scenario, model_id, term)].append((estimate, covered))
    stats: dict[tuple[ValidationScenario, ModelId, str], ParameterStats] = {}
    for key, rows in values.items():
        scenario, _, term = key
        flags = [c for _, c in rows]
        stats[key] = ParameterStats(
            true_value=truths[(scenario, term)],
            estimates=np.array([e for e, _ in rows], dtype=float),
            covered=None if any(f is None for f in flags) else np.array(flags, dtype=bool),
        )
    return stats


def monte_carlo_rows(
    stats: dict[tuple[ValidationScenario, ModelId, str], ParameterStats],
) -> list[MonteCarloRow]:
    rows = []
    for (scenario, model_id, term), s in stats.items():
        label, group, _ = term_info(term)
        rows.append(
            MonteCarloRow(
                scenario=scenario,
                model_id=model_id,
                parameter=term,
                label=label,
                group=group,
                true_value=s.true_value,
                mean_estimate=float(s.estimates.mean()),
                bias=s.bias,
                relative_bias=s.relative_bias,
                rmse=s.rmse,
                coverage_95=s.coverage,
                n_runs=s.n,
            )
        )
    return rows


@dataclass(frozen=True)
class Verdict:
    summary: MonteCarloSummary
    bias_limit: float
    coverage_band: tuple[float, float]


def summarise(
    stats: dict[tuple[ValidationScenario, ModelId, str], ParameterStats],
    outcomes: list[MarketOutcome],
    scenarios: list[ValidationScenario],
    models: list[ModelId],
) -> list[Verdict]:
    """One verdict per scenario and model that fitted at least once."""
    verdicts = []
    for scenario in scenarios:
        markets = [o for o in outcomes if o.scenario == scenario]
        for model_id in models:
            elasticities = [
                s
                for (sc, m, term), s in stats.items()
                if sc == scenario and m == model_id and term.startswith("elasticity:")
            ]
            n_failed = sum(model_id in o.failed for o in markets)
            n_runs = sum(model_id in o.estimates for o in markets)
            if not elasticities or n_runs == 0:
                continue
            rel = [abs(s.relative_bias) for s in elasticities if s.relative_bias is not None]
            mean_rel = float(np.mean(rel)) if rel else 0.0
            coverages = [s.coverage for s in elasticities if s.coverage is not None]
            mean_cov = float(np.mean(coverages)) if coverages else None
            expected = model_id in EXPECTED_UNBIASED[scenario]
            bias_limit, band = _tolerances(elasticities, n_runs)
            passed = _judge(expected, mean_rel, mean_cov, n_runs, bias_limit, band)
            verdicts.append(
                Verdict(
                    MonteCarloSummary(
                        scenario=scenario,
                        model_id=model_id,
                        mean_abs_relative_bias=mean_rel,
                        mean_coverage_95=mean_cov,
                        n_runs=n_runs,
                        n_failed=n_failed,
                        expected_unbiased=expected,
                        passed=passed,
                    ),
                    bias_limit,
                    band,
                )
            )
    return verdicts


def _tolerances(
    elasticities: list[ParameterStats], n_runs: int
) -> tuple[float, tuple[float, float]]:
    if n_runs >= LARGE_STUDY:
        return UNBIASED_REL_BIAS, COVERAGE_BAND
    noise = [s.bias_standard_error / abs(s.true_value) for s in elasticities if s.true_value != 0]
    bias_limit = UNBIASED_REL_BIAS + 2.0 * float(np.mean(noise) if noise else 0.0)
    n_intervals = max(n_runs * len(elasticities), 1)
    slack = 2.0 * float(np.sqrt(0.95 * 0.05 / n_intervals))
    return bias_limit, (COVERAGE_BAND[0] - slack, min(COVERAGE_BAND[1] + slack, 1.0))


def _judge(
    expected_unbiased: bool,
    mean_rel: float,
    mean_cov: float | None,
    n_runs: int,
    bias_limit: float,
    band: tuple[float, float],
) -> bool | None:
    if n_runs < MIN_RUNS_TO_JUDGE:
        return None
    if expected_unbiased:
        if mean_cov is None:
            return None
        return bool(mean_rel <= bias_limit and band[0] <= mean_cov <= band[1])
    visible = mean_rel >= VISIBLE_REL_BIAS or (
        mean_cov is not None and mean_cov <= VISIBLE_COVERAGE
    )
    return bool(visible)


def checks(verdicts: list[Verdict]) -> list[ValidationCheck]:
    out = []
    for v in verdicts:
        s = v.summary
        if s.passed is None:
            continue
        cov = "n/a" if s.mean_coverage_95 is None else percent(s.mean_coverage_95)
        bias = percent(s.mean_abs_relative_bias, 1)
        markets = count(s.n_runs, "market")
        if s.expected_unbiased:
            name = f"{s.model_id} unbiased under {s.scenario}"
            detail = (
                f"Mean |relative bias| {bias} (limit {percent(v.bias_limit, 1)}); coverage "
                f"{cov} (target {percent(v.coverage_band[0])} to {percent(v.coverage_band[1])}); "
                f"{markets}."
            )
        else:
            name = f"{s.model_id} visibly biased under {s.scenario}"
            detail = (
                f"Mean |relative bias| {bias} (visible from {percent(VISIBLE_REL_BIAS)}); "
                f"coverage {cov} (visible at or below {percent(VISIBLE_COVERAGE)}); {markets}."
            )
        if s.n_failed:
            detail += f" {count(s.n_failed, 'fit')} failed."
        out.append(ValidationCheck(name=name, passed=bool(s.passed), detail=detail))
    return out
