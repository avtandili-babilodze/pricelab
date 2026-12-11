"""run_validation: truth vs. estimate, the Monte Carlo study and its pass criteria."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from pricelab.errors import NotSimulated
from pricelab.montecarlo import run_validation
from pricelab.montecarlo.summary import collect, monte_carlo_rows, summarise
from pricelab.montecarlo.validation import market_seed, validate
from pricelab.montecarlo.worker import MarketOutcome
from pricelab.progress import JobCancelled
from pricelab.schema import Dataset, SimulationConfig, ValidationConfig, ValidationResult
from pricelab.sim import simulate_market


@pytest.fixture(scope="module")
def dataset() -> Dataset:
    return simulate_market(SimulationConfig(n_products=24, n_days=200, seed=9), dataset_id="mc")


SMALL = ValidationConfig(
    n_markets=5, n_products=12, n_days=150, seed=3, scenarios=["censoring"], models=["M0", "M2"]
)


def test_real_data_is_rejected(dataset: Dataset) -> None:
    with pytest.raises(NotSimulated):
        run_validation(replace(dataset, truth=None, source="upload"), SMALL)


def test_small_study_produces_a_valid_result(dataset: Dataset) -> None:
    result = validate(dataset, SMALL, n_jobs=2)
    ValidationResult.model_validate(json.loads(result.model_dump_json()))
    assert [s.key for s in result.scenarios] == ["censoring"]
    assert {r.model_id for r in result.monte_carlo} == {"M0", "M2"}
    assert {(s.model_id, s.expected_unbiased) for s in result.summary} == {
        ("M0", False),
        ("M2", True),
    }
    for row in result.monte_carlo:
        assert (
            row.n_runs + sum(s.n_failed for s in result.summary if s.model_id == row.model_id) == 5
        )
    params = {c.parameter for c in result.single_run}
    assert {f"elasticity:{c}" for c in dataset.truth.elasticity} <= params
    m0_rows = [e for c in result.single_run for e in c.estimates if e.model_id == "M0"]
    assert m0_rows
    assert all(
        c.parameter.startswith("elasticity:")
        for c in result.single_run
        if any(e.model_id == "M0" for e in c.estimates)
    )
    assert result.explanation
    assert "simulated" in result.explanation[0]


def test_study_is_reproducible_whatever_the_process_count(dataset: Dataset) -> None:
    one = validate(dataset, SMALL, n_jobs=1)
    two = validate(dataset, SMALL, n_jobs=3)
    assert [r.model_dump() for r in one.monte_carlo] == [r.model_dump() for r in two.monte_carlo]


def test_seeds_differ_by_market_and_scenario() -> None:
    seeds = {market_seed(1, s, i) for s in ("censoring", "endogeneity") for i in range(50)}
    assert len(seeds) == 100
    assert market_seed(1, "censoring", 0) == market_seed(1, "censoring", 0)


def test_drivers_result_is_reused(dataset: Dataset) -> None:
    from pricelab.models.forward import fit_drivers
    from pricelab.schema import DriversConfig

    drivers = fit_drivers(dataset, DriversConfig(models=["M2"])).result
    result = validate(
        dataset, SMALL.model_copy(update={"models": ["M2"]}), drivers=drivers, n_jobs=1
    )
    m2 = {e.term: e.estimate for e in drivers.models[0].estimates}
    for comparison in result.single_run:
        assert comparison.estimates[0].estimate == m2[comparison.parameter]


def test_cancellation_stops_the_study(dataset: Dataset) -> None:
    def cancel(fraction: float, message: str) -> None:
        if "Monte Carlo" in message:
            raise JobCancelled

    with pytest.raises(JobCancelled):
        validate(dataset, SMALL, n_jobs=2, progress=cancel)


def test_aggregation_formulas() -> None:
    """Bias, relative bias, RMSE and coverage on hand-made outcomes."""
    outcomes = [
        MarketOutcome(
            "censoring",
            i,
            estimates={"M2": {"elasticity:A": (est, est - 0.3, est + 0.3)}},
            truth={"elasticity:A": -2.0},
        )
        for i, est in enumerate([-2.2, -1.9, -2.0, -1.5])
    ]
    stats = collect(outcomes)
    row = monte_carlo_rows(stats)[0]
    estimates = np.array([-2.2, -1.9, -2.0, -1.5])
    assert row.bias == pytest.approx(estimates.mean() + 2.0)
    assert row.relative_bias == pytest.approx((estimates.mean() + 2.0) / 2.0)
    assert row.rmse == pytest.approx(np.sqrt(np.mean((estimates + 2.0) ** 2)))
    assert row.coverage_95 == pytest.approx(0.75)  # -1.5 ± 0.3 misses -2.0
    verdict = summarise(stats, outcomes, ["censoring"], ["M2"])[0].summary
    assert verdict.n_runs == 4
    assert verdict.passed is None  # fewer than 5 markets: not judged


def test_failed_markets_are_counted_not_raised() -> None:
    outcomes = [
        MarketOutcome(
            "censoring",
            0,
            estimates={"M2": {"elasticity:A": (-2.0, -2.2, -1.8)}},
            truth={"elasticity:A": -2.0},
        ),
        MarketOutcome("censoring", 1, failed=["M2"], error="RuntimeError: boom"),
    ]
    verdict = summarise(collect(outcomes), outcomes, ["censoring"], ["M2"])[0].summary
    assert verdict.n_runs == 1
    assert verdict.n_failed == 1


@pytest.mark.slow
def test_monte_carlo_confirms_the_theory(dataset: Dataset) -> None:
    """A small-N version of the default study: every theory check passes."""
    config = ValidationConfig(n_markets=24, n_products=60, n_days=365, seed=5)
    result = validate(dataset, config)
    by_key = {(s.scenario, s.model_id): s for s in result.summary}
    for key in [("censoring", "M2"), ("censoring", "M4"), ("endogeneity", "M4")]:
        assert by_key[key].expected_unbiased
        assert by_key[key].passed, by_key[key]
    for model_id in ("M0", "M1", "M2", "M3"):
        assert by_key[("endogeneity", model_id)].passed, model_id  # visibly biased
    assert by_key[("censoring", "M0")].passed
    assert all(s.n_failed == 0 for s in result.summary)
