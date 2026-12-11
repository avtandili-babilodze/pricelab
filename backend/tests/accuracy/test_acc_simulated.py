"""The accuracy backtest with the real simulator and the real forward models (integration).

Everything here goes through `run_accuracy` exactly as the API calls it: the GLM is fitted by
`models.forward.fit_drivers` on the training cut and predicts the test window from its scenario
table. The simulator's truth gives a yardstick no real dataset has: an *oracle* that knows the
true expected demand λ_it of every product-day, including the hidden daily demand shock u_it
that no model can see. Its forecast E[min(D, S)] under the true NB(λ, θ) is the best possible
given the noise, so "WAPE within a few percent of the oracle" means the remaining error is
irreducible noise, not a modelling failure.

Tolerances. Ten 40-product markets (2,240 test product-days each) gave GLM coverages with a
market-to-market spread of 0.55 points (80%) and 0.42 points (95%), close to the binomial
standard errors of 0.85 and 0.46 points: the PIT weights of different days are nearly
independent. The fast tests allow about five of those spreads; the slow test pools the ten
markets and allows about five standard errors of the pooled mean.
"""

from __future__ import annotations

import dataclasses
import itertools
import time

import numpy as np
import pandas as pd
import pytest

from pricelab.models.accuracy import BacktestOptions, run_accuracy, run_backtest
from pricelab.models.accuracy.glm import fit_glm_with_drivers
from pricelab.models.demand import DemandModel
from pricelab.progress import ProgressFn
from pricelab.schema import (
    AccuracyConfig,
    AccuracyResult,
    Dataset,
    ForecastMetrics,
    ModelId,
    SimulationConfig,
)
from pricelab.sim import simulate_market

SMALL_MARKET = {"n_products": 40, "n_days": 450}
"""Fifteen months: a full year of training before the default eight-week test window, so the
seasonal naive can use last year and the GLM fits yearly seasonality."""


class SimulatedOracle:
    """A `DemandModel` that returns the simulator's true expected demand λ_it (with the hidden
    shock) and the true size θ. It has no parameters, so its intervals are exact."""

    def __init__(self, dataset: Dataset) -> None:
        assert dataset.true_demand is not None
        assert dataset.truth is not None
        truth = dataset.true_demand
        self.model_id: ModelId = "M2"
        self.param_names = ["none"]
        self.params = np.zeros(1)
        self.cov = np.zeros((1, 1))
        self.dispersion: float | None = dataset.truth.dispersion
        keys = pd.MultiIndex.from_arrays([truth["date"], truth["product_id"].astype(str)])
        self._mu = pd.Series(truth["expected_demand"].to_numpy(), index=keys)

    def predict_mean(self, scenario: pd.DataFrame, params: np.ndarray | None = None) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([scenario["date"], scenario["product_id"].astype(str)])
        mu = self._mu.reindex(keys).to_numpy()
        return np.tile(mu, (len(params), 1)) if params is not None and np.ndim(params) == 2 else mu

    def elasticity(self, product_id: str, params: np.ndarray | None = None) -> np.ndarray:
        return np.asarray(np.nan)

    def draw_params(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return np.zeros((n, 1))


def simulate(seed: int, **settings: object) -> Dataset:
    config = SimulationConfig(**{**SMALL_MARKET, "seed": seed, **settings})
    return simulate_market(config, dataset_id=f"acc-sim-{seed}")


def oracle_metrics(dataset: Dataset, config: AccuracyConfig) -> ForecastMetrics:
    result = run_backtest(
        dataset,
        config,
        fit_glm=lambda data, model_id, progress: SimulatedOracle(dataset),
        options=BacktestOptions(glm_draws=0),
    )
    return _by_id(result)["glm"]


def _by_id(result: AccuracyResult) -> dict[str, ForecastMetrics]:
    return {m.model_id: m for m in result.metrics}


@pytest.fixture(scope="module")
def market() -> Dataset:
    return simulate(seed=0)


@pytest.fixture(scope="module")
def result(market: Dataset) -> AccuracyResult:
    return run_accuracy(market, AccuracyConfig())


def test_the_default_config_runs_the_real_censored_glm(
    market: Dataset, result: AccuracyResult
) -> None:
    metrics = _by_id(result)
    assert metrics["glm"].label == "GLM (M2)"
    codes = {n.code for n in result.notices}
    assert not codes & {"glm_fallback", "products_skipped", "glm_parameter_draws_failed"}
    assert {m.n_test for m in result.metrics} == {SMALL_MARKET["n_products"] * 56}
    assert metrics["seasonal_naive"].label == "Seasonal naive (same weekday last year)"
    assert any("sold out" in note for note in result.notes)
    result.model_validate(result.model_dump())


def test_both_models_beat_the_seasonal_naive(result: AccuracyResult) -> None:
    metrics = _by_id(result)
    naive = metrics["seasonal_naive"].wape
    assert metrics["glm"].wape < 0.8 * naive
    assert metrics["lightgbm"].wape < 0.8 * naive
    # The GLM has the simulator's functional form, so trees should not beat it by more than noise.
    assert metrics["glm"].wape < 1.05 * metrics["lightgbm"].wape


def test_glm_is_close_to_the_oracle_that_knows_the_hidden_shock(
    market: Dataset, result: AccuracyResult
) -> None:
    glm = _by_id(result)["glm"]
    oracle = oracle_metrics(market, AccuracyConfig())
    # Over ten markets the ratio was 1.01-1.05 and the bias gap -0.3 to +2.9 points.
    assert glm.wape < 1.08 * oracle.wape
    assert abs(glm.bias - oracle.bias) < 0.05


def test_real_glm_intervals_have_nominal_coverage(market: Dataset, result: AccuracyResult) -> None:
    glm = _by_id(result)["glm"]
    assert glm.coverage_80 is not None
    assert glm.coverage_95 is not None
    assert abs(glm.coverage_80 - 0.80) < 0.03
    assert abs(glm.coverage_95 - 0.95) < 0.02
    # The same scoring applied to the true distribution: the PIT weights are exact there.
    oracle = oracle_metrics(market, AccuracyConfig())
    assert oracle.coverage_80 is not None
    assert oracle.coverage_95 is not None
    assert abs(oracle.coverage_80 - 0.80) < 0.03
    assert abs(oracle.coverage_95 - 0.95) < 0.02


def test_real_fitter_only_sees_each_training_cut(market: Dataset) -> None:
    seen: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []

    def spying_fitter(train: Dataset, model_id: ModelId, progress: ProgressFn) -> DemandModel:
        assert train.competitor_prices is not None
        model = fit_glm_with_drivers(train, model_id, progress)
        seen.append(
            (
                train.own_sales["date"].max(),
                train.competitor_prices["date"].max(),
                str(model.model_id),
            )
        )
        return model

    config = AccuracyConfig(holdout_weeks=4, rolling_origins=2)
    out = run_backtest(market, config, fit_glm=spying_fitter)
    first_cut = pd.Timestamp(out.test_start) - pd.Timedelta(days=1)
    assert seen == [
        (first_cut, first_cut, "M2"),
        (first_cut + pd.Timedelta(days=28), first_cut + pd.Timedelta(days=28), "M2"),
    ]
    assert _by_id(out)["glm"].n_test == 2 * SMALL_MARKET["n_products"] * 28


def test_m2_falls_back_to_m1_without_stock_data() -> None:
    """Without stock columns M2 cannot be fitted (fit_drivers raises): the default config must
    still work, with M1 and a notice, and its progress must never go backwards."""
    dataset = simulate(seed=2, n_products=24, n_days=200)
    plain = dataclasses.replace(
        dataset, own_sales=dataset.own_sales.drop(columns=["stock_on_hand", "stockout"])
    )
    seen: list[float] = []
    out = run_accuracy(plain, AccuracyConfig(holdout_weeks=4), progress=lambda f, m: seen.append(f))
    assert _by_id(out)["glm"].label == "GLM (M1)"
    assert {"glm_fallback", "no_stock_data"} <= {n.code for n in out.notices}
    assert all(b >= a for a, b in itertools.pairwise(seen))
    assert seen[-1] == 1.0


def test_products_the_real_glm_cannot_fit_are_left_out_of_every_model() -> None:
    """The forward models drop a product that never sold on a day with stock left (its demand
    level is not identified) and then refuse to predict it: the backtest must leave it out of
    all three models and say so, not fail."""
    dataset = simulate(seed=3, n_products=24, n_days=200)
    sales = dataset.own_sales.copy()
    silent = sales["product_id"] == sales["product_id"].iloc[0]
    sales.loc[silent, "units_sold"] = 0.0  # no sales in the training period (or after it)
    out = run_accuracy(
        dataclasses.replace(dataset, own_sales=sales), AccuracyConfig(holdout_weeks=4)
    )
    assert {m.n_test for m in out.metrics} == {23 * 28}
    skipped = next(n for n in out.notices if n.code == "products_skipped")
    assert str(sales["product_id"].iloc[0]) in skipped.message


def test_backtest_with_the_real_glm_is_deterministic() -> None:
    dataset = simulate(seed=4, n_products=24, n_days=200)
    config = AccuracyConfig(holdout_weeks=4)
    first = run_accuracy(dataset, config).model_dump(exclude={"created_at"})
    assert run_accuracy(dataset, config).model_dump(exclude={"created_at"}) == first


@pytest.mark.slow
def test_pooled_over_ten_simulated_markets() -> None:
    """Ten independent 40-product markets with the real M2 (22,400 test product-days)."""
    rows = []
    for seed in range(10):
        dataset = simulate(seed=seed)
        metrics = _by_id(run_accuracy(dataset, AccuracyConfig()))
        oracle = oracle_metrics(dataset, AccuracyConfig())
        rows.append(
            {
                "naive": metrics["seasonal_naive"].wape,
                "glm": metrics["glm"].wape,
                "lightgbm": metrics["lightgbm"].wape,
                "oracle": oracle.wape,
                "glm80": metrics["glm"].coverage_80,
                "glm95": metrics["glm"].coverage_95,
                "lgb80": metrics["lightgbm"].coverage_80,
                "lgb95": metrics["lightgbm"].coverage_95,
            }
        )
    table = pd.DataFrame(rows)
    print("\n" + table.round(4).to_string())
    assert (table["glm"] < 0.8 * table["naive"]).all()
    assert (table["lightgbm"] < 0.85 * table["naive"]).all()
    assert table["glm"].mean() < table["lightgbm"].mean()
    assert (table["glm"] < 1.08 * table["oracle"]).all()
    # Equal weights: every market has 2,240 test rows.
    assert abs(table["glm80"].mean() - 0.80) < 0.01
    assert abs(table["glm95"].mean() - 0.95) < 0.0075
    assert abs(table["lgb80"].mean() - 0.80) < 0.03
    assert abs(table["lgb95"].mean() - 0.95) < 0.03


@pytest.mark.slow
def test_default_market_report() -> None:
    """The default simulated market (200 products, 730 days, the API defaults): the numbers
    quoted in docs/learning/05-reverse-and-accuracy.md. Run with -m slow -s to see them."""
    dataset = simulate_market(SimulationConfig(), dataset_id="default")
    lines = []
    for origins in (1, 2):
        config = AccuracyConfig(rolling_origins=origins)
        start = time.perf_counter()
        out = run_accuracy(dataset, config)
        seconds = time.perf_counter() - start
        oracle = oracle_metrics(dataset, config)
        lines.append(f"rolling_origins={origins}: {seconds:.1f} s")
        for m in [
            *out.metrics,
            oracle.model_copy(update={"label": "Oracle (true demand mean and theta)"}),
        ]:
            coverage = (
                f"{100 * m.coverage_80:.1f}% / {100 * m.coverage_95:.1f}%"
                if m.coverage_80 is not None and m.coverage_95 is not None
                else "-"
            )
            lines.append(
                f"  {m.label:<42} WAPE {100 * m.wape:5.1f}%  RMSE {m.rmse:5.2f}  "
                f"MAE {m.mae:5.2f}  bias {100 * m.bias:+5.1f}%  coverage {coverage}  n {m.n_test}"
            )
        lines.append(
            "  importance: "
            + ", ".join(
                f"{f.feature} {100 * f.importance:.1f}%" for f in out.feature_importance[:6]
            )
        )
        metrics = _by_id(out)
        assert metrics["glm"].label == "GLM (M2)"
        assert metrics["glm"].wape < 0.8 * metrics["seasonal_naive"].wape
        assert metrics["lightgbm"].wape < 0.8 * metrics["seasonal_naive"].wape
        assert metrics["glm"].wape < 1.08 * oracle.wape
        assert abs(metrics["glm"].coverage_80 - 0.80) < 0.02
        assert abs(metrics["glm"].coverage_95 - 0.95) < 0.01
    print("\n" + "\n".join(lines))
