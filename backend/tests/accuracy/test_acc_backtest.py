"""The accuracy backtest end to end, with a correctly specified stand-in GLM."""

from __future__ import annotations

import itertools
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from pricelab.errors import InvalidInput
from pricelab.models import accuracy
from pricelab.models.accuracy import BacktestOptions, run_accuracy, run_backtest
from pricelab.models.accuracy.glm import glm_forecast
from pricelab.models.demand import DemandModel, scenario_from_history
from pricelab.models.forward import DriversFit
from pricelab.progress import JobCancelled, ProgressFn
from pricelab.schema import (
    AccuracyConfig,
    AccuracyResult,
    Dataset,
    DriversConfig,
    DriversResult,
    ForecastMetrics,
    ModelFit,
    ModelId,
)
from pricelab.text import day_range
from tests.accuracy.accuracy_data import (
    NBGlmStandIn,
    NBMarket,
    OracleModel,
    fit_standin,
    make_nb_market,
)

CONFIG = AccuracyConfig(holdout_weeks=8, glm_model="M1")


@pytest.fixture(scope="module")
def market() -> NBMarket:
    return make_nb_market(n_products=30, tight_share=0.3, with_competitors=True)


@pytest.fixture(scope="module")
def standin_result(market: NBMarket) -> AccuracyResult:
    return run_backtest(market.dataset, CONFIG, fit_glm=fit_standin)


def _by_id(result: AccuracyResult) -> dict[str, ForecastMetrics]:
    return {m.model_id: m for m in result.metrics}


def _tolerance(level: float, n: int, z: float = 3.5) -> float:
    """z binomial standard errors of an observed coverage around its nominal level."""
    return z * np.sqrt(level * (1 - level) / n)


def test_result_shape_and_consistency(market: NBMarket, standin_result: AccuracyResult) -> None:
    result = standin_result
    assert [m.model_id for m in result.metrics] == ["seasonal_naive", "glm", "lightgbm"]
    assert len({m.n_test for m in result.metrics}) == 1
    assert result.metrics[0].n_test == 30 * 56
    assert result.test_start == (pd.Timestamp(result.train_end) + pd.Timedelta(days=1)).date()
    assert (result.test_end - result.test_start).days + 1 == 56
    assert len(result.daily_totals) == 56
    sales = market.dataset.own_sales
    in_test = sales["date"] >= pd.Timestamp(result.test_start)
    assert sum(p.actual for p in result.daily_totals) == pytest.approx(
        sales.loc[in_test, "units_sold"].sum()
    )
    shares = [f.importance for f in result.feature_importance]
    assert sum(shares) == pytest.approx(1.0)
    assert shares == sorted(shares, reverse=True)
    assert all(
        ":" not in f.feature or f.feature.startswith("event: ") for f in result.feature_importance
    )
    assert result.notes
    assert "conditional forecast" in " ".join(result.notes)
    result.model_validate(result.model_dump())  # strict model: no NaN, no extra fields


def test_correct_glm_has_nominal_coverage(standin_result: AccuracyResult) -> None:
    glm = _by_id(standin_result)["glm"]
    assert abs(glm.coverage_80 - 0.80) < _tolerance(0.80, glm.n_test)
    assert abs(glm.coverage_95 - 0.95) < _tolerance(0.95, glm.n_test)


def test_oracle_coverage_is_nominal_with_stockouts(market: NBMarket) -> None:
    oracle = OracleModel(market)
    result = run_backtest(
        market.dataset,
        CONFIG,
        fit_glm=lambda data, model_id, progress: oracle,
        options=BacktestOptions(glm_draws=0),
    )
    glm = _by_id(result)["glm"]
    # The test window has many stockouts (30% of days have tight stock) and the coverage of
    # the capped sales distribution is still nominal.
    assert "sold out" in " ".join(result.notes)
    assert abs(glm.coverage_80 - 0.80) < _tolerance(0.80, glm.n_test)
    assert abs(glm.coverage_95 - 0.95) < _tolerance(0.95, glm.n_test)


def test_glm_is_as_accurate_as_the_oracle_and_beats_naive(
    market: NBMarket, standin_result: AccuracyResult
) -> None:
    oracle = OracleModel(market)
    best = run_backtest(market.dataset, CONFIG, fit_glm=lambda d, m, p: oracle)
    fitted = _by_id(standin_result)
    assert fitted["glm"].wape < 1.03 * _by_id(best)["glm"].wape
    assert fitted["glm"].wape < 0.85 * fitted["seasonal_naive"].wape
    assert abs(fitted["glm"].bias) < 0.08


def test_lightgbm_is_competitive_with_calibrated_conformal_intervals(
    standin_result: AccuracyResult,
) -> None:
    metrics = _by_id(standin_result)
    boosted = metrics["lightgbm"]
    assert boosted.wape < metrics["seasonal_naive"].wape
    assert boosted.wape < 1.15 * metrics["glm"].wape
    # Conformal coverage relies on exchangeability, which a time split only approximates.
    assert abs(boosted.coverage_80 - 0.80) < 0.06
    assert abs(boosted.coverage_95 - 0.95) < 0.04


def test_glm_forecast_respects_the_stock_cap() -> None:
    market = make_nb_market(n_products=6, n_days=200)
    model = NBGlmStandIn().fit(market.dataset)
    scenario = scenario_from_history(market.dataset).head(200).reset_index(drop=True)
    scenario["stock_on_hand"] = np.where(np.arange(200) % 2 == 0, 1.0, np.nan)
    actual = np.minimum(scenario["units_sold"].to_numpy(), 1.0)
    forecast, notices = glm_forecast(
        model, scenario, actual, n_draws=50, rng=np.random.default_rng(0)
    )
    capped = scenario["stock_on_hand"].notna().to_numpy()
    assert np.all(forecast.point[capped] <= 1.0)
    assert forecast.point[~capped] == pytest.approx(model.predict_mean(scenario)[~capped])
    assert forecast.used_parameter_draws
    assert not notices
    assert np.all((forecast.inside_95 >= 0) & (forecast.inside_95 <= 1))


def test_the_glm_never_sees_the_test_window(market: NBMarket) -> None:
    seen: list[pd.Timestamp] = []

    def spying_fitter(train: Dataset, model_id: ModelId, progress: ProgressFn) -> DemandModel:
        seen.append(train.own_sales["date"].max())
        assert train.competitor_prices is not None
        assert train.competitor_prices["date"].max() <= seen[-1]
        return fit_standin(train, model_id, progress)

    config = AccuracyConfig(holdout_weeks=4, rolling_origins=2, glm_model="M1")
    result = run_backtest(market.dataset, config, fit_glm=spying_fitter)
    window = pd.Timedelta(days=28)
    assert seen[0] == pd.Timestamp(result.test_start) - pd.Timedelta(days=1)
    assert seen[1] == seen[0] + window  # the second origin trains on the first window too
    assert result.metrics[0].n_test == 2 * 30 * 28  # both windows pooled
    assert len(result.daily_totals) == 56


def test_without_stock_data_the_forecasts_are_demand(market: NBMarket) -> None:
    plain = make_nb_market(n_products=10, with_stock=False)
    result = run_backtest(plain.dataset, CONFIG, fit_glm=fit_standin)
    codes = {n.code for n in result.notices}
    assert {"no_stock_data", "no_competitor_data"} <= codes
    assert not any("sold out" in note for note in result.notes)


def _drivers_fit(models: dict[ModelId, DemandModel], skipped: ModelId) -> DriversFit:
    fits = [
        ModelFit(model_id=skipped, name="x", method="x", status="skipped", status_reason="no stock")
    ]
    fits += [ModelFit(model_id=m, name="x", method="x", status="ok") for m in models]
    result = DriversResult(
        dataset_id="nbtest",
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
        is_simulated=False,
        primary_model_id="M1",
        models=fits,
    )
    return DriversFit(result=result, models=dict(models))


def test_run_accuracy_fits_through_the_forward_models_with_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    market = make_nb_market(n_products=8, n_days=200)
    requested: list[list[ModelId]] = []

    def fake_fit_drivers(
        dataset: Dataset, config: DriversConfig, *, progress: ProgressFn
    ) -> DriversFit:
        requested.append(list(config.models))
        if config.models == ["M2"]:
            return _drivers_fit({}, "M2")
        return _drivers_fit({"M1": NBGlmStandIn().fit(dataset)}, "M2")

    monkeypatch.setattr("pricelab.models.forward.fit_drivers", fake_fit_drivers)
    result = run_accuracy(market.dataset, AccuracyConfig(holdout_weeks=4, glm_model="M2"))
    assert requested == [["M2"], ["M1"]]
    assert _by_id(result)["glm"].label == "GLM (M1)"
    assert "glm_fallback" in {n.code for n in result.notices}


def test_unfittable_glm_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    market = make_nb_market(n_products=4, n_days=150)
    monkeypatch.setattr(
        "pricelab.models.forward.fit_drivers",
        lambda dataset, config, *, progress: _drivers_fit({}, config.models[0]),
    )
    with pytest.raises(InvalidInput, match="could not be fitted"):
        accuracy.run_accuracy(market.dataset, AccuracyConfig(holdout_weeks=4, glm_model="M1"))


class _RejectingStandIn(NBGlmStandIn):
    """Refuses to predict one product, like a model that dropped it in training."""

    def predict_mean(self, scenario: pd.DataFrame, params: np.ndarray | None = None) -> np.ndarray:
        if (scenario["product_id"] == "p00").any():
            raise InvalidInput("unknown product p00")
        return super().predict_mean(scenario, params)


def test_products_the_glm_rejects_are_left_out_of_every_model() -> None:
    market = make_nb_market(n_products=6, n_days=200)
    result = run_backtest(
        market.dataset,
        AccuracyConfig(holdout_weeks=4, glm_model="M1"),
        fit_glm=lambda data, model_id, progress: _RejectingStandIn().fit(data),
    )
    assert {m.n_test for m in result.metrics} == {5 * 28}
    skipped = next(n for n in result.notices if n.code == "products_skipped")
    assert skipped.message.startswith("1 product was left out of the test because it has ")
    assert skipped.message.endswith(": p00.")


def test_notes_count_product_days_and_name_the_window(standin_result: AccuracyResult) -> None:
    notes = " ".join(standin_result.notes)
    assert "scored on 1,680 product-days of actual sales" in notes  # 30 products x 56 days
    window = day_range(standin_result.test_start, standin_result.test_end)
    assert f"before its test window ({window})" in notes  # e.g. "5 Nov to 30 Dec 2025"
    assert str(standin_result.test_start) not in notes  # no ISO dates


class _NoDrawsStandIn(NBGlmStandIn):
    """A model whose covariance cannot be sampled (e.g. not positive definite)."""

    def draw_params(self, n: int, rng: np.random.Generator) -> np.ndarray:
        raise np.linalg.LinAlgError("covariance is not positive definite")


def test_failed_parameter_draws_fall_back_to_plug_in_intervals() -> None:
    market = make_nb_market(n_products=6, n_days=200)
    result = run_backtest(
        market.dataset,
        AccuracyConfig(holdout_weeks=4, glm_model="M1"),
        fit_glm=lambda data, model_id, progress: _NoDrawsStandIn().fit(data),
    )
    failed = [n for n in result.notices if n.code == "glm_parameter_draws_failed"]
    assert len(failed) == 1
    assert "positive definite" in failed[0].message
    assert _by_id(result)["glm"].coverage_95 is not None


def test_progress_is_monotone_and_cancellation_propagates() -> None:
    market = make_nb_market(n_products=4, n_days=150)
    seen: list[float] = []
    run_backtest(
        market.dataset,
        AccuracyConfig(holdout_weeks=4, glm_model="M1"),
        fit_glm=fit_standin,
        progress=lambda fraction, message: seen.append(fraction),
    )
    assert seen[0] == 0.0
    assert seen[-1] == 1.0
    assert all(b >= a for a, b in itertools.pairwise(seen))

    def cancel(fraction: float, message: str) -> None:
        if "LightGBM" in message:
            raise JobCancelled

    with pytest.raises(JobCancelled):
        run_backtest(market.dataset, CONFIG, fit_glm=fit_standin, progress=cancel)


def test_backtest_is_deterministic() -> None:
    market = make_nb_market(n_products=6, n_days=200)
    config = AccuracyConfig(holdout_weeks=4, glm_model="M1")
    first = run_backtest(market.dataset, config, fit_glm=fit_standin)
    second = run_backtest(market.dataset, config, fit_glm=fit_standin)
    assert first.model_dump(exclude={"created_at"}) == second.model_dump(exclude={"created_at"})


@pytest.mark.slow
def test_glm_and_conformal_coverage_over_many_markets() -> None:
    """Pooled over 12 independent markets (about 13,000 product-days): coverage within ±1.5
    points (80%) and ±1 point (95%) for the GLM, ±3 points for conformal LightGBM."""
    glm80, glm95, lgb80, lgb95, weights = [], [], [], [], []
    for seed in range(12):
        market = make_nb_market(seed=100 + seed, n_products=20, tight_share=0.2)
        metrics = _by_id(run_backtest(market.dataset, CONFIG, fit_glm=fit_standin))
        glm80.append(metrics["glm"].coverage_80)
        glm95.append(metrics["glm"].coverage_95)
        lgb80.append(metrics["lightgbm"].coverage_80)
        lgb95.append(metrics["lightgbm"].coverage_95)
        weights.append(metrics["glm"].n_test)
    assert abs(np.average(glm80, weights=weights) - 0.80) < 0.015
    assert abs(np.average(glm95, weights=weights) - 0.95) < 0.01
    assert abs(np.average(lgb80, weights=weights) - 0.80) < 0.03
    assert abs(np.average(lgb95, weights=weights) - 0.95) < 0.03
