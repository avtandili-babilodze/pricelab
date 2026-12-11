"""fit_drivers: skipping rules, notices, training subsets, progress, cancellation and speed."""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pricelab.errors import InvalidInput
from pricelab.models.demand import scenario_from_history
from pricelab.models.forward import fit_drivers
from pricelab.progress import JobCancelled
from pricelab.schema import CategoryConfig, Dataset, DriversConfig, SimulationConfig
from pricelab.sim import simulate_market
from tests.forward.conftest import market


def statuses(
    dataset: Dataset, models: list[str] | None = None
) -> dict[str, tuple[str, str | None]]:
    config = DriversConfig(models=models) if models else DriversConfig()
    result = fit_drivers(dataset, config).result
    return {m.model_id: (m.status, m.status_reason) for m in result.models}


@pytest.fixture(scope="module")
def small() -> Dataset:
    return market(n_products=24, n_days=240, seed=7)


def test_without_stock_m2_is_skipped_and_m4_still_runs(small: Dataset) -> None:
    sales = small.own_sales.drop(columns=["stock_on_hand", "stockout"])
    fit = fit_drivers(replace(small, own_sales=sales), DriversConfig())
    found = {m.model_id: m for m in fit.result.models}
    assert found["M2"].status == "skipped"
    assert "stock" in found["M2"].status_reason
    assert found["M3"].status == "ok"  # shrinks M1 instead
    assert found["M4"].status == "ok"
    assert fit.result.primary_model_id == "M4"
    assert not any(e.term == "own_low_stock" for e in found["M1"].estimates)
    assert "no_stock_data" in {n.code for n in fit.result.notices}


def test_without_cost_shocks_m4_is_skipped() -> None:
    dataset = market(n_products=24, n_days=240, seed=8, cost_shock_sd=0.0)
    fit = fit_drivers(dataset, DriversConfig())
    found = {m.model_id: m for m in fit.result.models}
    assert found["M4"].status == "skipped"
    assert "cost" in found["M4"].status_reason
    assert fit.result.primary_model_id == "M2"
    assert "M4" not in fit.models


def test_without_competitors_there_are_no_competitor_terms(small: Dataset) -> None:
    fit = fit_drivers(replace(small, competitor_prices=None), DriversConfig(models=["M2"]))
    terms = {e.term for e in fit.result.models[0].estimates}
    assert not any(t.startswith("cross:") or t == "rho" for t in terms)
    assert "no_competitor_data" in {n.code for n in fit.result.notices}


def test_one_category_skips_shrinkage() -> None:
    config = SimulationConfig(
        n_products=12,
        n_days=200,
        categories=[
            CategoryConfig(
                name="TVs", elasticity=-2.0, cross_elasticity=0.8, price_low=300, price_high=2000
            )
        ],
    )
    found = statuses(simulate_market(config, dataset_id="one"))
    assert found["M3"][0] == "skipped"
    assert "one product category" in found["M3"][1]


def test_only_requested_models_are_returned(small: Dataset) -> None:
    fit = fit_drivers(small, DriversConfig(models=["M2", "M0"]))
    assert [m.model_id for m in fit.result.models] == ["M0", "M2"]
    assert set(fit.models) == {"M0", "M2"}
    assert fit.result.primary_model_id == "M2"


def test_real_data_without_truth_has_no_true_values(small: Dataset) -> None:
    fit = fit_drivers(
        replace(small, truth=None, true_demand=None, source="upload"), DriversConfig(models=["M1"])
    )
    assert not fit.result.is_simulated
    assert all(e.true_value is None for e in fit.result.models[0].estimates)


def test_fits_a_training_window_and_predicts_the_rest() -> None:
    """The accuracy backtest fits on data up to a date and predicts the months after it.

    Two years of data, so the training window has seen every event of the test window.
    """
    dataset = market(n_products=40, n_days=730, seed=104)
    cut = pd.Timestamp("2025-10-01")
    sales = dataset.own_sales
    fit = fit_drivers(
        replace(dataset, own_sales=sales[sales["date"] < cut]), DriversConfig(models=["M2", "M4"])
    )
    later = scenario_from_history(dataset)
    later = later[later["date"] >= cut].reset_index(drop=True)
    truth = dataset.true_demand.set_index(["date", "product_id"])["expected_demand"]
    expected = truth.reindex(pd.MultiIndex.from_frame(later[["date", "product_id"]])).to_numpy()
    for model in fit.models.values():
        predicted = model.predict_mean(later)
        assert 0.85 < predicted.sum() / expected.sum() < 1.15
        assert np.corrcoef(np.log(predicted), np.log(expected))[0, 1] > 0.9


def test_progress_reports_every_model_and_cancellation_stops(small: Dataset) -> None:
    messages: list[str] = []
    fit_drivers(small, DriversConfig(), progress=lambda f, m: messages.append(m))
    for model_id in ("M0", "M1", "M2", "M3", "M4"):
        assert any(m.startswith(f"Fitting {model_id}") for m in messages)

    def cancel(fraction: float, message: str) -> None:
        if fraction > 0.2:
            raise JobCancelled

    with pytest.raises(JobCancelled):
        fit_drivers(small, DriversConfig(), progress=cancel)


def test_empty_data_is_an_invalid_input(small: Dataset) -> None:
    with pytest.raises(InvalidInput):
        fit_drivers(replace(small, own_sales=small.own_sales.iloc[:0]), DriversConfig())


def test_products_that_never_sell_are_left_out(small: Dataset) -> None:
    sales = small.own_sales.copy()
    sales.loc[sales["product_id"] == "P0001", "units_sold"] = 0.0
    fit = fit_drivers(replace(small, own_sales=sales), DriversConfig(models=["M1"]))
    assert "products_without_sales" in {n.code for n in fit.result.notices}
    with pytest.raises(InvalidInput):
        fit.models["M1"].elasticity("P0001")


def test_full_ladder_on_the_default_market_is_fast() -> None:
    dataset = simulate_market(SimulationConfig(), dataset_id="speed")
    start = time.perf_counter()
    fit = fit_drivers(dataset, DriversConfig())
    seconds = time.perf_counter() - start
    assert all(m.status == "ok" for m in fit.result.models)
    assert seconds < 60.0, f"the ladder took {seconds:.0f} s on 200 x 730"
