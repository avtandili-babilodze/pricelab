"""The optimiser on the real simulator and the real forward models (a small market, fast).

These tests check the *mechanics* end to end: the real `GlmDemandModel` satisfies everything
the what-if engine and the optimiser assume (a constant own-price elasticity, the closed form,
paired draws, the stock cap, finite results). The comparison with the simulator's true
parameters needs a full-size market and lives in `test_opt_vs_truth.py` (slow).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pricelab.ingest.samples import FRESHRETAILNET_ID, load_sample, sample_path
from pricelab.models.demand import DemandModel
from pricelab.models.forward import DriversFit, fit_drivers
from pricelab.optimize import best_price, best_price_table, what_if
from pricelab.optimize.uncertainty import QUANTILE_METHOD, seeded_rng
from pricelab.schema import (
    BestPriceRequest,
    BestPriceResult,
    BestPriceTableRequest,
    Dataset,
    DriversConfig,
    Guardrails,
    SimulationConfig,
    WhatIfRequest,
    WhatIfResult,
)
from pricelab.sim import simulate_market
from tests.optimize.opt_truth import without_stock

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")

ROW_CODES = {
    "no_cost",
    "no_feasible_price",
    "no_history_before_start",
    "not_in_model",
    "no_interior_optimum",
    "near_unit_elastic",
    "at_guardrail",
    "extrapolation",
    "current_loss",
    "zero_current_profit",
    "baseline_stock_zero",
}


@pytest.fixture(scope="module")
def market() -> tuple[Dataset, DriversFit]:
    dataset = simulate_market(
        SimulationConfig(n_products=36, n_days=365, seed=11), dataset_id="opt-real-small"
    )
    return dataset, fit_drivers(dataset, DriversConfig(models=["M0", "M2", "M4"]))


def one_product_per_category(dataset: Dataset) -> dict[str, str]:
    first = dataset.products.sort_values("product_id").groupby("category")["product_id"].first()
    return {str(c): str(p) for c, p in first.items()}


def elasticity_of(fit: DriversFit, product_id: str, model_id: str = "M4") -> float:
    return float(np.asarray(fit.models[model_id].elasticity(product_id)).reshape(-1)[0])


# --------------------------------------------------------------------------- what-if


def test_primary_model_is_m4_and_satisfies_the_interface(market) -> None:
    _, fit = market
    assert fit.result.primary_model_id == "M4"
    for model in fit.models.values():
        assert isinstance(model, DemandModel)


def test_baseline_follows_the_data_and_a_noop_changes_nothing(market) -> None:
    dataset, fit = market
    pid = "P0001"
    result = what_if(dataset, fit, WhatIfRequest(product_id=pid))
    last = dataset.own_sales.loc[dataset.own_sales["product_id"] == pid].iloc[-1]
    base = result.baseline_inputs
    assert result.model_id == "M4"
    assert base.start_date == (last["date"] + pd.Timedelta(days=1)).date()
    assert base.price == last["price"]
    left = last["stock_on_hand"] - last["units_sold"]
    assert base.stock_on_hand == (left if left > 0 else None)
    for change in (result.change.sales_pct, result.change.revenue_pct, result.change.profit_pct):
        assert change is not None
        assert change.mean == change.lo == change.hi == 0.0
    demand = result.baseline.demand
    assert 0 < demand.lo < demand.mean < demand.hi


def test_one_percent_cut_moves_demand_by_the_model_elasticity(market) -> None:
    """Constant elasticity: the change is (0.99^ε − 1) exactly, its interval that of ε.

    The stock columns are removed so that neither side is capped. The paired interval is then
    a monotone function of the drawn elasticity, so its bounds are that function of the
    elasticity draws' quantiles (up to the quantiles' interpolation between draws).
    """
    dataset, fit = market
    data = without_stock(dataset)
    model = fit.models["M4"]
    n_draws = 500
    for pid in one_product_per_category(dataset).values():
        p0 = what_if(data, fit, WhatIfRequest(product_id=pid, n_draws=50)).baseline_inputs.price
        result = what_if(data, fit, WhatIfRequest(product_id=pid, price=0.99 * p0))
        change = result.change.sales_pct
        eps = elasticity_of(fit, pid)
        assert change.mean == pytest.approx(100 * (0.99**eps - 1), rel=1e-9)
        assert result.scenario.expected_sales == result.scenario.demand  # no cap
        draws = model.elasticity(pid, model.draw_params(n_draws, seeded_rng(data.id, pid, "M4")))
        eps_lo, eps_hi = np.quantile(draws, [0.025, 0.975], method=QUANTILE_METHOD)
        # A cut helps more the more negative ε is, so ε's low quantile gives the high change.
        assert change.hi == pytest.approx(100 * (0.99**eps_lo - 1), rel=1e-3)
        assert change.lo == pytest.approx(100 * (0.99**eps_hi - 1), rel=1e-3)


def test_demand_falls_with_price_and_stock_caps_sales(market) -> None:
    dataset, fit = market
    sales = dataset.own_sales.groupby("product_id")["units_sold"].mean()
    pid = str(sales.idxmax())  # the best seller, so a short stock clearly binds
    p0 = what_if(dataset, fit, WhatIfRequest(product_id=pid)).baseline_inputs.price
    results = [
        what_if(dataset, fit, WhatIfRequest(product_id=pid, price=p0 * f, stock_on_hand=1e6))
        for f in (0.8, 0.9, 1.0, 1.1, 1.2)
    ]
    assert np.all(np.diff([r.scenario.demand.mean for r in results]) < 0)
    assert np.all(np.diff([r.scenario.expected_sales.mean for r in results]) < 0)

    weekly = results[2].scenario.demand.mean
    stock = float(np.floor(0.25 * weekly))
    assert stock >= 5.0
    tight = what_if(dataset, fit, WhatIfRequest(product_id=pid, stock_on_hand=stock))
    assert tight.scenario.expected_sales.hi <= stock
    assert tight.scenario.stockout_probability is not None
    assert tight.scenario.stockout_probability > 0.9


def test_event_the_model_dropped_or_never_had_is_flagged(market) -> None:
    dataset, fit = market
    start = pd.Timestamp("2024-10-01").date()  # an ordinary week
    request = {"product_id": "P0003", "start_date": start, "events": ["black_friday"]}
    naive = what_if(dataset, fit, WhatIfRequest(model_id="M0", **request))
    assert "event_not_in_model" in {n.code for n in naive.notices}  # M0 has no events
    full = what_if(dataset, fit, WhatIfRequest(**request))
    assert "event_not_in_model" not in {n.code for n in full.notices}
    assert full.change.sales_pct.mean > 0  # Black Friday all week lifts demand


# --------------------------------------------------------------------------- best price


def test_best_price_is_the_closed_form_for_the_models_elasticity(market) -> None:
    """No stock cap and a constant elasticity: the numerical optimum must be c·ε̂/(1+ε̂).

    The cost puts p* 1.23% above today's price, between two grid points, so the refinement and
    not the grid has to find it. A failure means `predict_mean`'s price response is not the
    constant elasticity that `elasticity()` reports.
    """
    dataset, fit = market
    for pid in one_product_per_category(dataset).values():
        eps = elasticity_of(fit, pid)
        if not eps < -1.0:
            continue
        p0 = what_if(dataset, fit, WhatIfRequest(product_id=pid, n_draws=50)).baseline_inputs.price
        target = 1.0123 * p0
        cost = target * (1.0 + eps) / eps
        result = best_price(
            dataset,
            fit,
            BestPriceRequest(
                product_id=pid,
                unit_cost=cost,
                stock_on_hand=1e9,
                guardrails=Guardrails(max_change_pct=50.0),
            ),
        )
        assert result.elasticity_used == pytest.approx(eps, rel=1e-12)
        assert result.closed_form_price == pytest.approx(target, rel=1e-9)
        assert result.recommended_price == pytest.approx(target, rel=1e-6)
        assert result.recommended_range.lo <= result.recommended_price
        assert result.recommended_price <= result.recommended_range.hi


def test_binding_stock_raises_the_best_price(market) -> None:
    dataset, fit = market
    pid = "P0004"
    base = what_if(dataset, fit, WhatIfRequest(product_id=pid, stock_on_hand=1e9))
    weekly = base.scenario.demand.mean
    eps = elasticity_of(fit, pid)
    cost = base.baseline_inputs.price * (1.0 + eps) / eps  # uncapped optimum: today's price

    def optimise(stock: float) -> BestPriceResult:
        request = BestPriceRequest(product_id=pid, unit_cost=cost, stock_on_hand=stock)
        return best_price(dataset, fit, request)

    tight, ample = optimise(0.3 * weekly), optimise(100 * weekly)
    assert tight.recommended_price > ample.recommended_price
    assert "stock_binds" in {n.code for n in tight.notices}
    assert max(point.units_mean for point in tight.curve) <= 0.3 * weekly + 1e-9


def test_table_covers_every_product_and_agrees_with_best_price(market) -> None:
    dataset, fit = market
    table = best_price_table(dataset, fit, BestPriceTableRequest())
    assert table.model_id == "M4"
    keys = [(row.category, row.product_id) for row in table.rows]
    assert keys == sorted(keys)
    assert len(table.rows) == len(dataset.products)
    for row in table.rows:
        assert set(row.warning_codes) <= ROW_CODES
        if row.recommended_price is not None:
            assert row.range_lo is not None
            assert row.range_hi is not None
            assert row.range_lo <= row.recommended_price <= row.range_hi
    for row in table.rows[:: len(table.rows) // 4]:
        if row.recommended_price is None:
            continue
        single = best_price(dataset, fit, BestPriceRequest(product_id=row.product_id))
        assert row.recommended_price == pytest.approx(single.recommended_price, rel=1e-4)


def test_real_model_results_are_finite_and_survive_json(market) -> None:
    dataset, fit = market
    for model_id in ("M0", "M2", "M4"):
        scenario = what_if(
            dataset,
            fit,
            WhatIfRequest(product_id="P0005", price=500.0, stock_on_hand=3.0, model_id=model_id),
        )
        assert WhatIfResult.model_validate_json(scenario.model_dump_json()) == scenario
        best = best_price(dataset, fit, BestPriceRequest(product_id="P0005", model_id=model_id))
        assert BestPriceResult.model_validate_json(best.model_dump_json()) == best


def test_real_sample_gets_a_table_with_a_cost_share(tmp_path) -> None:
    """The real sample has no unit costs and list-price shares as prices: without a cost share no
    product can be priced; with 0.6 every one of its 300 products can."""
    if sample_path(tmp_path) is None:
        pytest.skip("the real sample file is not in the repository")
    data = load_sample(tmp_path, FRESHRETAILNET_ID, dataset_id="opt-real-sample")
    fit = fit_drivers(data, DriversConfig(models=["M2"]))
    plain = best_price_table(data, fit, BestPriceTableRequest())
    assert all(row.warning_codes == ["no_cost"] for row in plain.rows)

    table = best_price_table(data, fit, BestPriceTableRequest(default_cost_share=0.6))
    assert len(table.rows) == len(plain.rows) > 0
    for row in table.rows:
        assert row.cost_assumed
        assert row.recommended_price is not None
        assert set(row.warning_codes) <= ROW_CODES
    assert "cost_assumed" in {n.code for n in table.notices}
    assert all("₾" not in n.message for n in table.notices)  # shares, not money
