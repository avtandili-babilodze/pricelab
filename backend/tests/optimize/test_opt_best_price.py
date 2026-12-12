"""The best-price optimiser: the closed-form check, guardrails, the stock cap, uncertainty."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from pricelab.errors import InvalidInput
from pricelab.optimize import best_price, what_if
from pricelab.optimize.best_price import (
    FLAT_PROFIT_WIDTH,
    NEAR_UNIT_ELASTICITY,
    closed_form_price,
    grid_argmax,
    near_unit_elastic,
)
from pricelab.schema import (
    BestPriceRequest,
    BestPriceResult,
    Dataset,
    Guardrails,
    WhatIfRequest,
)
from tests.optimize.opt_stand_in import make_dataset, make_fit, model_for

PID = "P001"


@pytest.fixture(scope="module")
def uncapped() -> Dataset:
    """No stock data, so no stock cap: the setting of the closed form."""
    return make_dataset(with_stock=False)


def current_price(data: Dataset) -> float:
    sales = data.own_sales.loc[data.own_sales["product_id"] == PID]
    return float(sales.sort_values("date")["price"].iloc[-1])


def optimise(
    data: Dataset, elasticity: float, cost: float, max_change: float = 50.0, **kwargs: object
) -> BestPriceResult:
    fit = make_fit(model_for(data, elasticity=elasticity, **kwargs.pop("model", {})))  # type: ignore[arg-type]
    request = BestPriceRequest(
        product_id=PID,
        unit_cost=cost,
        guardrails=Guardrails(max_change_pct=max_change, min_margin_pct=kwargs.pop("margin", 0.0)),
        **kwargs,  # type: ignore[arg-type]
    )
    return best_price(data, fit, request)


def notice_codes(result: BestPriceResult) -> set[str]:
    return {n.code for n in result.notices}


# --------------------------------------------------------------------------- the closed form


@pytest.mark.parametrize("elasticity", [-1.2, -1.5, -2.0, -3.5, -6.0])
@pytest.mark.parametrize("target", [0.83, 1.07, 1.21])  # off the 81-point grid
def test_numerical_optimum_matches_the_closed_form(
    uncapped: Dataset, elasticity: float, target: float
) -> None:
    """PLAN phase 4 done-when: constant elasticity, no stock cap ⇒ p* = c·ε/(1+ε).

    The cost is chosen so that p* = target × today's price lies inside the guardrails; the
    model still has events and competitor terms, which only scale demand by a constant.
    """
    p_star = target * current_price(uncapped)
    cost = p_star * (1 + elasticity) / elasticity  # inverts p* = c·ε/(1+ε)
    result = optimise(uncapped, elasticity, cost)

    assert result.closed_form_price == pytest.approx(p_star, rel=1e-12)
    assert result.elasticity_used == elasticity
    grid_step = (result.price_bounds.max - result.price_bounds.min) / 80
    assert abs(result.recommended_price - p_star) < 1e-3 * grid_step  # far below the grid step
    assert result.recommended_price == pytest.approx(p_star, rel=1e-6)
    assert result.recommended_range.lo <= p_star <= result.recommended_range.hi
    assert "at_guardrail" not in notice_codes(result)
    assert "no_interior_optimum" not in notice_codes(result)


def test_closed_form_formula() -> None:
    assert closed_form_price(100.0, -2.0) == pytest.approx(200.0)
    assert closed_form_price(60.0, -4.0) == pytest.approx(80.0)
    assert closed_form_price(100.0, -1.0) is None
    assert closed_form_price(100.0, -0.5) is None


def test_inelastic_demand_has_no_interior_optimum(uncapped: Dataset) -> None:
    result = optimise(uncapped, -0.7, cost=0.5 * current_price(uncapped), max_change=20.0)
    assert result.closed_form_price is None
    assert result.recommended_price == result.price_bounds.max  # profit rises with price
    assert {"no_interior_optimum", "at_guardrail"} <= notice_codes(result)


# --------------------------------------------------------------------------- guardrails


def test_cost_floor_with_margin_binds(uncapped: Dataset) -> None:
    p0 = current_price(uncapped)
    cost = p0 / 1.6  # p* = 1.5c is below the floor 1.6c = p0
    result = optimise(uncapped, -3.0, cost, max_change=20.0, margin=60.0)
    assert result.price_bounds.min == pytest.approx(p0)
    assert result.recommended_price == pytest.approx(p0)
    message = next(n.message for n in result.notices if n.code == "at_guardrail")
    assert "cost floor" in message


def test_largest_cut_binds(uncapped: Dataset) -> None:
    p0 = current_price(uncapped)
    result = optimise(uncapped, -6.0, cost=0.5 * p0, max_change=20.0)  # p* = 0.6 p0 < 0.8 p0
    assert result.recommended_price == pytest.approx(0.8 * p0)
    message = next(n.message for n in result.notices if n.code == "at_guardrail")
    assert "lower guardrail" in message


def test_guardrails_without_room_are_rejected(uncapped: Dataset) -> None:
    with pytest.raises(InvalidInput, match="no price to choose from"):
        optimise(uncapped, -2.0, cost=2.0 * current_price(uncapped), max_change=20.0)


def test_zero_stock_is_rejected(uncapped: Dataset) -> None:
    with pytest.raises(InvalidInput, match="no stock"):
        optimise(uncapped, -2.0, cost=0.5 * current_price(uncapped), stock_on_hand=0.0)


def test_baseline_stock_warning_only_without_an_entered_stock() -> None:
    """No stock left after the last day: the baseline has no cap and says so, unless the
    request gives a stock, which then replaces the baseline's stock everywhere."""
    data = make_dataset()
    sales = data.own_sales.copy()
    last = sales.loc[sales["product_id"] == PID, "date"].idxmax()
    sales.loc[last, ["stock_on_hand", "units_sold"]] = [3.0, 3.0]
    data = dataclasses.replace(data, own_sales=sales)
    cost = 0.5 * current_price(data)
    assert "baseline_stock_zero" in notice_codes(optimise(data, -2.0, cost=cost))
    entered = optimise(data, -2.0, cost=cost, stock_on_hand=50.0)
    assert "baseline_stock_zero" not in notice_codes(entered)


def test_price_equal_to_cost_gives_the_gain_as_an_amount(uncapped: Dataset) -> None:
    """Today's profit is zero, so there is no percentage change; the amount is still given."""
    result = optimise(uncapped, -2.0, cost=current_price(uncapped))
    assert result.profit_change_pct is None
    assert "zero_current_profit" in notice_codes(result)
    assert result.current_profit.mean == 0.0
    assert result.profit_gain.mean == pytest.approx(result.expected_profit.mean)
    assert result.profit_gain.mean > 0


def test_near_optimal_range_brackets_the_best_price(uncapped: Dataset) -> None:
    """Every curve point inside the range earns within 1% of the best; the edges are where the
    curve crosses that line."""
    result = optimise(uncapped, -2.0, cost=0.5 * current_price(uncapped))
    near = result.near_optimal_range
    assert near.min <= result.recommended_price <= near.max
    best = result.expected_profit.mean
    inside = [pt for pt in result.curve if near.min <= pt.price <= near.max]
    assert inside, "the range should hold at least one grid point"
    assert all(pt.profit_mean >= best * 0.99 - 1e-9 for pt in inside)
    outside = [pt for pt in result.curve if pt.price < near.min or pt.price > near.max]
    assert all(pt.profit_mean < best * 0.99 + 1e-9 for pt in outside)


def test_cost_is_required() -> None:
    data = make_dataset(with_cost=False)
    fit = make_fit(model_for(data))
    with pytest.raises(InvalidInput, match="unit cost"):
        best_price(data, fit, BestPriceRequest(product_id=PID))
    result = best_price(data, fit, BestPriceRequest(product_id=PID, unit_cost=100.0))
    assert result.unit_cost == 100.0


def test_entered_cost_without_a_data_cost_is_noted_as_in_the_what_if() -> None:
    """The same `cost_from_request` notice as the what-if, only when the data has no cost."""
    data = dataclasses.replace(make_dataset(with_cost=False), currency="GEL")
    fit = make_fit(model_for(data))
    result = best_price(data, fit, BestPriceRequest(product_id=PID, unit_cost=100.0))
    notice = next(n for n in result.notices if n.code == "cost_from_request")
    assert notice.level == "info"
    assert notice.message == (
        "The data has no unit cost for this product, so the entered cost, ₾100.00, is used for "
        "today's profit too."
    )
    what = what_if(data, fit, WhatIfRequest(product_id=PID, unit_cost=100.0))
    assert "cost_from_request" in {n.code for n in what.notices}

    with_data_cost = make_dataset()  # an entered cost then simply replaces the data's
    other = best_price(
        with_data_cost,
        make_fit(model_for(with_data_cost)),
        BestPriceRequest(product_id=PID, unit_cost=100.0),
    )
    assert "cost_from_request" not in notice_codes(other)


# --------------------------------------------------------------------------- flat profit


def test_flat_profit_near_unit_elasticity(uncapped: Dataset) -> None:
    """ε = −1.5: the 1% band is about ±16% wide, so profit is flat and the elasticity fragile."""
    p0 = current_price(uncapped)
    cost = p0 * (1 - 1.5) / -1.5  # p* = p0
    data = dataclasses.replace(uncapped, currency="GEL")
    result = optimise(data, -1.5, cost)
    near = result.near_optimal_range
    width = (near.max - near.min) / result.recommended_price
    assert width == pytest.approx(2 * np.sqrt(0.02 / 0.75), rel=0.05)  # 2·√(0.02/(ε(1+ε)))
    flat = next(n for n in result.notices if n.code == "flat_profit")
    assert flat.level == "info"
    assert flat.message == (
        f"Profit is almost flat here: any price from ₾{near.min:,.2f} to ₾{near.max:,.2f} earns "
        "within 1% of the best, so the exact price matters little."
    )
    fragile = next(n for n in result.notices if n.code == "near_unit_elastic")
    assert fragile.level == "warning"
    assert "The elasticity, -1.50, is close to -1" in fragile.message
    assert "moves that price by about 13%" in fragile.message  # 0.1 / (1.5 · 0.5)


def test_steep_profit_has_no_flatness_notice(uncapped: Dataset) -> None:
    """ε = −4: the 1% band is about ±4%, under the 20% width that counts as flat."""
    p0 = current_price(uncapped)
    result = optimise(uncapped, -4.0, p0 * 3 / 4)  # p* = p0
    near = result.near_optimal_range
    assert (near.max - near.min) / result.recommended_price < FLAT_PROFIT_WIDTH
    assert not {"flat_profit", "near_unit_elastic"} & notice_codes(result)


def test_elasticity_just_below_minus_one_may_lose_its_peak(uncapped: Dataset) -> None:
    result = optimise(uncapped, -1.05, 0.04 * current_price(uncapped))
    message = next(n.message for n in result.notices if n.code == "near_unit_elastic")
    assert "could remove the profit peak altogether" in message


def test_near_unit_elastic_band() -> None:
    assert near_unit_elastic(-1.2)
    assert near_unit_elastic(-1.74)
    assert not near_unit_elastic(-1.75)
    assert not near_unit_elastic(-2.0)
    assert not near_unit_elastic(-1.0)  # no peak at all: `no_interior_optimum` instead
    assert not near_unit_elastic(-0.5)
    assert NEAR_UNIT_ELASTICITY == -1.75


# --------------------------------------------------------------------------- the stock cap


def test_binding_stock_raises_the_best_price(uncapped: Dataset) -> None:
    p0 = current_price(uncapped)
    free = optimise(uncapped, -2.0, cost=0.5 * p0)  # p* = p0
    weekly_demand = free.curve[40].units_mean  # demand near p0 (the grid's middle)
    tight = optimise(uncapped, -2.0, cost=0.5 * p0, stock_on_hand=0.4 * weekly_demand)
    ample = optimise(uncapped, -2.0, cost=0.5 * p0, stock_on_hand=100 * weekly_demand)

    assert tight.recommended_price > 1.1 * free.recommended_price
    assert "stock_binds" in notice_codes(tight)
    assert ample.recommended_price == pytest.approx(free.recommended_price, rel=1e-5)
    # Selling more than the stock is impossible anywhere on the curve.
    assert max(p.units_mean for p in tight.curve) <= 0.4 * weekly_demand + 1e-9


# --------------------------------------------------------------------------- the curve, ranges


def test_profit_curve_is_consistent(uncapped: Dataset) -> None:
    p0 = current_price(uncapped)
    result = optimise(uncapped, -2.5, cost=0.55 * p0, max_change=30.0)
    cost = result.unit_cost
    prices = np.array([p.price for p in result.curve])
    units = np.array([p.units_mean for p in result.curve])
    profit = np.array([p.profit_mean for p in result.curve])
    assert prices[0] == result.price_bounds.min
    assert prices[-1] == result.price_bounds.max
    np.testing.assert_allclose(profit, (prices - cost) * units, rtol=1e-12)
    assert np.all(np.diff(units) < 0)
    assert all(p.profit_lo <= p.profit_mean <= p.profit_hi for p in result.curve)
    assert result.expected_profit.mean >= profit.max() - 1e-9
    assert result.profit_change_pct.mean == pytest.approx(
        100 * (result.expected_profit.mean / result.current_profit.mean - 1)
    )


def test_recommended_range_shrinks_with_the_covariance(uncapped: Dataset) -> None:
    p0 = current_price(uncapped)
    wide = optimise(uncapped, -2.0, cost=0.5 * p0, model={"cov_scale": 1.0})
    narrow = optimise(uncapped, -2.0, cost=0.5 * p0, model={"cov_scale": 0.01})
    width = wide.recommended_range.hi - wide.recommended_range.lo
    assert width > 0
    ratio = (narrow.recommended_range.hi - narrow.recommended_range.lo) / width
    assert 0.05 < ratio < 0.15  # standard deviations scale by sqrt(0.01) = 0.1


def test_grid_argmax_parabola_is_exact_for_a_quadratic() -> None:
    grid = np.linspace(0.0, 10.0, 11)
    peaks = np.array([3.3, 6.71, 0.0, 10.0])
    values = -((grid[None, :] - peaks[:, None]) ** 2)
    np.testing.assert_allclose(grid_argmax(grid, values), peaks, atol=1e-12)


# --------------------------------------------------------------------------- notices, consistency


def test_extrapolation_warning(uncapped: Dataset) -> None:
    p0 = current_price(uncapped)
    result = optimise(uncapped, -2.0, cost=0.7 * p0)  # p* = 1.4 p0: above every observed price
    assert result.recommended_price > result.observed_price_range.max
    assert "extrapolation" in {n.code for n in result.notices if n.level == "warning"}


def test_selling_below_cost_today(uncapped: Dataset) -> None:
    result = optimise(uncapped, -2.0, cost=1.1 * current_price(uncapped), max_change=30.0)
    assert result.current_profit.mean < 0 < result.expected_profit.mean
    assert result.profit_change_pct.mean > 100  # from a loss to a profit
    assert {"current_loss", "current_below_floor"} <= notice_codes(result)


def test_best_price_agrees_with_what_if(dataset: Dataset) -> None:
    """Same draws (seeded per product and model), same maths: the two pages must agree."""
    fit = make_fit(model_for(dataset))
    best = best_price(dataset, fit, BestPriceRequest(product_id=PID, n_draws=300))
    check = what_if(
        dataset,
        fit,
        WhatIfRequest(product_id=PID, price=best.recommended_price, n_draws=300),
    )
    assert check.scenario.profit == best.expected_profit
    assert check.baseline.profit == best.current_profit


def test_poisson_model_and_determinism(uncapped: Dataset) -> None:
    p0 = current_price(uncapped)
    first = optimise(uncapped, -2.0, cost=0.5 * p0, model={"dispersion": None})
    second = optimise(uncapped, -2.0, cost=0.5 * p0, model={"dispersion": None})
    assert first == second
    assert first.recommended_price == pytest.approx(p0, rel=1e-6)
    assert BestPriceResult.model_validate_json(first.model_dump_json()) == first
