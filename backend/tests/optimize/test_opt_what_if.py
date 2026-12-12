"""The what-if engine: baseline resolution, predictions, stock cap, intervals, errors."""

from __future__ import annotations

import dataclasses
from datetime import date

import numpy as np
import pandas as pd
import pytest

from pricelab.errors import AnalysisNotReady, InvalidInput, NotFound
from pricelab.models.demand import competitor_summary
from pricelab.models.forward import DriversFit
from pricelab.optimize import what_if
from pricelab.schema import Dataset, ModelFit, WhatIfRequest, WhatIfResult
from tests.optimize.opt_stand_in import StandInModel, make_dataset, make_fit, model_for

PID = "P001"
LIFT = 0.4  # the stand-in model's event lift


def run(dataset: Dataset, fit: DriversFit, **inputs: object) -> WhatIfResult:
    return what_if(dataset, fit, WhatIfRequest(product_id=PID, **inputs))  # type: ignore[arg-type]


def width(interval: object) -> float:
    return interval.hi - interval.lo  # type: ignore[attr-defined]


# --------------------------------------------------------------------------- baseline


def test_baseline_is_the_latest_observation(dataset: Dataset, fit: DriversFit) -> None:
    result = run(dataset, fit)
    sales = dataset.own_sales.loc[dataset.own_sales["product_id"] == PID].sort_values("date")
    last = sales.iloc[-1]
    comp = competitor_summary(dataset.competitor_prices)
    last_comp = comp.loc[(comp["product_id"] == PID) & (comp["date"] == last["date"])].iloc[0]
    cost = dataset.products.set_index("product_id").at[PID, "unit_cost"]

    base = result.baseline_inputs
    assert base.start_date == (last["date"] + pd.Timedelta(days=1)).date()
    assert base.days == 7
    assert base.price == last["price"]
    assert base.original_price == last["original_price"]
    assert base.discount_depth == pytest.approx(1 - last["price"] / last["original_price"])
    assert base.competitor_price == last_comp["competitor_price"]
    assert base.competitor_out_of_stock_share == last_comp["competitor_out_of_stock_share"]
    # stock_on_hand is the stock at the start of a day: the window starts with what is left.
    assert base.stock_on_hand == last["stock_on_hand"] - last["units_sold"]
    assert base.unit_cost == cost
    assert result.inputs == base  # nothing requested: the scenario is the baseline
    assert result.observed_price_range.min == sales["price"].min()
    assert result.observed_price_range.max == sales["price"].max()
    assert result.product.product_id == PID
    assert result.product.n_periods == len(sales)


def test_noop_scenario_changes_nothing_for_every_draw(dataset: Dataset, fit: DriversFit) -> None:
    change = run(dataset, fit).change
    for interval in (change.sales_pct, change.revenue_pct, change.profit_pct):
        assert interval is not None
        assert interval.mean == interval.lo == interval.hi == 0.0


def test_echoing_the_resolved_baseline_reproduces_it(dataset: Dataset, fit: DriversFit) -> None:
    """The UI initialises its sliders from the echo and may send them back unchanged."""
    start = date(2025, 12, 12)  # pre-New-Year starts on the 15th: events on 4 of 7 days
    first = run(dataset, fit, start_date=start)
    echoed = first.baseline_inputs.model_dump(exclude={"product_id", "discount_depth"})
    second = run(dataset, fit, **echoed)
    assert second.scenario == first.baseline
    assert second.change.sales_pct.lo == second.change.sales_pct.hi == 0.0


# --------------------------------------------------------------------------- predictions


def test_demand_is_the_sum_of_the_models_daily_means(dataset: Dataset) -> None:
    """Without events or competitors, demand = 7 · exp(α + ε log(p / p_ref)) exactly."""
    plain = make_dataset(with_competitors=False, with_stock=False)
    model = model_for(plain, event_lift=0.0)
    result = run(plain, make_fit(model), start_date=date(2025, 10, 1), price=300.0)
    i = model.product_ids.index(PID)
    expected = 7 * np.exp(model.params[i] - 2.0 * np.log(300.0 / model.ref_prices[i]))
    assert result.scenario.demand.mean == pytest.approx(expected, rel=1e-12)
    assert result.scenario.expected_sales.mean == pytest.approx(expected, rel=1e-12)
    # Constant elasticity: the sales change is (p / p0)^ε − 1 for every draw's ε.
    p0 = result.baseline_inputs.price
    assert result.change.sales_pct.mean == pytest.approx(100 * ((300.0 / p0) ** -2.0 - 1))


def test_higher_price_means_lower_demand(dataset: Dataset, fit: DriversFit) -> None:
    base = run(dataset, fit).baseline_inputs.price
    results = [run(dataset, fit, price=base * f) for f in (0.8, 0.9, 1.0, 1.1, 1.2)]
    demand = [r.scenario.demand.mean for r in results]
    sales = [r.scenario.expected_sales.mean for r in results]
    assert all(np.diff(demand) < 0)
    assert all(np.diff(sales) < 0)
    revenue = [r.scenario.revenue.mean for r in results]
    assert revenue == pytest.approx(
        [r.inputs.price * s for r, s in zip(results, sales, strict=True)]
    )


def test_list_price_follows_a_price_above_it(dataset: Dataset, fit: DriversFit) -> None:
    base = run(dataset, fit).baseline_inputs
    result = run(dataset, fit, price=base.original_price * 1.1)
    assert result.inputs.original_price == pytest.approx(base.original_price * 1.1)
    assert result.inputs.discount_depth == 0.0
    assert "list_price_raised" in {n.code for n in result.notices}


def test_competitor_inputs_move_demand(dataset: Dataset, fit: DriversFit) -> None:
    low = run(dataset, fit, competitor_price=200.0, competitor_out_of_stock_share=0.0)
    high = run(dataset, fit, competitor_price=400.0, competitor_out_of_stock_share=1.0)
    assert high.scenario.demand.mean > low.scenario.demand.mean


def test_stock_cap_binds(dataset: Dataset, fit: DriversFit) -> None:
    tight = run(dataset, fit, stock_on_hand=2.0)
    assert tight.scenario.expected_sales.mean <= 2.0
    assert tight.scenario.expected_sales.hi <= 2.0
    assert tight.scenario.demand.mean > 10.0  # demand is far above the stock
    assert tight.scenario.stockout_probability is not None
    assert tight.scenario.stockout_probability > 0.99
    assert tight.change.sales_pct.mean < -80.0

    ample = run(dataset, fit, stock_on_hand=10_000.0)
    assert ample.scenario.expected_sales.mean == pytest.approx(ample.scenario.demand.mean)
    assert ample.scenario.stockout_probability == pytest.approx(0.0, abs=1e-12)


def test_unknown_stock_means_no_cap_and_no_probability() -> None:
    data = make_dataset(with_stock=False)
    result = run(data, make_fit(model_for(data)))
    assert result.baseline_inputs.stock_on_hand is None
    assert result.scenario.stockout_probability is None
    assert result.scenario.expected_sales == result.scenario.demand
    assert "no_stock_cap" in {n.code for n in result.notices}


def test_zero_latest_stock_is_treated_as_unknown(dataset: Dataset, fit: DriversFit) -> None:
    sales = dataset.own_sales.copy()
    last = sales.loc[sales["product_id"] == PID, "date"].idxmax()
    sales.loc[last, "stock_on_hand"] = 0.0
    result = run(dataclasses.replace(dataset, own_sales=sales), fit)
    assert result.baseline_inputs.stock_on_hand is None
    assert "baseline_stock_zero" in {n.code for n in result.notices}


def test_selling_out_on_the_last_day_leaves_no_stock(dataset: Dataset, fit: DriversFit) -> None:
    """A last day that sold its whole stock leaves nothing for the window (not that stock)."""
    sales = dataset.own_sales.copy()
    last = sales.loc[sales["product_id"] == PID, "date"].idxmax()
    sales.loc[last, ["stock_on_hand", "units_sold"]] = [4.0, 4.0]
    result = run(dataclasses.replace(dataset, own_sales=sales), fit)
    assert result.baseline_inputs.stock_on_hand is None
    assert "baseline_stock_zero" in {n.code for n in result.notices}


def test_stock_with_unknown_sales_is_used_as_it_is(dataset: Dataset, fit: DriversFit) -> None:
    sales = dataset.own_sales.copy()
    last = sales.loc[sales["product_id"] == PID, "date"].idxmax()
    sales.loc[last, ["stock_on_hand", "units_sold"]] = [9.0, np.nan]
    result = run(dataclasses.replace(dataset, own_sales=sales), fit)
    assert result.baseline_inputs.stock_on_hand == 9.0


def test_entered_stock_caps_the_baseline_when_the_data_has_no_stock() -> None:
    """Without stock data the entered stock caps both sides, so the change measures the price.

    Before the fix only the scenario was capped: a 10% price cut with 5 units in stock read as
    a sales drop of about 80%, which was the cap, not the price.
    """
    data = make_dataset(with_stock=False)
    fit = make_fit(model_for(data))
    p0 = run(data, fit).baseline_inputs.price
    tight = run(data, fit, price=0.9 * p0, stock_on_hand=5.0)
    assert tight.baseline_inputs.stock_on_hand == 5.0
    assert tight.inputs.stock_on_hand == 5.0
    assert tight.baseline.expected_sales.mean <= 5.0
    assert tight.baseline.stockout_probability is not None
    # Demand is far above 5 units at both prices: both sell out, so sales hardly change.
    assert abs(tight.change.sales_pct.mean) < 1.0
    notice = next(n for n in tight.notices if n.code == "stock_from_request")
    assert notice.level == "info"
    assert "no stock level" in notice.message
    assert "5 units" in notice.message

    # No stock at all is a scenario ("what if we sell out?"), not a baseline that sells nothing.
    empty = run(data, fit, stock_on_hand=0.0)
    assert empty.baseline_inputs.stock_on_hand is None
    assert empty.change.sales_pct.mean == -100.0
    assert "stock_from_request" not in {n.code for n in empty.notices}

    # With ample stock the cap is irrelevant and the change is the price effect alone.
    ample = run(data, fit, price=0.9 * p0, stock_on_hand=1e6)
    uncapped = run(data, fit, price=0.9 * p0)
    assert ample.change.sales_pct.mean == pytest.approx(uncapped.change.sales_pct.mean, rel=1e-6)
    assert "stock_from_request" not in {n.code for n in uncapped.notices}


def test_entered_stock_caps_the_baseline_when_none_was_left(
    dataset: Dataset, fit: DriversFit
) -> None:
    """No stock left after the last day: the baseline has no cap until a stock is entered."""
    sales = dataset.own_sales.copy()
    last = sales.loc[sales["product_id"] == PID, "date"].idxmax()
    sales.loc[last, ["stock_on_hand", "units_sold"]] = [4.0, 4.0]
    data = dataclasses.replace(dataset, own_sales=sales)
    result = run(data, fit, stock_on_hand=6.0)
    assert result.baseline_inputs.stock_on_hand == 6.0
    assert result.change.sales_pct.mean == 0.0  # the same scenario as the baseline
    codes = {n.code for n in result.notices}
    assert "stock_from_request" in codes
    assert "baseline_stock_zero" not in codes  # the entered stock now applies to both
    notice = next(n for n in result.notices if n.code == "stock_from_request")
    assert "no stock left" in notice.message


def test_entered_stock_is_a_scenario_change_when_the_data_has_stock(
    dataset: Dataset, fit: DriversFit
) -> None:
    base = run(dataset, fit).baseline_inputs
    assert base.stock_on_hand is not None
    tight = run(dataset, fit, stock_on_hand=2.0)
    assert tight.baseline_inputs.stock_on_hand == base.stock_on_hand  # the data's stock
    assert tight.inputs.stock_on_hand == 2.0
    assert "stock_from_request" not in {n.code for n in tight.notices}
    assert tight.change.sales_pct.mean < -50.0  # the cut in stock is the change


# --------------------------------------------------------------------------- events


def test_event_semantics(dataset: Dataset, fit: DriversFit) -> None:
    """None = calendar days, [] = none, an event outside the window = every day."""
    start = date(2025, 12, 12)  # 3 days without, then 4 days of pre-New-Year shopping
    calendar = run(dataset, fit, start_date=start)
    none = run(dataset, fit, start_date=start, events=[])
    listed = run(dataset, fit, start_date=start, events=["pre_new_year"])
    moved = run(dataset, fit, start_date=start, events=["black_friday"])

    assert calendar.inputs.events == ["pre_new_year"]
    assert none.inputs.events == []
    ratio = calendar.scenario.demand.mean / none.scenario.demand.mean
    assert ratio == pytest.approx((3 + 4 * np.exp(LIFT)) / 7, rel=1e-9)
    assert listed.scenario == calendar.scenario
    assert moved.scenario.demand.mean / none.scenario.demand.mean == pytest.approx(np.exp(LIFT))
    assert "event_in_scenario" in {n.code for n in calendar.notices}


def test_event_the_model_has_no_effect_for_is_flagged(dataset: Dataset, fit: DriversFit) -> None:
    """Easter is a real calendar event, but the stand-in model has no effect for it."""
    start = date(2025, 10, 1)  # no calendar events in this window
    easter = run(dataset, fit, start_date=start, events=["easter"])
    none = run(dataset, fit, start_date=start, events=[])
    assert easter.inputs.events == ["easter"]
    assert easter.scenario == none.scenario
    assert "event_not_in_model" in {n.code for n in easter.notices if n.level == "warning"}
    with_effect = run(dataset, fit, start_date=start, events=["black_friday"])
    assert "event_not_in_model" not in {n.code for n in with_effect.notices}


def test_unknown_event_is_rejected(dataset: Dataset, fit: DriversFit) -> None:
    with pytest.raises(InvalidInput, match="Unknown event"):
        run(dataset, fit, events=["mid_autumn_sale"])


def test_default_window_uses_the_builtin_calendar_after_the_data(
    dataset: Dataset, fit: DriversFit
) -> None:
    result = run(dataset, fit)  # Dec 30 to Jan 5: after the data and the dataset's calendar
    assert "pre_new_year" in result.inputs.events
    assert "calendar_extended" in {n.code for n in result.notices}


def test_weekly_data_uses_whole_weeks() -> None:
    data = make_dataset(n_days=40, frequency="weekly")
    fit = make_fit(model_for(data))
    end = data.own_sales["date"].max()
    result = run(data, fit, days=14)
    assert result.inputs.start_date == (end + pd.Timedelta(days=7)).date()
    assert result.inputs.days == 14
    assert run(data, fit, days=10).inputs.days == 7  # rounded to whole weeks
    assert "weekly_periods" in {n.code for n in result.notices}


# --------------------------------------------------------------------------- uncertainty


def test_intervals_shrink_with_the_parameter_covariance(dataset: Dataset) -> None:
    wide = run(dataset, make_fit(model_for(dataset, cov_scale=1.0)), price=300.0)
    narrow = run(dataset, make_fit(model_for(dataset, cov_scale=0.01)), price=300.0)
    # Standard deviations scale with sqrt(0.01) = 0.1.
    for name in ("demand", "expected_sales", "revenue", "profit"):
        ratio = width(getattr(narrow.scenario, name)) / width(getattr(wide.scenario, name))
        assert 0.07 < ratio < 0.13, name
    ratio = width(narrow.change.sales_pct) / width(wide.change.sales_pct)
    assert 0.07 < ratio < 0.13
    exact = run(dataset, make_fit(model_for(dataset, cov_scale=0.0)), price=300.0)
    assert width(exact.scenario.demand) == pytest.approx(0.0, abs=1e-9)


def test_intervals_contain_the_point_estimate(dataset: Dataset, fit: DriversFit) -> None:
    result = run(dataset, fit, price=280.0, stock_on_hand=25.0)
    for summary in (result.scenario, result.baseline):
        for interval in (summary.demand, summary.expected_sales, summary.revenue, summary.profit):
            assert interval is not None
            assert interval.lo < interval.mean < interval.hi


def test_paired_change_is_narrower_than_combining_two_intervals(
    dataset: Dataset, fit: DriversFit
) -> None:
    result = run(dataset, fit, price=run(dataset, fit).baseline_inputs.price * 0.9)
    scen, base = result.scenario.expected_sales, result.baseline.expected_sales
    unpaired = 100 * (scen.hi / base.lo - scen.lo / base.hi)
    assert width(result.change.sales_pct) < 0.3 * unpaired
    assert result.change.sales_pct.lo > 0  # a 10% price cut surely sells more (ε ≈ −2 ± 0.1)


def test_results_are_deterministic(dataset: Dataset, fit: DriversFit) -> None:
    first = run(dataset, fit, price=300.0, n_draws=200)
    assert run(dataset, fit, price=300.0, n_draws=200) == first


def test_result_survives_a_json_round_trip(dataset: Dataset, fit: DriversFit) -> None:
    result = run(dataset, fit, price=999.0, stock_on_hand=3.0)
    assert WhatIfResult.model_validate_json(result.model_dump_json()) == result


# --------------------------------------------------------------------------- cost and notices


def test_unknown_cost_hides_profit() -> None:
    data = make_dataset(with_cost=False)
    fit = make_fit(model_for(data))
    result = run(data, fit, price=300.0)
    assert result.scenario.profit is None
    assert result.baseline.profit is None
    assert result.change.profit_pct is None
    assert "no_cost" in {n.code for n in result.notices}

    with_cost = run(data, fit, price=300.0, unit_cost=150.0)
    assert with_cost.baseline_inputs.unit_cost == 150.0
    assert with_cost.change.profit_pct is not None
    notice = next(n for n in with_cost.notices if n.code == "cost_from_request")
    assert notice.message == (
        "The data has no unit cost for this product, so the entered cost, 150.00, is used for "
        "the baseline too."
    )
    in_gel = run(dataclasses.replace(data, currency="GEL"), fit, unit_cost=150.0)
    assert "the entered cost, ₾150.00, is used" in next(
        n.message for n in in_gel.notices if n.code == "cost_from_request"
    )


def test_requested_cost_is_a_scenario_input_when_the_data_has_one(
    dataset: Dataset, fit: DriversFit
) -> None:
    result = run(dataset, fit, unit_cost=250.0)
    assert result.baseline_inputs.unit_cost != 250.0
    assert result.inputs.unit_cost == 250.0
    assert result.change.sales_pct.mean == 0.0
    assert result.change.profit_pct is not None
    assert result.change.profit_pct.mean < 0


def test_extrapolation_warning(dataset: Dataset, fit: DriversFit) -> None:
    observed = run(dataset, fit).observed_price_range
    result = run(dataset, fit, price=observed.max * 1.3)
    assert "extrapolation" in {n.code for n in result.notices if n.level == "warning"}


# --------------------------------------------------------------------------- errors


def test_unknown_product_is_not_found(dataset: Dataset, fit: DriversFit) -> None:
    with pytest.raises(NotFound):
        what_if(dataset, fit, WhatIfRequest(product_id="nope"))


def test_model_that_was_not_fitted_is_invalid_input(dataset: Dataset, model: StandInModel) -> None:
    fit = make_fit(model)
    fit.result.models.append(
        ModelFit(
            model_id="M4",
            name="IV",
            method="2SLS",
            status="skipped",
            status_reason="no cost shocks in the data",
        )
    )
    with pytest.raises(InvalidInput, match="no cost shocks"):
        run(dataset, fit, model_id="M4")
    with pytest.raises(InvalidInput, match="not requested"):
        run(dataset, fit, model_id="M3")


def test_missing_primary_model_is_not_ready(dataset: Dataset, model: StandInModel) -> None:
    fit = make_fit(model)
    with pytest.raises(AnalysisNotReady):
        run(dataset, DriversFit(result=fit.result, models={}))


def test_explicit_model_choice_is_used(dataset: Dataset, model: StandInModel) -> None:
    other = model_for(dataset, elasticity=-4.0, model_id="M1")
    fit = make_fit(model, other)
    base = run(dataset, fit).baseline_inputs.price
    default = run(dataset, fit, price=base * 0.9)
    chosen = run(dataset, fit, price=base * 0.9, model_id="M1")
    assert default.model_id == "M2"
    assert chosen.model_id == "M1"
    assert chosen.change.sales_pct.mean > default.change.sales_pct.mean


@pytest.mark.parametrize(
    "inputs",
    [
        {"price": 500.0, "original_price": 400.0},  # selling above the given list price
        {"original_price": 1.0},  # list price below the baseline price
        {"start_date": date(2025, 1, 1)},  # before the product's first day
    ],
)
def test_invalid_combinations(dataset: Dataset, fit: DriversFit, inputs: dict) -> None:
    with pytest.raises(InvalidInput):
        run(dataset, fit, **inputs)
