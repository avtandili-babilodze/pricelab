"""The what-if engine (PLAN 7.4): one scenario against the "no change" baseline, with intervals.

Steps:

1. **Baseline.** The product's latest observed inputs before the window starts (price, list
   price, competitor price and out-of-stock share, unit cost, and the stock left after the
   latest period) and the calendar's events in the window (`context.baseline_scenario`).
2. **Scenario.** The request's non-null inputs replace baseline values; null means "as in the
   baseline". The response echoes both, fully resolved. Two inputs also complete the baseline
   when the data lacks them, so that the change compares like with like: an entered unit cost
   when the data has no cost (`cost_from_request`), and an entered stock when the data has no
   usable stock, i.e. no stock column or no stock left (`stock_from_request`; a positive stock
   only). Otherwise the scenario would be capped by the stock and the baseline not, and the
   change would partly measure the cap itself. When the data does have a stock, an entered
   stock is a deliberate scenario change ("what if only 5 are left?") and the baseline keeps
   the data's stock.
3. **Point prediction.** For each period t the model gives expected demand μ_t; the window's
   expected demand is Σ μ_t, its expected sales E[min(D, stock)] and its stockout probability
   P(D > stock), with D the moment-matched NB total (`stock`). Revenue = price × sales and
   profit = (price − unit cost) × sales.
4. **Parametric bootstrap.** Parameter draws β⁽ᵈ⁾ ~ N(β̂, Σ̂) (`draw_params`), the same draws
   for the scenario and the baseline. Every total is recomputed per draw; the 2.5% and 97.5%
   quantiles give its 95% interval.
5. **Paired change.** change⁽ᵈ⁾ = 100 · (scenario⁽ᵈ⁾ − baseline⁽ᵈ⁾) / |baseline⁽ᵈ⁾|, with
   the scenario and baseline evaluated under the *same* draw d. Uncertainty that moves both
   alike (the product's base demand) cancels, which is what a "vs. no change" question needs.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from pricelab import text
from pricelab.errors import InvalidInput
from pricelab.models.demand import DemandModel
from pricelab.models.forward import DriversFit
from pricelab.optimize.context import (
    Scenario,
    Units,
    Window,
    baseline_scenario,
    cost_from_request_notice,
    event_notice,
    events_per_period,
    events_without_effect,
    extrapolation_notice,
    known_event_keys,
    latest_inputs,
    observed_price_ranges,
    price_support,
    product_facts,
    product_histories,
    require_product,
    resolve_window,
    select_model,
    stock_from_request_notice,
)
from pricelab.optimize.evaluate import Outcome, evaluate
from pricelab.optimize.uncertainty import (
    pct_change,
    percentile_interval,
    seeded_rng,
    unstable_draws_notice,
)
from pricelab.retail_calendar import event_label
from pricelab.schema import (
    ChangeSummary,
    Dataset,
    Notice,
    OutcomeSummary,
    PriceRange,
    WhatIfRequest,
    WhatIfResult,
)


def run_what_if(dataset: Dataset, fit: DriversFit, request: WhatIfRequest) -> WhatIfResult:
    """See `pricelab.optimize.what_if`."""
    model_id, model = select_model(fit, request.model_id)
    product_id = request.product_id
    require_product(dataset, product_id)
    history = product_histories(dataset, [product_id])
    info = product_facts(dataset, history)[product_id]
    observed = observed_price_ranges(history)[product_id]

    units = Units.of(dataset)
    window, notices = resolve_window(dataset, request.start_date, request.days)
    latest = latest_inputs(history, window.start)
    if product_id not in latest.index:
        raise InvalidInput(
            f"Product {product_id} has no data before {text.day(window.start)}; "
            "choose a later start date."
        )
    baseline, baseline_notices = baseline_scenario(product_id, latest.loc[product_id], window)
    sold_out = any(n.code == "baseline_stock_zero" for n in baseline_notices)
    scenario, baseline, input_notices = apply_request(
        baseline, request, window, known_event_keys(dataset), units, sold_out=sold_out
    )
    if any(n.code == "stock_from_request" for n in input_notices):
        # The entered stock now caps the baseline too, so "no cap" no longer applies.
        baseline_notices = [n for n in baseline_notices if n.code != "baseline_stock_zero"]
    notices += baseline_notices + input_notices

    params = model.draw_params(request.n_draws, seeded_rng(dataset.id, product_id, model_id))
    pair = [scenario, baseline]
    point = evaluate(model, window, pair)  # shape (2, 1)
    drawn = evaluate(model, window, pair, params=params)  # shape (D, 2, 1)
    note = unstable_draws_notice(drawn.demand)
    if note is not None:
        notices.append(note)

    scenario_summary = summarise(scenario, _pick(point, drawn, 0))
    baseline_summary = summarise(baseline, _pick(point, drawn, 1))
    change, change_notices = paired_change(scenario, baseline, point, drawn)
    notices += change_notices
    notices += outcome_notices(scenario, request, history, observed, model, units)

    return WhatIfResult(
        product=info,
        model_id=model_id,
        inputs=scenario.resolved(window),
        baseline_inputs=baseline.resolved(window),
        scenario=scenario_summary,
        baseline=baseline_summary,
        change=change,
        observed_price_range=observed,
        notices=notices,
    )


def apply_request(
    baseline: Scenario,
    request: WhatIfRequest,
    window: Window,
    known_events: set[str],
    units: Units | None = None,
    *,
    sold_out: bool = False,
) -> tuple[Scenario, Scenario, list[Notice]]:
    """Fill the request's null inputs from the baseline and check the combination.

    Returns the scenario, the (possibly completed) baseline and notices. A unit cost or a stock
    in the request is a scenario input ("what if the supplier raises the cost?", "what if only
    5 are left?"), except when the data has none: then it also fills the baseline's, so that
    the scenario and the baseline are compared under the same cost and the same stock cap. An
    entered stock of 0 stays a scenario input ("what if we sell out?"): as a baseline it would
    sell nothing, and no change could be measured against it.

    `sold_out`: the baseline has no stock because none was left after the last period (rather
    than because the data has no stock), which only changes the notice's wording.
    """
    units = units or Units()
    notices: list[Notice] = []
    price = request.price if request.price is not None else baseline.price
    if request.original_price is not None:
        if price > request.original_price:
            raise InvalidInput(
                f"The price, {units.money(price)}, is above the list price, "
                f"{units.money(request.original_price)}; a selling price cannot exceed the "
                "list price."
            )
        original = request.original_price
    else:
        original = max(baseline.original_price, price)
        if original > baseline.original_price:
            current = (
                ""
                if units.price_unit == "share_of_list_price"
                else f" ({units.money(baseline.original_price)})"
            )
            notices.append(
                Notice(
                    level="info",
                    code="list_price_raised",
                    message=f"The price is above the current list price{current}, so the list "
                    "price was raised to match.",
                )
            )

    if baseline.unit_cost is None and request.unit_cost is not None:
        baseline = dataclasses.replace(baseline, unit_cost=request.unit_cost)
        notices.append(cost_from_request_notice(units, request.unit_cost, "the baseline"))
    if baseline.stock_on_hand is None and request.stock_on_hand:  # positive; 0 = "sold out"
        baseline = dataclasses.replace(baseline, stock_on_hand=request.stock_on_hand)
        notices.append(stock_from_request_notice(request.stock_on_hand, sold_out, "the baseline"))
    if baseline.competitor_price is None and request.competitor_price is not None:
        notices.append(
            Notice(
                level="warning",
                code="no_competitor_data",
                message="The data has no competitor prices for this product, so the competitor "
                "input relies on effects estimated from other products, if the model has any.",
            )
        )

    scenario = Scenario(
        product_id=baseline.product_id,
        price=price,
        original_price=original,
        competitor_price=_override(request.competitor_price, baseline.competitor_price),
        competitor_out_of_stock_share=_override(
            request.competitor_out_of_stock_share, baseline.competitor_out_of_stock_share
        ),
        stock_on_hand=_override(request.stock_on_hand, baseline.stock_on_hand),
        unit_cost=_override(request.unit_cost, baseline.unit_cost),
        period_events=events_per_period(window, request.events, known_events),
    )
    return scenario, baseline, notices


@dataclasses.dataclass(frozen=True)
class _Totals:
    """Point values (scalars) and draws (1-D) of one scenario's window totals."""

    demand: float
    sales: float
    p_exceed: float
    demand_draws: np.ndarray
    sales_draws: np.ndarray


def _pick(point: Outcome, drawn: Outcome, index: int) -> _Totals:
    return _Totals(
        demand=float(point.demand[index, 0]),
        sales=float(point.sales[index, 0]),
        p_exceed=float(point.p_exceed[index, 0]),
        demand_draws=drawn.demand[:, index, 0],
        sales_draws=drawn.sales[:, index, 0],
    )


def summarise(scenario: Scenario, totals: _Totals) -> OutcomeSummary:
    """Demand, sales, revenue and profit totals with their bootstrap intervals."""
    price, cost = scenario.price, scenario.unit_cost
    profit = (
        percentile_interval((price - cost) * totals.sales, (price - cost) * totals.sales_draws)
        if cost is not None
        else None
    )
    return OutcomeSummary(
        demand=percentile_interval(totals.demand, totals.demand_draws),
        expected_sales=percentile_interval(totals.sales, totals.sales_draws),
        revenue=percentile_interval(price * totals.sales, price * totals.sales_draws),
        profit=profit,
        stockout_probability=totals.p_exceed if np.isfinite(totals.p_exceed) else None,
    )


def paired_change(
    scenario: Scenario, baseline: Scenario, point: Outcome, drawn: Outcome
) -> tuple[ChangeSummary, list[Notice]]:
    """Scenario vs. baseline in percent; each draw compares both under the same parameters."""
    notices: list[Notice] = []
    sales_pt, base_pt = point.sales[0, 0], point.sales[1, 0]
    sales_dr, base_dr = drawn.sales[:, 0, 0], drawn.sales[:, 1, 0]
    if not base_pt > 0:
        raise InvalidInput(
            "The baseline expects no sales, so changes against it cannot be expressed in percent."
        )

    def change(scale_new: float, scale_old: float) -> tuple[float, np.ndarray]:
        pt = pct_change(scale_new * sales_pt, scale_old * base_pt)
        dr = pct_change(scale_new * sales_dr, scale_old * base_dr)
        return float(pt), dr

    sales_pct = percentile_interval(*change(1.0, 1.0))
    revenue_pct = percentile_interval(*change(scenario.price, baseline.price))
    profit_pct = None
    if scenario.unit_cost is not None and baseline.unit_cost is not None:
        margin_new = scenario.price - scenario.unit_cost
        margin_old = baseline.price - baseline.unit_cost
        if margin_old == 0:
            notices.append(
                Notice(
                    level="info",
                    code="baseline_profit_zero",
                    message="The baseline price equals the unit cost, so its profit is zero and "
                    "a percentage profit change is undefined.",
                )
            )
        else:
            profit_pct = percentile_interval(*change(margin_new, margin_old))
            if margin_old < 0:
                notices.append(
                    Notice(
                        level="warning",
                        code="baseline_loss",
                        message="The baseline price is below the unit cost (a loss); the profit "
                        "change is measured against the size of that loss.",
                    )
                )
    summary = ChangeSummary(sales_pct=sales_pct, revenue_pct=revenue_pct, profit_pct=profit_pct)
    return summary, notices


def outcome_notices(
    scenario: Scenario,
    request: WhatIfRequest,
    history: pd.DataFrame,
    observed: PriceRange,
    model: DemandModel,
    units: Units | None = None,
) -> list[Notice]:
    """Events, extrapolation, and missing stock or cost, as user-facing notices."""
    units = units or Units()
    notices: list[Notice] = []
    events = sorted({key for period in scenario.period_events for key in period})
    note = event_notice(events, chosen=request.events is not None)
    if note is not None:
        notices.append(note)
    ignored = events_without_effect(model, events)
    if ignored:
        labels = text.listing([event_label(key) for key in ignored])
        one = len(ignored) == 1
        notices.append(
            Notice(
                level="warning",
                code="event_not_in_model",
                message=f"The model has no estimated effect for {labels}, so "
                f"{'it does' if one else 'they do'} not change the prediction: the data has too "
                f"few days of {'it' if one else 'them'}, or the model has no events.",
            )
        )
    note = extrapolation_notice(
        scenario.price, observed, price_support(history, scenario.price), "scenario price", units
    )
    if note is not None:
        notices.append(note)
    if scenario.stock_on_hand is None:
        notices.append(
            Notice(
                level="info",
                code="no_stock_cap",
                message="Stock is unknown, so sales are not capped and no stockout probability "
                "is given. Enter a stock level to apply one.",
            )
        )
    if scenario.unit_cost is None:
        notices.append(
            Notice(
                level="info",
                code="no_cost",
                message="The unit cost is unknown, so profit is not shown. Enter a unit cost.",
            )
        )
    return notices


def _override(requested: float | None, baseline: float | None) -> float | None:
    return requested if requested is not None else baseline
