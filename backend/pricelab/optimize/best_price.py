"""The best-price optimiser (PLAN 7.5) for one product.

Objective. With unit cost c, stock s and every other input held at its baseline value,

    profit(p) = (p − c) · E[min(D(p), s)],

where D(p) is the window's total demand at price p (`evaluate`). We maximise it over the
guardrail interval

    [ max(c · (1 + min_margin), p₀ · (1 − max_change)),  p₀ · (1 + max_change) ]

around the current price p₀: never below cost (plus a margin), never further than a set
percentage from today's price.

Closed form (constant elasticity, no stock cap). If E[D(p)] = A · p^ε, then

    dπ/dp = A p^ε + (p − c) A ε p^(ε−1) = A p^(ε−1) · [p(1 + ε) − cε] = 0
    ⇒  p* = c · ε / (1 + ε),

and p* > c > 0 exactly when ε < −1. Second order:
d²π/dp² = A ε p^(ε−2) · [p(1 + ε) − c(ε − 1)], which at p* (where p*(1 + ε) = cε) equals
A ε c p*^(ε−2) < 0, so p* is a maximum. For ε ≥ −1 the bracket p(1 + ε) − cε of dπ/dp is
positive for every p > 0: profit grows with price forever and there is no interior optimum, so
the search stops at the upper guardrail, and we say so.

Numerical search (the full model: events, competitors, the stock cap, any non-constant
elasticity):

1. evaluate profit on a fine grid over the interval, for the point estimates and for every
   bootstrap draw at once (one vectorised model call);
2. refine the point-estimate optimum with a bounded Brent search (`minimize_scalar`) between
   the grid neighbours of the best grid point, and keep it only if it beats the grid;
3. per draw, refine the grid optimum by fitting a parabola through the best grid point and its
   two neighbours (exact for locally quadratic profit); the 2.5% and 97.5% quantiles of the
   per-draw optima are the recommended range.

The price can be uncertain while the profit is not. Near the peak, profit loses only to second
order: π(p* + Δp) ≈ π(p*) + ½ π''(p*) Δp². For constant elasticity, relative to the peak and
with δ = Δp / p*,

    π(p* + Δp) / π(p*) ≈ 1 − ½ ε(1 + ε) δ²,

so the prices within 1% of the best profit (`near_optimal_range`) span about
p* · (1 ± √(0.02 / (ε(1 + ε)))): ±10% at ε = −2, ±16% at ε = −1.5. Meanwhile an error in ε
moves the best price itself by d log p* / dε = 1 / (ε(1 + ε)), which explodes as ε → −1. Two
notices say this in words: `flat_profit` when the near-optimal range is wide
(`FLAT_PROFIT_WIDTH`) and `near_unit_elastic` when the elasticity is close to −1
(`NEAR_UNIT_ELASTICITY`). On the default simulated market the instrumented model's best price was
up to 17% off the true optimum where ε was near −1, yet the true profit given up was at most
1.6% (`tests/optimize/test_opt_profit_vs_truth.py`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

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
    extrapolation_notice,
    latest_inputs,
    observed_price_ranges,
    own_elasticity,
    price_support,
    product_facts,
    product_histories,
    require_product,
    resolve_window,
    select_model,
    signed_pct,
)
from pricelab.optimize.evaluate import evaluate
from pricelab.optimize.uncertainty import (
    pct_change,
    percentile_interval,
    quantile_band,
    seeded_rng,
    unstable_draws_notice,
)
from pricelab.schema import (
    BestPriceRequest,
    BestPriceResult,
    Dataset,
    Guardrails,
    Interval,
    Notice,
    PriceRange,
    ProfitCurvePoint,
)

GRID_POINTS = 81
"""Grid size for one product: a step of 0.5% of the current price for ±20% guardrails."""

AT_BOUND_TOLERANCE = 1e-3
"""A price within this fraction of the interval width from a bound counts as "at the bound"."""

NEAR_OPTIMAL_SHARE = 0.01
"""Prices whose expected profit is within this share of the best profit are "near-optimal"."""

FLAT_PROFIT_WIDTH = 0.20
"""A near-optimal range at least this wide (as a share of the best price) gets `flat_profit`.

0.20 means roughly ±10% around the best price: a 10% pricing error then costs under 1% of the
profit. For constant elasticity without a stock cap the range is about
p* · (1 ± √(0.02 / (ε(1 + ε)))), so this happens when ε(1 + ε) ≤ 2, i.e. for ε between −2 and
−1. Measured on the default simulated market (M4): the range spans 23-27% of the price in the
three categories with ε̂ between −1.85 and −1.68, and 12-17% in the three with ε̂ ≤ −2.2.
"""

NEAR_UNIT_ELASTICITY = -1.75
"""An elasticity between this and −1 gets the `near_unit_elastic` warning.

The best price p* = c·ε/(1+ε) moves with ε at the rate d log p* / dε = 1 / (ε(1 + ε)). At −1.75
that is 0.76, so an error of 0.1 in ε (a typical standard error: 0.06 to 0.11 on the default
simulated market) shifts the price by about 8%, and the 95% range of the optimum spans about
±15%; closer to −1 it grows without bound (42% per 0.1 at ε = −1.2). On the default simulated
market the two categories inside this band (ε̂ = −1.68 and −1.70) had the largest price errors
against the true optimum (−17% and −9%); the next one (ε̂ = −1.85) was off by 3%.
"""

ELASTICITY_ERROR = 0.1
"""The elasticity error the `near_unit_elastic` message translates into a price shift."""


# --------------------------------------------------------------------------- maths


@dataclass(frozen=True)
class Bounds:
    """The guardrail interval [lo, hi] (arrays, one entry per product)."""

    lo: np.ndarray
    hi: np.ndarray
    floor: np.ndarray
    """c · (1 + min_margin): the lowest price the margin guardrail allows."""

    @property
    def feasible(self) -> np.ndarray:
        return self.lo < self.hi


def guardrail_bounds(
    current: np.ndarray | float, cost: np.ndarray | float, guardrails: Guardrails
) -> Bounds:
    """[max(c(1 + m), p₀(1 − x)), p₀(1 + x)] with m and x the guardrail percentages / 100."""
    current = np.asarray(current, dtype=float)
    floor = np.asarray(cost, dtype=float) * (1.0 + guardrails.min_margin_pct / 100.0)
    step = guardrails.max_change_pct / 100.0
    return Bounds(
        lo=np.maximum(floor, current * (1.0 - step)), hi=current * (1.0 + step), floor=floor
    )


def closed_form_price(cost: float, elasticity: float) -> float | None:
    """p* = c · ε / (1 + ε), the constant-elasticity optimum; None unless ε < −1."""
    if not elasticity < -1.0:
        return None
    return cost * elasticity / (1.0 + elasticity)


def near_unit_elastic(elasticity: float) -> bool:
    """True for NEAR_UNIT_ELASTICITY < ε < −1: an interior optimum, but a fragile one."""
    return NEAR_UNIT_ELASTICITY < elasticity < -1.0


def price_sensitivity(elasticity: float) -> float:
    """|d log p* / dε| = 1 / |ε(1 + ε)|: the relative shift of p* per unit error in ε."""
    return 1.0 / abs(elasticity * (1.0 + elasticity))


def grid_argmax(grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    """The maximiser of `values` along the last axis, refined by a parabola through 3 points.

    `grid` (..., G) is uniformly spaced and broadcasts against `values` (..., G). With the best
    grid point x₁ and its neighbours x₁ ∓ h, the parabola through the three values y₀, y₁, y₂
    peaks at x₁ + h · (y₀ − y₂) / (2 (y₀ − 2y₁ + y₂)). A maximum on the grid's edge, or a
    triple that is not concave, keeps the grid point. Non-finite values never win; a row with
    no finite value gives NaN (an overflowing bootstrap draw drops out of the range).
    """
    raw = np.asarray(values, dtype=float)
    finite = np.isfinite(raw)
    values = np.where(finite, raw, -np.inf)
    grid = np.broadcast_to(np.asarray(grid, dtype=float), values.shape)
    n = values.shape[-1]
    best = np.argmax(values, axis=-1)[..., None]
    mid = np.clip(best, 1, n - 2)
    y0, y1, y2 = (np.take_along_axis(values, mid + shift, axis=-1)[..., 0] for shift in (-1, 0, 1))
    x_best = np.take_along_axis(grid, best, axis=-1)[..., 0]
    step = grid[..., 1] - grid[..., 0]
    interior = (best[..., 0] > 0) & (best[..., 0] < n - 1)
    interior &= np.isfinite(y0) & np.isfinite(y1) & np.isfinite(y2)
    y0, y1, y2 = (np.where(interior, y, 0.0) for y in (y0, y1, y2))  # no inf arithmetic
    curvature = y0 - 2.0 * y1 + y2
    interior &= curvature < 0
    offset = np.divide(step * (y0 - y2), 2.0 * curvature, out=np.zeros_like(y1), where=interior)
    refined = x_best + np.clip(offset, -step / 2.0, step / 2.0)
    return np.where(finite.any(axis=-1), refined, np.nan)


def refine_maximum(
    profit_at: Callable[[float], float], grid: np.ndarray, values: np.ndarray
) -> tuple[float, float]:
    """(price, profit) of the best point: bounded Brent search between the grid neighbours.

    The grid point itself stays a candidate, so the refinement can only improve on the grid
    (and a maximum at a guardrail is returned exactly at the bound).
    """
    i = int(np.argmax(values))
    left, right = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    best_price, best_profit = float(grid[i]), float(values[i])
    if right > left:
        result = minimize_scalar(
            lambda p: -profit_at(p),
            bounds=(left, right),
            method="bounded",
            options={"xatol": 1e-7 * float(grid[-1])},
        )
        if result.success and -result.fun > best_profit:
            best_price, best_profit = float(result.x), float(-result.fun)
    return best_price, best_profit


def near_optimal_range(
    grid: np.ndarray, profit: np.ndarray, best_price: float, best_profit: float
) -> tuple[float, float]:
    """The prices around the best one whose profit is within `NEAR_OPTIMAL_SHARE` of the best.

    Starting from the best grid point, the range grows left and right while the grid profit stays
    at or above best − share · |best|, and each edge is placed by linear interpolation between
    the last grid point inside and the first one outside. It always contains `best_price` (the
    refined optimum may sit between grid points).
    """
    threshold = best_profit - NEAR_OPTIMAL_SHARE * abs(best_profit)
    ok = np.isfinite(profit) & (profit >= threshold)
    i = int(np.argmax(np.where(np.isfinite(profit), profit, -np.inf)))
    if not ok[i]:
        return best_price, best_price
    left = right = i
    while left > 0 and ok[left - 1]:
        left -= 1
    while right < len(grid) - 1 and ok[right + 1]:
        right += 1

    def edge(inside: int, outside: int) -> float:
        y_in, y_out = profit[inside], profit[outside]
        if not np.isfinite(y_out) or y_in == y_out:
            return float(grid[inside])
        share = (y_in - threshold) / (y_in - y_out)
        return float(grid[inside] + share * (grid[outside] - grid[inside]))

    lo = edge(left, left - 1) if left > 0 else float(grid[left])
    hi = edge(right, right + 1) if right < len(grid) - 1 else float(grid[right])
    return min(lo, best_price), max(hi, best_price)


def at_bound(price: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(at lower bound, at upper bound) flags, within `AT_BOUND_TOLERANCE` of the width."""
    tol = AT_BOUND_TOLERANCE * (np.asarray(hi) - np.asarray(lo))
    return price <= lo + tol, price >= hi - tol


# --------------------------------------------------------------------------- one product


def run_best_price(dataset: Dataset, fit: DriversFit, request: BestPriceRequest) -> BestPriceResult:
    """See `pricelab.optimize.best_price`."""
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
    if request.stock_on_hand is not None:  # an entered stock replaces the baseline's everywhere
        baseline_notices = [n for n in baseline_notices if n.code != "baseline_stock_zero"]
    if baseline.unit_cost is None and request.unit_cost is not None:
        # As in the what-if: today's profit, too, can only use the entered cost.
        baseline_notices.append(
            cost_from_request_notice(units, request.unit_cost, "today's profit")
        )
    notices += baseline_notices
    context = dataclasses.replace(
        baseline,
        competitor_price=_override(request.competitor_price, baseline.competitor_price),
        competitor_out_of_stock_share=_override(
            request.competitor_out_of_stock_share, baseline.competitor_out_of_stock_share
        ),
        stock_on_hand=_override(request.stock_on_hand, baseline.stock_on_hand),
        unit_cost=_override(request.unit_cost, baseline.unit_cost),
    )
    cost = context.unit_cost
    if cost is None:
        raise InvalidInput(
            f"The best price needs a unit cost, and the data has none for product "
            f"{product_id}. Enter the unit cost."
        )
    if context.stock_on_hand is not None and context.stock_on_hand <= 0:
        raise InvalidInput(
            "With no stock there is nothing to sell at any price; enter a positive stock level."
        )
    current = context.price
    bounds = guardrail_bounds(current, cost, request.guardrails)
    lo, hi = float(bounds.lo), float(bounds.hi)
    if not lo < hi:
        raise InvalidInput(
            f"The guardrails leave no price to choose from: the cost floor, "
            f"{units.money(float(bounds.floor))}, is above the highest allowed price, "
            f"{units.money(hi)}, which is {text.number(request.guardrails.max_change_pct)}% "
            "above today's price. Allow a larger price change or a lower margin."
        )

    params = model.draw_params(request.n_draws, seeded_rng(dataset.id, product_id, model_id))
    search = _search(model, window, context, cost, np.linspace(lo, hi, GRID_POINTS), params)
    elasticity = own_elasticity(model, product_id)
    closed_form = closed_form_price(cost, elasticity)
    notices += _notices(
        search, context, elasticity, closed_form, bounds, observed, history, request, units
    )

    return BestPriceResult(
        product=info,
        model_id=model_id,
        start_date=window.start.date(),
        days=window.days,
        current_price=current,
        unit_cost=cost,
        elasticity_used=elasticity,
        recommended_price=search.best_price,
        recommended_range=search.best_range,
        expected_profit=search.best_profit,
        current_profit=search.current_profit,
        profit_gain=search.profit_gain,
        profit_change_pct=search.profit_change,
        near_optimal_range=search.near_optimal,
        closed_form_price=closed_form,
        price_bounds=PriceRange(min=lo, max=hi),
        observed_price_range=observed,
        curve=search.curve,
        notices=notices,
    )


@dataclass(frozen=True)
class _Search:
    best_price: float
    best_range: Interval
    best_profit: Interval
    best_p_exceed: float
    current_profit: Interval
    profit_gain: Interval
    profit_change: Interval | None
    near_optimal: PriceRange
    curve: list[ProfitCurvePoint]
    unstable: Notice | None


def _search(
    model: DemandModel,
    window: Window,
    context: Scenario,
    cost: float,
    grid: np.ndarray,
    params: np.ndarray,
) -> _Search:
    """Grid + Brent refinement for the point estimates, grid + parabola for every draw."""
    current = context.price
    prices = np.append(grid, current)  # the last column is today's price
    point = evaluate(model, window, [context], prices[None, :])
    drawn = evaluate(model, window, [context], prices[None, :], params)
    profit_pt = (prices - cost) * point.sales[0]  # (G + 1,)
    profit_dr = (prices - cost) * drawn.sales[:, 0]  # (D, G + 1)
    n = len(grid)

    def profit_at(price: float) -> float:
        out = evaluate(model, window, [context], np.array([[price]]))
        return (price - cost) * float(out.sales[0, 0])

    best, _ = refine_maximum(profit_at, grid, profit_pt[:n])
    best_draws = grid_argmax(grid, profit_dr[:, :n])
    at_best_pt = evaluate(model, window, [context], np.array([[best]]))
    at_best_dr = evaluate(model, window, [context], np.array([[best]]), params)
    best_profit_pt = (best - cost) * float(at_best_pt.sales[0, 0])
    best_profit_dr = (best - cost) * at_best_dr.sales[:, 0, 0]

    current_pt, current_dr = float(profit_pt[n]), profit_dr[:, n]
    near_lo, near_hi = near_optimal_range(grid, profit_pt[:n], best, best_profit_pt)
    lo_band, hi_band = quantile_band(profit_dr[:, :n], fallback=profit_pt[:n])
    curve = [
        ProfitCurvePoint(
            price=float(price),
            profit_mean=float(profit_pt[g]),
            profit_lo=float(lo_band[g]),
            profit_hi=float(hi_band[g]),
            units_mean=float(point.sales[0, g]),
        )
        for g, price in enumerate(grid)
    ]
    return _Search(
        best_price=best,
        best_range=percentile_interval(best, best_draws),
        best_profit=percentile_interval(best_profit_pt, best_profit_dr),
        best_p_exceed=float(at_best_pt.p_exceed[0, 0]),
        current_profit=percentile_interval(current_pt, current_dr),
        profit_gain=percentile_interval(best_profit_pt - current_pt, best_profit_dr - current_dr),
        profit_change=(
            None  # today's profit is zero: a percentage of zero has no meaning
            if current_pt == 0
            else percentile_interval(
                float(pct_change(best_profit_pt, current_pt)),
                pct_change(best_profit_dr, current_dr),
            )
        ),
        near_optimal=PriceRange(min=near_lo, max=near_hi),
        curve=curve,
        unstable=unstable_draws_notice(drawn.demand),
    )


def _notices(
    search: _Search,
    context: Scenario,
    elasticity: float,
    closed_form: float | None,
    bounds: Bounds,
    observed: PriceRange,
    history: pd.DataFrame,
    request: BestPriceRequest,
    units: Units,
) -> list[Notice]:
    """Guardrail, elasticity, flatness, extrapolation, stock and loss notices for one result."""
    notices: list[Notice] = [search.unstable] if search.unstable is not None else []
    lo, hi, floor = float(bounds.lo), float(bounds.hi), float(bounds.floor)
    best = search.best_price
    max_change = request.guardrails.max_change_pct
    if closed_form is None:
        notices.append(
            Notice(
                level="warning",
                code="no_interior_optimum",
                message=f"The estimated elasticity, {text.number(elasticity, 2)}, is not below "
                "-1: demand is too insensitive to price for a profit peak, so profit keeps "
                "rising with price and the recommendation sits at the upper guardrail.",
            )
        )
    else:
        note = near_unit_elastic_notice(elasticity)
        if note is not None:
            notices.append(note)
        if not lo <= closed_form <= hi:
            notices.append(
                Notice(
                    level="info",
                    code="closed_form_outside_bounds",
                    message=f"The textbook best price for this elasticity, c·ε/(1+ε) = "
                    f"{units.money(closed_form)}, lies outside the allowed prices "
                    f"({units.money_range(lo, hi)}).",
                )
            )
    low, high = at_bound(np.array(best), bounds.lo, bounds.hi)
    if high:
        notices.append(
            Notice(
                level="warning",
                code="at_guardrail",
                message=f"The best price is at the upper guardrail ({signed_pct(max_change)} "
                "from today's price); the unconstrained optimum is higher.",
            )
        )
    elif low:
        which = (
            f"the cost floor (unit cost plus the minimum margin, {units.money(floor)})"
            if floor >= lo
            else f"the lower guardrail ({signed_pct(-max_change)} from today's price)"
        )
        notices.append(
            Notice(
                level="warning",
                code="at_guardrail",
                message=f"The best price is at {which}; the unconstrained optimum is lower.",
            )
        )
    note = flat_profit_notice(search.near_optimal, best, units)
    if note is not None:
        notices.append(note)

    support = price_support(history, best)
    note = extrapolation_notice(best, observed, support, "recommended price", units)
    if note is not None:
        notices.append(note)
    elif lo < observed.min or hi > observed.max:
        notices.append(
            Notice(
                level="info",
                code="curve_extrapolation",
                message=f"Parts of the profit curve lie outside the prices seen in the data "
                f"({units.money_range(observed.min, observed.max)}); the curve there is an "
                "extrapolation.",
            )
        )
    if context.price < lo:
        notices.append(
            Notice(
                level="info",
                code="current_below_floor",
                message=f"Today's price, {units.money(context.price)}, is below the cost floor, "
                f"{units.money(floor)}.",
            )
        )
    if search.profit_change is None:
        notices.append(
            Notice(
                level="info",
                code="zero_current_profit",
                message="Today's price equals the unit cost, so today's profit is zero; the "
                "gain is shown as an amount, not a percentage.",
            )
        )
    if search.current_profit.mean < 0:
        notices.append(
            Notice(
                level="warning",
                code="current_loss",
                message="Today's price is below the unit cost (a loss); the profit change is "
                "measured against the size of that loss.",
            )
        )
    if context.stock_on_hand is None:
        notices.append(
            Notice(
                level="info",
                code="no_stock_cap",
                message="Stock is unknown, so the recommendation ignores stock limits.",
            )
        )
    elif search.best_p_exceed > 0.5:
        notices.append(
            Notice(
                level="info",
                code="stock_binds",
                message=f"At the recommended price the stock of "
                f"{text.count(context.stock_on_hand, 'unit')} likely sells out (probability "
                f"{text.percent(search.best_p_exceed)}); the recommendation accounts for that.",
            )
        )
    return notices


def near_unit_elastic_notice(elasticity: float) -> Notice | None:
    """A warning when ε is close to −1, where p* = c·ε/(1+ε) reacts strongly to errors in ε."""
    if not near_unit_elastic(elasticity):
        return None
    if elasticity + ELASTICITY_ERROR >= -1.0:
        effect = (
            f"an error of {text.number(ELASTICITY_ERROR)} in it could remove the profit peak "
            "altogether"
        )
    else:
        shift = ELASTICITY_ERROR * price_sensitivity(elasticity)
        effect = (
            f"an error of {text.number(ELASTICITY_ERROR)} in it moves that price by about "
            f"{text.percent(shift)}"
        )
    return Notice(
        level="warning",
        code="near_unit_elastic",
        message=f"The elasticity, {text.number(elasticity, 2)}, is close to -1, where the "
        f"textbook best price c·ε/(1+ε) is very sensitive to estimation error: {effect}. Treat "
        "the exact price as a rough guide; profit reacts much less than the price, because the "
        "profit curve is flat near its peak.",
    )


def flat_profit_notice(near: PriceRange, best: float, units: Units) -> Notice | None:
    """Info when the near-optimal range spans at least `FLAT_PROFIT_WIDTH` of the best price."""
    if not near.max - near.min >= FLAT_PROFIT_WIDTH * best:
        return None
    return Notice(
        level="info",
        code="flat_profit",
        message=f"Profit is almost flat here: any price from "
        f"{units.money_range(near.min, near.max)} earns within "
        f"{text.percent(NEAR_OPTIMAL_SHARE)} of the best, so the exact price matters little.",
    )


def _override(requested: float | None, baseline: float | None) -> float | None:
    return requested if requested is not None else baseline
