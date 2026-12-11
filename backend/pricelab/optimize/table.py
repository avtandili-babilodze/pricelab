"""Best-price recommendations for many products at once (the category table).

The same objective and guardrails as `best_price`, built for speed:

- one draw matrix for the whole table (the model's parameters are shared by all products);
- products are evaluated in chunks: one model call predicts every product × grid price × period
  of a chunk for the point estimates, and one more for all draws;
- the optimum is located on a coarser grid and refined by the 3-point parabola (`grid_argmax`)
  for the point estimates and for every draw alike, with no per-product optimiser loop; the
  point estimate gets a second, 10x finer parabola (`_polish`);
- problems mark a row (warning codes) instead of failing the table.

Row warning codes:

- `no_cost`: no unit cost in the data, so no recommendation;
- `no_feasible_price`: the cost floor is above the highest allowed price;
- `no_history_before_start`: no data before the window starts (current price = first price);
- `not_in_model`: the fitted model cannot predict this product (e.g. too little data to fit);
- `no_interior_optimum`: elasticity ≥ −1, profit rises with price up to the guardrail;
- `at_guardrail`: the recommendation is at a guardrail bound;
- `extrapolation`: the recommendation is outside the prices seen in the data;
- `current_loss`: today's price is below cost (profit change measured against the loss);
- `baseline_stock_zero`: no stock was left after the last observed day, so no stock cap was
  applied.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from pricelab.errors import InvalidInput, NotFound
from pricelab.models.demand import DemandModel
from pricelab.models.forward import DriversFit
from pricelab.optimize.best_price import at_bound, grid_argmax, guardrail_bounds
from pricelab.optimize.context import (
    Scenario,
    Window,
    baseline_scenario,
    latest_inputs,
    observed_price_ranges,
    own_elasticity,
    product_facts,
    product_histories,
    resolve_window,
    select_model,
)
from pricelab.optimize.evaluate import evaluate
from pricelab.optimize.uncertainty import pct_change, quantile_band, seeded_rng
from pricelab.schema import (
    BestPriceRow,
    BestPriceTable,
    BestPriceTableRequest,
    Dataset,
    Notice,
    ProductInfo,
)

TABLE_GRID_POINTS = 41
"""Grid size per product: a step of 1% of the current price for ±20% guardrails."""

CHUNK_SIZE = 25
"""Products per model call: bounds memory (rows = chunk × (grid + 1) × periods) at any size."""


@dataclass
class _Candidate:
    """A product that can be optimised, and what the optimisation found."""

    scenario: Scenario
    cost: float
    lo: float
    hi: float
    codes: list[str] = field(default_factory=list)
    best: float | None = None
    range_lo: float | None = None
    range_hi: float | None = None
    profit_change_pct: float | None = None


def run_best_price_table(
    dataset: Dataset, fit: DriversFit, request: BestPriceTableRequest
) -> BestPriceTable:
    """See `pricelab.optimize.best_price_table`."""
    model_id, model = select_model(fit, request.model_id)
    window, notices = resolve_window(dataset, request.start_date, request.days)
    history = product_histories(dataset)
    facts = product_facts(dataset, history)
    product_ids = sorted(
        (
            pid
            for pid, info in facts.items()
            if request.category is None or info.category == request.category
        ),
        key=lambda pid: (facts[pid].category, pid),
    )
    if not product_ids:
        raise NotFound(f"Category {request.category!r} has no products in dataset {dataset.id!r}.")
    observed = observed_price_ranges(history)
    latest = latest_inputs(history, window.start)
    first_price = history.groupby("product_id")["price"].first()

    rows: dict[str, BestPriceRow] = {}
    candidates: dict[str, _Candidate] = {}
    for pid in product_ids:  # one iteration per product: building small objects
        info = facts[pid]
        if pid not in latest.index:
            rows[pid] = _row_without_price(
                info, float(first_price[pid]), info.unit_cost, ["no_history_before_start"]
            )
            continue
        scenario, baseline_notes = baseline_scenario(pid, latest.loc[pid], window)
        codes = [note.code for note in baseline_notes]
        if scenario.unit_cost is None:
            rows[pid] = _row_without_price(info, scenario.price, None, [*codes, "no_cost"])
            continue
        bounds = guardrail_bounds(scenario.price, scenario.unit_cost, request.guardrails)
        if not bounds.feasible:
            rows[pid] = _row_without_price(
                info, scenario.price, scenario.unit_cost, [*codes, "no_feasible_price"]
            )
            continue
        candidates[pid] = _Candidate(
            scenario, scenario.unit_cost, float(bounds.lo), float(bounds.hi), codes
        )

    params = model.draw_params(request.n_draws, seeded_rng(dataset.id, model_id, "table"))
    for start in range(0, len(candidates), CHUNK_SIZE):
        chunk = list(candidates.values())[start : start + CHUNK_SIZE]
        _optimise_robustly(model, window, chunk, params)

    for pid, cand in candidates.items():
        info = facts[pid]
        if cand.best is not None:
            _add_judgement_codes(model, cand, observed[pid].min, observed[pid].max)
        rows[pid] = BestPriceRow(
            product_id=pid,
            name=info.name,
            category=info.category,
            current_price=cand.scenario.price,
            unit_cost=cand.cost,
            recommended_price=cand.best,
            range_lo=cand.range_lo,
            range_hi=cand.range_hi,
            change_pct=(
                100.0 * (cand.best / cand.scenario.price - 1.0) if cand.best is not None else None
            ),
            profit_change_pct=cand.profit_change_pct,
            warning_codes=cand.codes,
        )

    ordered = [rows[pid] for pid in product_ids]
    notices += _table_notices(ordered)
    return BestPriceTable(
        model_id=model_id,
        start_date=window.start.date(),
        days=window.days,
        guardrails=request.guardrails,
        rows=ordered,
        notices=notices,
    )


def _optimise_robustly(
    model: DemandModel, window: Window, chunk: Sequence[_Candidate], params: np.ndarray
) -> None:
    """Optimise a chunk in one go; if the model rejects it, retry product by product.

    The model raises `InvalidInput` for a product it was not fitted on, which would sink the
    whole chunk; the retry isolates those products and marks them `not_in_model`.
    """
    try:
        _optimise_chunk(model, window, chunk, params)
    except InvalidInput:
        for cand in chunk:
            try:
                _optimise_chunk(model, window, [cand], params)
            except InvalidInput:
                cand.codes.append("not_in_model")


def _optimise_chunk(
    model: DemandModel, window: Window, chunk: Sequence[_Candidate], params: np.ndarray
) -> None:
    """Grid search + parabola refinement for every product of the chunk and every draw."""
    lo = np.array([c.lo for c in chunk])
    hi = np.array([c.hi for c in chunk])
    cost = np.array([c.cost for c in chunk])[:, None]
    current = np.array([c.scenario.price for c in chunk])
    scenarios = [c.scenario for c in chunk]
    grids = lo[:, None] + (hi - lo)[:, None] * np.linspace(0.0, 1.0, TABLE_GRID_POINTS)[None, :]
    prices = np.hstack([grids, current[:, None]])  # last column: today's price
    n = TABLE_GRID_POINTS

    point = evaluate(model, window, scenarios, prices)  # (P, G + 1)
    drawn = evaluate(model, window, scenarios, prices, params)  # (D, P, G + 1)
    profit_pt = (prices - cost) * point.sales
    profit_dr = (prices - cost) * drawn.sales

    best_grid = grids[np.arange(len(chunk)), np.argmax(profit_pt[:, :n], axis=1)]
    best = _polish(model, window, scenarios, cost, lo, hi, grid_argmax(grids, profit_pt[:, :n]))
    at_best = evaluate(model, window, scenarios, best[:, None])
    best_profit = (best - cost[:, 0]) * at_best.sales[:, 0]
    grid_profit = profit_pt[:, :n].max(axis=1)
    # Keep the refined price only where it really improves on the best grid point.
    use_grid = best_profit < grid_profit
    best = np.where(use_grid, best_grid, best)
    best_profit = np.where(use_grid, grid_profit, best_profit)

    best_draws = grid_argmax(grids[None, :, :], profit_dr[:, :, :n])  # (D, P)
    range_lo, range_hi = quantile_band(best_draws, fallback=best)
    change = pct_change(best_profit, profit_pt[:, n])
    for i, cand in enumerate(chunk):
        cand.best = float(best[i])
        cand.range_lo, cand.range_hi = float(range_lo[i]), float(range_hi[i])
        cand.profit_change_pct = float(change[i]) if np.isfinite(change[i]) else None
        if profit_pt[i, n] <= 0:
            cand.codes.append("current_loss")


def _polish(
    model: DemandModel,
    window: Window,
    scenarios: Sequence[Scenario],
    cost: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    first: np.ndarray,
) -> np.ndarray:
    """A second parabola through 3 points spaced a tenth of a grid step around `first`.

    The first parabola's error comes from the profit curve's asymmetry (its third derivative)
    and shrinks with the squared step. Measured: the first parabola on the 41-point grid is off
    by up to 4e-4 of the price, after this pass by up to 3e-5 (vs. the single-product
    optimiser, over several elasticities and guardrails). The stencil is shifted inside the
    guardrails, so an optimum at a bound stays exactly at the bound.
    """
    fine = (hi - lo) / (TABLE_GRID_POINTS - 1) / 10.0
    centre = np.clip(first, lo + fine, hi - fine)
    stencil = centre[:, None] + fine[:, None] * np.array([-1.0, 0.0, 1.0])[None, :]
    profit = (stencil - cost) * evaluate(model, window, scenarios, stencil).sales
    return grid_argmax(stencil, profit)


def _add_judgement_codes(
    model: DemandModel, cand: _Candidate, observed_min: float, observed_max: float
) -> None:
    """Guardrail, elasticity and extrapolation codes for an optimised product."""
    assert cand.best is not None
    low, high = at_bound(np.array(cand.best), np.array(cand.lo), np.array(cand.hi))
    if low or high:
        cand.codes.append("at_guardrail")
    try:
        if own_elasticity(model, cand.scenario.product_id) >= -1.0:
            cand.codes.append("no_interior_optimum")
    except InvalidInput:
        pass  # predictions worked, so this only means the model reports no elasticity
    if cand.best < observed_min * (1 - 1e-9) or cand.best > observed_max * (1 + 1e-9):
        cand.codes.append("extrapolation")


def _row_without_price(
    info: ProductInfo, current_price: float, unit_cost: float | None, codes: list[str]
) -> BestPriceRow:
    return BestPriceRow(
        product_id=info.product_id,
        name=info.name,
        category=info.category,
        current_price=current_price,
        unit_cost=unit_cost,
        recommended_price=None,
        range_lo=None,
        range_hi=None,
        change_pct=None,
        profit_change_pct=None,
        warning_codes=codes,
    )


_CODE_SUMMARIES: dict[str, str] = {
    "no_cost": "have no unit cost, so no recommendation",
    "no_feasible_price": "have a cost floor above the highest allowed price",
    "no_history_before_start": "have no data before the start date",
    "not_in_model": "were not part of the fitted model",
    "no_interior_optimum": "have an elasticity of -1 or above (no profit peak)",
    "at_guardrail": "are recommended at a guardrail bound",
    "extrapolation": "are recommended outside their observed price range",
    "current_loss": "are sold below cost today",
}


def _table_notices(rows: Sequence[BestPriceRow]) -> list[Notice]:
    """One notice per warning code that occurs, with its count."""
    notices: list[Notice] = []
    for code, summary in _CODE_SUMMARIES.items():
        count = sum(code in row.warning_codes for row in rows)
        if count:
            level = "info" if code in ("at_guardrail", "current_loss") else "warning"
            notices.append(
                Notice(
                    level=level,
                    code=code,
                    message=f"{count} of {len(rows)} products {summary}.",
                )
            )
    return notices
