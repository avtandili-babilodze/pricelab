"""What-if scenarios and best-price recommendations (PLAN 7.4 and 7.5).

Both are computed on request (fast) from the fitted drivers model, so they need the Drivers
analysis to have run first; otherwise the API answers 409 `analysis_not_ready`.

For every input that is `null`, the baseline value from the data is used: the product's latest
price, the latest competitor situation, the calendar's events for those dates, and so on. The
response echoes the resolved values, so a first call with only `product_id` returns the baseline
that the UI uses to initialise its sliders.
"""

from __future__ import annotations

from datetime import date

from pydantic import Field

from pricelab.schema.common import ApiModel, Interval, ModelId, Notice
from pricelab.schema.datasets import ProductInfo


class PriceRange(ApiModel):
    min: float
    max: float


class ScenarioInputs(ApiModel):
    product_id: str
    start_date: date | None = Field(
        None, description="First day of the scenario; null = the day after the data ends."
    )
    days: int = Field(7, ge=1, le=28, description="Scenario length in days (7 = one week).")
    price: float | None = Field(None, gt=0, description="Our selling price.")
    original_price: float | None = Field(None, gt=0, description="Our list price.")
    competitor_price: float | None = Field(
        None, gt=0, description="Cheapest in-stock competitor price."
    )
    competitor_out_of_stock_share: float | None = Field(None, ge=0, le=1)
    stock_on_hand: float | None = Field(
        None, ge=0, description="Our stock at the start of the scenario (caps sales)."
    )
    events: list[str] | None = Field(
        None, description="Event keys active in the scenario; null = the calendar's events."
    )
    unit_cost: float | None = Field(None, ge=0)
    model_id: ModelId | None = Field(None, description="null = the primary drivers model.")


class WhatIfRequest(ScenarioInputs):
    n_draws: int = Field(
        500, ge=50, le=5000, description="Parametric-bootstrap draws for the intervals."
    )


class ResolvedScenario(ApiModel):
    """A scenario with every input filled in."""

    product_id: str
    start_date: date
    days: int
    price: float
    original_price: float
    discount_depth: float
    competitor_price: float | None
    competitor_out_of_stock_share: float | None
    stock_on_hand: float | None
    events: list[str]
    unit_cost: float | None


class OutcomeSummary(ApiModel):
    """Totals over the scenario's days, each with a 95% interval."""

    demand: Interval = Field(description="Expected demand before the stock cap.")
    expected_sales: Interval = Field(description="Expected sales, E[min(demand, stock)].")
    revenue: Interval
    profit: Interval | None = Field(description="Null when the unit cost is unknown.")
    stockout_probability: float | None = Field(
        description="P(demand exceeds stock) over the scenario; null without stock."
    )


class ChangeSummary(ApiModel):
    """Scenario vs. baseline, in percent, with intervals from paired bootstrap draws."""

    sales_pct: Interval
    revenue_pct: Interval
    profit_pct: Interval | None


class WhatIfResult(ApiModel):
    product: ProductInfo
    model_id: ModelId
    inputs: ResolvedScenario
    baseline_inputs: ResolvedScenario
    scenario: OutcomeSummary
    baseline: OutcomeSummary
    change: ChangeSummary
    observed_price_range: PriceRange = Field(
        description="Prices seen in the data; outside it the model extrapolates."
    )
    notices: list[Notice] = Field(default_factory=list)


class Guardrails(ApiModel):
    max_change_pct: float = Field(
        20.0, ge=1, le=90, description="Never move the price more than this from the current one."
    )
    min_margin_pct: float = Field(
        0.0, ge=0, le=90, description="Never price below cost * (1 + margin)."
    )


class BestPriceRequest(ApiModel):
    product_id: str
    start_date: date | None = None
    days: int = Field(7, ge=1, le=28)
    unit_cost: float | None = Field(None, ge=0, description="null = cost from the data.")
    competitor_price: float | None = Field(None, gt=0)
    competitor_out_of_stock_share: float | None = Field(None, ge=0, le=1)
    stock_on_hand: float | None = Field(None, ge=0)
    guardrails: Guardrails = Field(default_factory=Guardrails)
    model_id: ModelId | None = None
    n_draws: int = Field(300, ge=50, le=2000)


class ProfitCurvePoint(ApiModel):
    price: float
    profit_mean: float
    profit_lo: float
    profit_hi: float
    units_mean: float


class BestPriceResult(ApiModel):
    product: ProductInfo
    model_id: ModelId
    start_date: date
    days: int
    current_price: float
    unit_cost: float
    elasticity_used: float = Field(description="The product's own-price elasticity estimate.")
    recommended_price: float
    recommended_range: Interval = Field(
        description="Spread of the best price over bootstrap draws (2.5% to 97.5%)."
    )
    expected_profit: Interval
    current_profit: Interval
    profit_gain: Interval = Field(
        description="Expected profit at the recommended price minus at today's price, from "
        "paired draws (same draw for both prices)."
    )
    profit_change_pct: Interval | None = Field(
        description="The profit gain in percent of today's profit; null when today's profit is "
        "zero (today's price equals the unit cost), where a percentage has no meaning."
    )
    near_optimal_range: PriceRange = Field(
        description="Every price on the curve whose expected profit is within 1% of the best "
        "(point estimates). A wide range means the exact price matters little for profit, which "
        "is typical when demand is close to unit-elastic (elasticity near -1)."
    )
    closed_form_price: float | None = Field(
        description="c·ε/(1+ε): the constant-elasticity optimum, when ε < -1."
    )
    price_bounds: PriceRange = Field(description="The search range after the guardrails.")
    observed_price_range: PriceRange
    curve: list[ProfitCurvePoint]
    notices: list[Notice] = Field(default_factory=list)


class BestPriceTableRequest(ApiModel):
    category: str | None = Field(None, description="null = every category.")
    start_date: date | None = None
    days: int = Field(7, ge=1, le=28)
    default_cost_share: float | None = Field(
        None,
        gt=0,
        lt=1,
        description="For products with no unit cost in the data: assume unit cost = this share "
        "of the product's list price. null = such products get no recommendation.",
    )
    guardrails: Guardrails = Field(default_factory=Guardrails)
    model_id: ModelId | None = None
    n_draws: int = Field(100, ge=20, le=1000)


class BestPriceRow(ApiModel):
    product_id: str
    name: str
    category: str
    current_price: float
    unit_cost: float | None
    cost_assumed: bool = Field(
        False, description="True when unit_cost came from default_cost_share, not the data."
    )
    recommended_price: float | None = Field(description="Null when the unit cost is unknown.")
    range_lo: float | None
    range_hi: float | None
    change_pct: float | None
    profit_change_pct: float | None
    warning_codes: list[str] = Field(default_factory=list)


class BestPriceTable(ApiModel):
    model_id: ModelId
    start_date: date
    days: int
    guardrails: Guardrails
    rows: list[BestPriceRow]
    notices: list[Notice] = Field(default_factory=list)
