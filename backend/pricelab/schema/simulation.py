"""Settings of the market simulator and the ground truth it records (PLAN section 6)."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import Field, field_validator, model_validator

from pricelab.schema.common import ApiModel

Personality = Literal["leader", "follower"]
"""Competitor pricing style: leaders discount ahead of events, followers copy others with a lag."""

StockoutLevel = Literal["none", "low", "medium", "high"]


class CategoryConfig(ApiModel):
    """One product category and its *true* demand parameters."""

    name: str = Field(min_length=1, max_length=40, description="Category name, e.g. 'TVs'.")
    elasticity: float = Field(
        lt=-1.0,
        ge=-6.0,
        description="True own-price elasticity ε_c. Must be below -1, otherwise raising the "
        "price always raises profit and there is no best price.",
    )
    cross_elasticity: float = Field(
        ge=0.0,
        le=3.0,
        description="True cross-price effect κ_c of the cheapest in-stock competitor price.",
    )
    price_low: float = Field(gt=0, description="Lowest typical list price in the category (GEL).")
    price_high: float = Field(gt=0, description="Highest typical list price in the category.")
    weight: float = Field(1.0, gt=0, description="Relative share of products in this category.")

    @model_validator(mode="after")
    def _price_range(self) -> CategoryConfig:
        if self.price_high <= self.price_low:
            raise ValueError("price_high must be greater than price_low")
        return self


class CompetitorConfig(ApiModel):
    name: str = Field(min_length=1, max_length=40)
    personality: Personality
    price_index: float = Field(
        1.0, gt=0.5, lt=1.5, description="Typical price level relative to our list price."
    )
    stockout_rate: float = Field(
        0.08, ge=0.0, le=0.5, description="Average share of days a product is out of stock."
    )


def default_categories() -> list[CategoryConfig]:
    return [
        CategoryConfig(
            name="TVs", elasticity=-2.2, cross_elasticity=0.9, price_low=350, price_high=2500
        ),
        CategoryConfig(
            name="Fridges", elasticity=-1.6, cross_elasticity=0.6, price_low=600, price_high=3000
        ),
        CategoryConfig(
            name="Washing machines",
            elasticity=-1.8,
            cross_elasticity=0.7,
            price_low=500,
            price_high=1800,
        ),
        CategoryConfig(
            name="Air conditioners",
            elasticity=-1.5,
            cross_elasticity=0.5,
            price_low=700,
            price_high=2500,
        ),
        CategoryConfig(
            name="Small kitchen",
            elasticity=-2.8,
            cross_elasticity=1.1,
            price_low=40,
            price_high=400,
            weight=1.5,
        ),
        CategoryConfig(
            name="Phones",
            elasticity=-2.4,
            cross_elasticity=1.0,
            price_low=250,
            price_high=3000,
            weight=1.2,
        ),
    ]


def default_competitors() -> list[CompetitorConfig]:
    return [
        CompetitorConfig(
            name="Rival A", personality="leader", price_index=0.98, stockout_rate=0.06
        ),
        CompetitorConfig(
            name="Rival B", personality="follower", price_index=1.00, stockout_rate=0.10
        ),
        CompetitorConfig(
            name="Rival C", personality="follower", price_index=1.03, stockout_rate=0.08
        ),
        CompetitorConfig(
            name="Rival D", personality="leader", price_index=0.96, stockout_rate=0.12
        ),
    ]


class SimulationConfig(ApiModel):
    """Everything the simulator needs. The same config and seed always give the same market."""

    seed: int = Field(42, ge=0, le=2**31 - 1)
    start_date: date = date(2024, 1, 1)
    n_days: int = Field(730, ge=120, le=1460, description="Length of the history in days.")
    n_products: int = Field(200, ge=12, le=1000)
    categories: list[CategoryConfig] = Field(
        default_factory=default_categories, min_length=1, max_length=12
    )
    competitors: list[CompetitorConfig] = Field(default_factory=default_competitors, max_length=8)
    holiday_strength: float = Field(
        1.0, ge=0.0, le=3.0, description="Multiplier on the default holiday and event lifts."
    )
    stockout_level: StockoutLevel = Field(
        "medium", description="How often our shop runs out of stock ('none' disables censoring)."
    )
    price_endogeneity: float = Field(
        0.5,
        ge=0.0,
        le=2.0,
        description="How strongly our price reacts to unobserved demand shocks. 0 removes the "
        "endogeneity, so a controlled regression is unbiased.",
    )
    cost_shock_sd: float = Field(
        0.06,
        ge=0.0,
        le=0.3,
        description="Standard deviation of log supplier-cost shocks: the instrument for M4. "
        "0 disables the instrument.",
    )
    competitor_stockout_effect: float = Field(
        0.4, ge=0.0, le=2.0, description="True ρ: lift per unit share of competitors out of stock."
    )
    demand_shock_ar: float = Field(0.6, ge=0.0, le=0.95, description="AR(1) coefficient φ.")
    demand_shock_sd: float = Field(0.15, ge=0.0, le=1.0, description="Innovation sd of the shock.")
    dispersion: float = Field(
        4.0,
        gt=0.0,
        le=100.0,
        description="Negative-binomial size θ: variance = λ + λ²/θ (larger is closer to Poisson).",
    )

    @field_validator("categories")
    @classmethod
    def _unique_categories(cls, value: list[CategoryConfig]) -> list[CategoryConfig]:
        names = [c.name for c in value]
        if len(set(names)) != len(names):
            raise ValueError("category names must be unique")
        return value

    @field_validator("competitors")
    @classmethod
    def _unique_competitors(cls, value: list[CompetitorConfig]) -> list[CompetitorConfig]:
        names = [c.name for c in value]
        if len(set(names)) != len(names):
            raise ValueError("competitor names must be unique")
        return value


class SimulationTruth(ApiModel):
    """The true parameters behind a simulated market (saved as `truth.json`).

    Log-scale effects: an event lift `h` multiplies expected demand by `exp(h)`.
    """

    config: SimulationConfig
    elasticity: dict[str, float] = Field(description="ε_c by category.")
    cross_elasticity: dict[str, float] = Field(description="κ_c by category.")
    event_lifts: dict[str, float] = Field(description="h_e by event key (log scale).")
    competitor_stockout_effect: float = Field(description="ρ.")
    dispersion: float = Field(description="θ.")
    demand_shock_ar: float = Field(description="φ.")
    demand_shock_sd: float
    price_endogeneity: float
    day_of_week: list[float] = Field(
        min_length=7, max_length=7, description="Log effects Monday..Sunday (mean zero)."
    )
    competitor_personalities: dict[str, Personality]
    extra: dict[str, float] = Field(
        default_factory=dict,
        description="Any further true parameters the simulator uses, by term key.",
    )
    notes: list[str] = Field(default_factory=list)
