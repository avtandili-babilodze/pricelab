"""Building blocks shared by every API model: the base class, enums, estimates and intervals."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ApiModel(BaseModel):
    """Base for every request and response model.

    - `extra="forbid"`: an unknown field is an error, so typos in mocks or requests fail loudly.
    - `allow_inf_nan=False`: JSON has no NaN or infinity; a NaN that reaches the API is a bug in
      the numbers and must be caught, not silently serialised as `null`.
    - `json_schema_serialization_defaults_required=True`: in *responses* every field is always
      present, so the generated TypeScript types mark them as required. A model used both in
      requests and responses therefore appears twice in the OpenAPI document, as `X-Input` (fields
      with defaults may be omitted) and `X-Output` (every field present).
    """

    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, json_schema_serialization_defaults_required=True
    )


ModelId = Literal["M0", "M1", "M2", "M3", "M4"]
"""The forward-model ladder (PLAN section 7.1).

- M0 naive OLS of log(1+sales) on log price;
- M1 controlled negative-binomial GLM with fixed effects and clustered standard errors;
- M2 M1 plus the censored (stockout-corrected) likelihood;
- M3 per-category elasticities with empirical-Bayes shrinkage;
- M4 instrumented price (supplier cost shocks), on top of the stockout correction.
"""

Language = Literal["en", "ka"]
"""Language of AI explanations: English or Georgian."""

Frequency = Literal["daily", "weekly", "irregular"]

DataSource = Literal["simulated", "upload", "sample"]

PriceUnit = Literal["currency", "share_of_list_price"]
"""What a price number means.

- `currency`: money, in the dataset's `currency` (an ISO 4217 code such as "GEL") when known;
- `share_of_list_price`: a fraction of the product's list price, so 0.8 means 20% off. The real
  sample publishes prices this way (its source hides the shop's actual prices).
"""

TableName = Literal["own_sales", "competitor_prices", "products", "calendar"]

TermGroup = Literal[
    "own_price",
    "cross_price",
    "event",
    "competitor_stockout",
    "own_stock",
    "seasonality",
    "control_function",
    "competitor_behaviour",
    "dispersion",
    "other",
]
"""What kind of effect a model term measures. The UI groups estimates by this."""


class Notice(ApiModel):
    """A message for the user about a result: something dropped, degraded or suspicious."""

    level: Literal["info", "warning", "error"]
    code: str = Field(description="Stable machine-readable code, e.g. 'no_competitor_data'.")
    message: str = Field(description="Plain-English sentence shown in the UI.")


class Interval(ApiModel):
    """A central value with a two-sided interval at the given level (default 95%).

    For what-if and best-price results, `mean` is the plug-in prediction at the estimated
    parameters, and `lo`/`hi` are the 2.5%/97.5% quantiles over parameter draws: they show
    how sure the model is about the expected value, not the day-to-day noise of sales.
    """

    mean: float
    lo: float
    hi: float
    level: float = Field(0.95, gt=0, lt=1)


class Estimate(ApiModel):
    """One estimated model parameter with its 95% confidence interval.

    For log-link models (M1 to M4) a coefficient `b` on an indicator (an event, for example) is a
    multiplicative lift: `effect_pct = 100 * (exp(b) - 1)`. A coefficient on a log price is an
    elasticity and has no `effect_pct`.
    """

    term: str = Field(
        description="Stable key, e.g. 'elasticity:tvs', 'cross:tvs', 'event:new_year', 'rho'."
    )
    label: str = Field(description="Human label, e.g. 'Own-price elasticity: TVs'.")
    group: TermGroup
    category: str | None = Field(None, description="The category, for per-category terms.")
    estimate: float
    std_error: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    p_value: float | None = None
    effect_pct: float | None = Field(None, description="100*(exp(estimate)-1) for lifts.")
    effect_pct_ci_low: float | None = None
    effect_pct_ci_high: float | None = None
    true_value: float | None = Field(
        None, description="The simulator's true value (simulated data only)."
    )


class ErrorResponse(ApiModel):
    """Body of every 4xx/5xx response."""

    detail: str
    code: str
