"""What-if engine and best-price optimiser (PLAN 7.4, 7.5). Owner: track 6.

All three functions work from a fitted drivers model (`DriversFit`) through the shared
`DemandModel` interface of `models.demand`, so they work with any model of the M0-M4 ladder.

Common rules:

- **Baseline.** Inputs the request leaves null take the product's latest observed value before
  the scenario starts: price, list price, cheapest in-stock competitor price and competitor
  out-of-stock share, unit cost (`own_sales.cost`, else `products.unit_cost`), and the stock
  left after the latest period (its starting stock minus its sales; nothing is restocked inside
  the window). The window starts the day after the data ends unless given, and lasts `days`
  days (7 by default). Events are the calendar's events on those days.
- **Predictions.** Expected demand per period from `predict_mean`; the window total D is a
  moment-matched negative binomial; expected sales E[min(D, stock)] and P(D > stock) are exact
  for that distribution (`stock`).
- **Uncertainty.** A parametric bootstrap over `draw_params`, seeded from (dataset, product,
  model) so that every scenario of a product uses the same draws; 95% intervals are the 2.5%
  and 97.5% quantiles; changes vs. the baseline compare both under the same draw.
- **Model choice.** `model_id=None` uses the primary model. An explicitly requested model that
  was not fitted raises `InvalidInput`; a primary model missing from the fit raises
  `AnalysisNotReady` (run Drivers again).
- **Errors.** An unknown product raises `NotFound`; impossible combinations (a price above the
  given list price, unknown events, a start date before the product's data, guardrails that
  leave no price) raise `InvalidInput`.
"""

from __future__ import annotations

from pricelab.models.forward import DriversFit
from pricelab.optimize.best_price import run_best_price
from pricelab.optimize.table import run_best_price_table
from pricelab.optimize.whatif import run_what_if
from pricelab.schema import (
    BestPriceRequest,
    BestPriceResult,
    BestPriceTable,
    BestPriceTableRequest,
    Dataset,
    WhatIfRequest,
    WhatIfResult,
)

__all__ = ["best_price", "best_price_table", "what_if"]


def what_if(dataset: Dataset, fit: DriversFit, request: WhatIfRequest) -> WhatIfResult:
    """Predict one scenario against the no-change baseline, with 95% bootstrap intervals.

    Events: `events=None` uses the calendar's events on their own days; `[]` switches all off;
    a list keeps listed calendar events on their calendar days and switches listed events the
    calendar does not have in the window on for the whole window. A unit cost in the request is
    a scenario input, and also fills the baseline's cost when the data has none.
    """
    return run_what_if(dataset, fit, request)


def best_price(dataset: Dataset, fit: DriversFit, request: BestPriceRequest) -> BestPriceResult:
    """The profit-maximising price within the guardrails, its bootstrap range and profit curve.

    Needs a unit cost (`request.unit_cost` or the data), else raises `InvalidInput`. Also
    reports the constant-elasticity closed form c·ε/(1+ε) when ε < −1.
    """
    return run_best_price(dataset, fit, request)


def best_price_table(
    dataset: Dataset, fit: DriversFit, request: BestPriceTableRequest
) -> BestPriceTable:
    """Best-price recommendations for every product (or one category), vectorised.

    Products that cannot be optimised are listed with warning codes instead of failing the
    table (see `pricelab.optimize.table`). An unknown category raises `NotFound`.
    """
    return run_best_price_table(dataset, fit, request)
