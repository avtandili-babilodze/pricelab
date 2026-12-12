"""What-if and best price against the simulator's TRUE parameters, on the default market (slow).

The default market (200 products, 730 days, seed 42) is fitted with M2 and M4. Because the
simulator's demand is constant-elasticity in the own price, the true effect of a price change
and the true profit-maximising price are known exactly:

    true change of demand for a 1% cut  = 0.99^ε − 1,
    true optimum (no stock cap)          = c · ε / (1 + ε),

with ε the category's true elasticity, and the true expected demand of any scenario comes from
`opt_truth.true_expected_demand`. M4 (the primary model) is the one that should match; M2 is
biased by the price endogeneity of the default market and is not tested against the truth.

Run with: pytest tests/optimize -m slow
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from pricelab.models.forward import DriversFit, fit_drivers
from pricelab.optimize import best_price, best_price_table, what_if
from pricelab.schema import (
    BestPriceRequest,
    BestPriceTableRequest,
    Dataset,
    DriversConfig,
    Guardrails,
    SimulationConfig,
    WhatIfRequest,
)
from pricelab.sim import simulate_market
from tests.optimize.opt_truth import true_optimum, true_window_demand, without_stock

pytestmark = [pytest.mark.slow, pytest.mark.filterwarnings("error::RuntimeWarning")]


@pytest.fixture(scope="module")
def market() -> tuple[Dataset, DriversFit]:
    dataset = simulate_market(SimulationConfig(), dataset_id="opt-real-default")
    return dataset, fit_drivers(dataset, DriversConfig(models=["M2", "M4"]))


@pytest.fixture(scope="module")
def baselines(market) -> pd.DataFrame:
    """The M4 baseline of every product next to its true expected demand."""
    dataset, fit = market
    rows = []
    for pid in sorted(dataset.products["product_id"].astype("str")):
        result = what_if(dataset, fit, WhatIfRequest(product_id=pid, n_draws=300))
        demand = result.baseline.demand
        rows.append(
            {
                "product_id": pid,
                "model": demand.mean,
                "lo": demand.lo,
                "hi": demand.hi,
                "truth": true_window_demand(dataset, result.baseline_inputs),
            }
        )
    table = pd.DataFrame(rows)
    table["ratio"] = table["model"] / table["truth"]
    table["covered"] = (table["lo"] <= table["truth"]) & (table["truth"] <= table["hi"])
    return table


def one_product_per_category(dataset: Dataset) -> dict[str, str]:
    first = dataset.products.sort_values("product_id").groupby("category")["product_id"].first()
    return {str(c): str(p) for c, p in first.items()}


# --------------------------------------------------------------------------- what-if


def test_baseline_demand_matches_the_truth(baselines: pd.DataFrame) -> None:
    """Measured (seed 42): median ratio 1.008, 5%-95% of products 0.93-1.09, total 1.020."""
    ratio = baselines["ratio"]
    assert ratio.median() == pytest.approx(1.0, abs=0.03)
    assert ratio.quantile(0.05) > 0.85
    assert ratio.quantile(0.95) < 1.15
    assert baselines["model"].sum() / baselines["truth"].sum() == pytest.approx(1.0, abs=0.05)


def test_baseline_demand_intervals_cover_the_truth(baselines: pd.DataFrame) -> None:
    """95% intervals on the 7-day baseline demand cover the true expected demand.

    History: 63% until the covariance included each product effect's own sampling variance
    (engine.own_effect_variance), 90.0% with the plain Bartlett HAC, 92.0% (184 of 200) with its
    fixed-b correction. The intervals carry parameter uncertainty only.

    Why not 95% on this one market: all 200 products share the same errors in the season,
    competitor-price, elasticity and event coefficients. In seed 42 those errors happened to
    push every window the same way by about one of their standard errors (tied worst of 20
    markets checked), which costs about 3 points here. Over 20 default markets (seeds 42 and
    1-19, 4,000 product windows) the same intervals cover 94.4% (per market 92.0%-97.0%), and
    the matching normal intervals 95.2%; the difference is the 300-draw percentile interval,
    which numpy's default quantile makes slightly too narrow. The upper bound catches intervals
    that grow needlessly wide.
    """
    coverage = baselines["covered"].mean()
    print(f"baseline demand interval coverage: {coverage:.1%}")
    assert 0.90 <= coverage <= 0.98


def test_one_percent_cut_matches_the_true_elasticity(market) -> None:
    """Measured (seed 42): the paired 95% interval covers the true effect in 5 of 6 categories;
    the point effects are 1-12% (mean 5%) away from the true ones."""
    dataset, fit = market
    data = without_stock(dataset)
    truth = dataset.truth
    assert truth is not None
    covered, deviation = [], []
    for category, pid in one_product_per_category(dataset).items():
        p0 = what_if(data, fit, WhatIfRequest(product_id=pid, n_draws=50)).baseline_inputs.price
        change = what_if(data, fit, WhatIfRequest(product_id=pid, price=0.99 * p0)).change
        true_effect = 100 * (0.99 ** truth.elasticity[category] - 1)
        covered.append(change.sales_pct.lo <= true_effect <= change.sales_pct.hi)
        deviation.append(abs(change.sales_pct.mean / true_effect - 1))
    assert sum(covered) >= 5
    assert np.mean(deviation) < 0.10


# --------------------------------------------------------------------------- best price


def test_best_price_finds_the_true_optimum(market) -> None:
    """The cost is chosen so that the TRUE optimum c·ε/(1+ε) is today's price.

    Measured (seed 42): recommended / true optimum − 1 = −0.9% (TVs), −2.3% (Phones), −2.6%
    (Small kitchen), −3.1% (Washing machines), −9.2% (Fridges), −17% (Air conditioners); the
    last two have ε near −1, where d log p*/dε = 1/(ε(1+ε)) is large. The recommended range
    covers the true optimum in 5 of 6 categories.
    """
    dataset, fit = market
    truth = dataset.truth
    assert truth is not None
    covered, errors = [], []
    for category, pid in one_product_per_category(dataset).items():
        eps = truth.elasticity[category]
        p0 = what_if(dataset, fit, WhatIfRequest(product_id=pid, n_draws=50)).baseline_inputs.price
        cost = p0 * (1.0 + eps) / eps
        assert true_optimum(cost, eps) == pytest.approx(p0)
        result = best_price(
            dataset,
            fit,
            BestPriceRequest(
                product_id=pid,
                unit_cost=cost,
                stock_on_hand=1e9,
                guardrails=Guardrails(max_change_pct=90.0),
            ),
        )
        assert result.closed_form_price is not None
        assert result.recommended_price == pytest.approx(result.closed_form_price, rel=1e-6)
        covered.append(result.recommended_range.lo <= p0 <= result.recommended_range.hi)
        errors.append(result.recommended_price / p0 - 1)
    assert sum(covered) >= 5
    assert np.median(np.abs(errors)) < 0.05
    assert np.max(np.abs(errors)) < 0.25


def test_table_for_the_default_market_takes_a_few_seconds(market) -> None:
    """Measured: about 2.5-3 s for 200 products with M4 and 100 draws."""
    dataset, fit = market
    start = time.perf_counter()
    table = best_price_table(dataset, fit, BestPriceTableRequest())
    seconds = time.perf_counter() - start
    assert len(table.rows) == 200
    assert all(row.recommended_price is not None for row in table.rows)
    assert seconds < 10.0
