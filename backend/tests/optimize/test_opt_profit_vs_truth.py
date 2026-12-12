"""What a wrong best price costs: TRUE profit at the recommendation vs. at the true optimum.

`test_opt_vs_truth.py` measures how far the recommended *price* lands from the true optimum on
the default simulated market (200 products, 730 days, seed 42). This file measures what that
costs in *profit*, using the simulator's true expected demand (`opt_truth`):

    profit given up = 1 − π_true(p̂) / π_true(p*),     π_true(p) = (p − c) · E_true[demand(p)],

with p̂ the recommendation and p* the true optimum under the same guardrails. Both are
evaluated in the same window (the 7 days after the data, with their calendar events and the
latest competitor prices) and without a stock cap, which the true-demand helper does not model.

Why the money loss is small even where the price is far off: near its peak the profit curve is
flat, so the loss is second order in the price error. With δ = log(p̂ / p*) and the true
constant elasticity ε,

    π(p̂) / π(p*) = ((p̂ − c) / (p* − c)) · (p̂ / p*)^ε   (exactly),
    profit given up ≈ ½ · ε(1 + ε) · δ²              (second order: ½ · π''(p*) · Δp² / π(p*)).

Measured with M4 (seed 42), cost set so that the true optimum is today's price, guardrails ±90%:

| Category         | true ε | M4 ε̂  | price vs. p* | profit given up | p* in near-optimal range |
|------------------|--------|-------|--------------|-----------------|--------------------------|
| Air conditioners | −1.5   | −1.68 | −17.4%       | 1.56%           | no (range 0.73-0.95 p*)  |
| Fridges          | −1.6   | −1.70 | −9.2%        | 0.48%           | yes                      |
| Washing machines | −1.8   | −1.85 | −3.1%        | 0.08%           | yes                      |
| TVs              | −2.2   | −2.22 | −0.9%        | 0.01%           | yes                      |
| Phones           | −2.4   | −2.48 | −2.3%        | 0.09%           | yes                      |
| Small kitchen    | −2.8   | −2.94 | −2.6%        | 0.19%           | yes                      |

M2 (biased towards zero by the market's price endogeneity) overprices by +2.7% to +24.9% and
gives up 0.18% to 2.91% (mean 1.30%, vs. 0.40% for M4); the true optimum is inside its
near-optimal range in 3 of 6 categories.

Not marked slow: the whole file takes about 8 s (simulating and fitting the market is most of
it). Its numbers depend on the fitted models, so the assertions check properties with some room
and the docstrings record the measured values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pricelab.models.forward import DriversFit, fit_drivers
from pricelab.optimize import best_price, best_price_table, what_if
from pricelab.optimize.best_price import (
    FLAT_PROFIT_WIDTH,
    guardrail_bounds,
    near_unit_elastic,
)
from pricelab.optimize.context import (
    baseline_scenario,
    latest_inputs,
    product_histories,
    resolve_window,
    scenario_table,
)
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
from tests.optimize.opt_truth import true_expected_demand, true_window_demand, without_stock

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")

WIDE = Guardrails(max_change_pct=90.0)


@pytest.fixture(scope="module")
def market() -> tuple[Dataset, DriversFit]:
    """The default market without its stock columns (no cap anywhere), fitted with M2 and M4.

    The models are fitted on the full data; they still predict the stock-free copy (their
    low-stock term is 0 for an unknown stock).
    """
    dataset = simulate_market(SimulationConfig(), dataset_id="opt-profit-default")
    fit = fit_drivers(dataset, DriversConfig(models=["M2", "M4"]))
    return without_stock(dataset), fit


def one_product_per_category(dataset: Dataset) -> dict[str, str]:
    first = dataset.products.sort_values("product_id").groupby("category")["product_id"].first()
    return {str(c): str(p) for c, p in first.items()}


def given_up(market: tuple[Dataset, DriversFit], model_id: str) -> pd.DataFrame:
    """Per category: the recommendation, the true profit it gives up, and its notices.

    The cost is set so that the TRUE optimum c·ε/(1+ε) is exactly today's price p₀, well inside
    the ±90% guardrails.
    """
    dataset, fit = market
    truth = dataset.truth
    assert truth is not None
    rows = []
    for category, pid in one_product_per_category(dataset).items():
        eps = truth.elasticity[category]
        inputs = what_if(dataset, fit, WhatIfRequest(product_id=pid, n_draws=50)).baseline_inputs
        p_true = inputs.price
        cost = p_true * (1.0 + eps) / eps
        result = best_price(
            dataset,
            fit,
            BestPriceRequest(product_id=pid, unit_cost=cost, guardrails=WIDE, model_id=model_id),
        )
        p_hat = result.recommended_price

        def true_profit(price: float, inputs=inputs, cost=cost) -> float:
            demand = true_window_demand(dataset, inputs.model_copy(update={"price": price}))
            return (price - cost) * demand

        ratio = true_profit(p_hat) / true_profit(p_true)
        exact = (p_hat - cost) / (p_true - cost) * (p_hat / p_true) ** eps
        delta = np.log(p_hat / p_true)
        near = result.near_optimal_range
        rows.append(
            {
                "category": category,
                "eps": eps,
                "eps_hat": result.elasticity_used,
                "price_error": p_hat / p_true - 1.0,
                "given_up": 1.0 - ratio,
                "exact_ratio": exact,
                "ratio": ratio,
                "second_order": 0.5 * eps * (1.0 + eps) * delta**2,
                "in_near_range": near.min <= p_true <= near.max,
                "near_width": (near.max - near.min) / p_hat,
                "codes": {n.code for n in result.notices},
            }
        )
    table = pd.DataFrame(rows).set_index("category")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(f"\n{model_id}\n{table.drop(columns='codes')}")
    return table


@pytest.fixture(scope="module")
def m4(market) -> pd.DataFrame:
    return given_up(market, "M4")


def test_profit_given_up_is_small_even_where_the_price_is_far_off(m4: pd.DataFrame) -> None:
    """Measured (M4): the price misses by up to 17.4%, the profit by at most 1.56%.

    Profit given up: Air conditioners 1.56% (price −17.4%), Fridges 0.48% (−9.2%), Washing
    machines 0.08% (−3.1%), TVs 0.01% (−0.9%), Phones 0.09% (−2.3%), Small kitchen 0.19%
    (−2.6%). Mean 0.40%, median 0.14%.
    """
    assert m4["price_error"].abs().max() > 0.15  # the price really is far off somewhere
    assert m4["given_up"].min() >= 0.0  # nothing beats the true optimum
    assert m4["given_up"].max() < 0.03
    assert m4["given_up"].median() < 0.005
    # The truth helper is the constant-elasticity curve the closed form assumes.
    np.testing.assert_allclose(m4["ratio"], m4["exact_ratio"], rtol=1e-9)


def test_the_loss_is_second_order_in_the_price_error(m4: pd.DataFrame) -> None:
    """profit given up ≈ ½ ε(1+ε) δ² with δ = log(p̂/p*), i.e. ½ π''(p*) Δp² relative to π(p*).

    Measured: the approximation is within 12% of the exact loss (Air conditioners: 1.37% vs.
    1.56%; the cubic term matters most for the largest error); for the four products whose
    price is off by less than 4% it is within 4%.
    """
    relative = m4["second_order"] / m4["given_up"]
    assert relative.between(0.8, 1.1).all()
    small = m4["price_error"].abs() < 0.04
    assert relative[small].between(0.93, 1.07).all()


def test_true_optimum_and_the_near_optimal_range(m4: pd.DataFrame) -> None:
    """Measured (M4): the true optimum lies inside the near-optimal range (prices within 1% of
    the best estimated profit) in 5 of 6 categories. Air conditioners is the miss: its range is
    0.73-0.95 p*, so p* is 5% above it, and it gives up 1.56% of the true profit, a little more
    than the 1% the range is about (the model's curve, with ε̂ = −1.68, is not the true one).
    """
    assert m4["in_near_range"].sum() >= 5
    # Inside the range, the true loss stays near the range's 1% promise.
    assert (m4.loc[m4["in_near_range"], "given_up"] < 0.01).all()


def test_flat_profit_and_near_unit_elastic_notices(m4: pd.DataFrame) -> None:
    """Measured (M4) near-optimal range widths: 27% of the price (Air conditioners), 26%
    (Fridges), 23% (Washing machines), 17% (TVs), 15% (Phones), 12% (Small kitchen). So
    `flat_profit` (width ≥ 20%) is on for the three categories with ε̂ above −2, and
    `near_unit_elastic` (−1.75 < ε̂ < −1) for Air conditioners and Fridges, the two with the
    largest price errors (−17% and −9%).
    """
    for category, row in m4.iterrows():
        assert ("flat_profit" in row["codes"]) == (row["near_width"] >= FLAT_PROFIT_WIDTH), category
        assert ("near_unit_elastic" in row["codes"]) == near_unit_elastic(row["eps_hat"])
        if abs(row["price_error"]) > 0.05:  # a far-off price comes with the flatness note
            assert "flat_profit" in row["codes"], category
    worst = m4["price_error"].abs().idxmax()
    assert {"flat_profit", "near_unit_elastic"} <= m4.loc[worst, "codes"]


def test_the_biased_model_gives_up_more(market, m4: pd.DataFrame) -> None:
    """Measured (M2): price +15.4% (Air conditioners), +24.9% (Fridges), +24.7% (Washing
    machines), +11.2% (TVs), +7.0% (Phones), +2.7% (Small kitchen); profit given up 0.70%,
    2.02%, 2.91%, 1.32%, 0.70%, 0.18% (mean 1.30% vs. 0.40% for M4). The true optimum is in the
    near-optimal range in 3 of 6 categories.
    """
    m2 = given_up(market, "M2")
    assert (m2["price_error"] > 0).all()  # elasticities biased towards zero: overpricing
    assert m2["given_up"].mean() > 2 * m4["given_up"].mean()
    assert m2["given_up"].max() < 0.04
    assert m2["in_near_range"].sum() < m4["in_near_range"].sum()


def test_category_table_with_the_data_costs(market) -> None:
    """The realistic setting: every product with its own cost from the data and the default ±20%
    guardrails. The true optimum is clip(c·ε/(1+ε), guardrails), since the true profit is
    single-peaked.

    Measured (M4): profit given up mean 0.026%, at most 0.19%; 81% of the 200 recommendations sit
    at the same price as the true constrained optimum (mostly both at the +20% guardrail: the
    simulated shop underprices). M2: mean 0.038%, at most 0.97%.
    """
    dataset, fit = market
    truth = dataset.truth
    assert truth is not None
    window, _ = resolve_window(dataset, None, 7)
    latest = latest_inputs(product_histories(dataset), window.start)
    category = dataset.products.set_index(dataset.products["product_id"].astype("str"))["category"]
    report = {}
    for model_id in ("M4", "M2"):
        table = best_price_table(dataset, fit, BestPriceTableRequest(model_id=model_id))
        scenarios, prices = [], []
        for row in table.rows:
            assert row.recommended_price is not None
            assert row.unit_cost is not None
            scenario, _ = baseline_scenario(row.product_id, latest.loc[row.product_id], window)
            eps = truth.elasticity[category[row.product_id]]
            bounds = guardrail_bounds(scenario.price, row.unit_cost, table.guardrails)
            p_true = float(np.clip(row.unit_cost * eps / (1 + eps), bounds.lo, bounds.hi))
            scenarios.append(scenario)
            prices.append([row.recommended_price, p_true])
        price = np.array(prices)
        demand = true_expected_demand(dataset, scenario_table(window, scenarios, price))
        demand = demand.reshape(len(scenarios), 2, len(window.dates)).sum(axis=2)
        cost = np.array([[row.unit_cost] for row in table.rows])
        profit = (price - cost) * demand
        lost = 1.0 - profit[:, 0] / profit[:, 1]
        same = np.isclose(price[:, 0], price[:, 1], rtol=1e-6)
        report[model_id] = (lost.mean(), lost.max(), same.mean())
        print(f"{model_id}: mean {lost.mean():.3%}, max {lost.max():.3%}, same {same.mean():.0%}")
        assert lost.min() > -1e-9
    assert report["M4"][0] < 0.001
    assert report["M4"][1] < 0.005
    assert report["M2"][1] < 0.02
    assert report["M4"][2] > 0.7
