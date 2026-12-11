"""The negative-binomial sales distribution under a stock cap."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from pricelab.models.accuracy.predictive import (
    demand_cdf,
    expected_sales,
    mixture_sales_cdf,
    sales_cdf,
)


def _brute_expected_sales(mu: float, theta: float | None, stock: float) -> float:
    k = np.arange(0, 5000)
    pmf = (
        stats.poisson.pmf(k, mu)
        if theta is None
        else stats.nbinom.pmf(k, theta, theta / (theta + mu))
    )
    return float(np.sum(np.minimum(k, np.floor(stock)) * pmf))


@pytest.mark.parametrize("theta", [None, 0.7, 4.0, 50.0])
@pytest.mark.parametrize(("mu", "stock"), [(0.4, 1), (3.7, 5), (3.7, 2), (20.0, 15), (8.0, 0)])
def test_expected_sales_closed_form_matches_the_sum(
    mu: float, theta: float | None, stock: float
) -> None:
    closed = expected_sales(np.array([mu]), theta, np.array([float(stock)]))[0]
    assert closed == pytest.approx(_brute_expected_sales(mu, theta, stock), rel=1e-9, abs=1e-12)


def test_expected_sales_edge_cases() -> None:
    mu = np.array([5.0, 5.0, 5.0, 5.0])
    stock = np.array([np.nan, 0.0, 1e6, 3.6])  # unknown, empty, unlimited, fractional
    values = expected_sales(mu, 2.0, stock)
    assert values[0] == 5.0  # unknown stock: demand
    assert values[1] == 0.0  # nothing to sell
    assert values[2] == pytest.approx(5.0)  # the cap never binds
    assert values[3] == pytest.approx(_brute_expected_sales(5.0, 2.0, 3.0))  # whole units
    assert np.all(values <= mu)


def test_expected_sales_agrees_with_simulation() -> None:
    rng = np.random.default_rng(11)
    mu, theta, stock, n = 6.0, 3.0, 6.0, 400_000
    demand = rng.negative_binomial(theta, theta / (theta + mu), n)
    sales = np.minimum(demand, stock)
    standard_error = sales.std() / np.sqrt(n)
    expected = expected_sales(np.array([mu]), theta, np.array([stock]))[0]
    assert abs(sales.mean() - expected) < 4 * standard_error


def test_sales_cdf_jumps_to_one_at_the_stock() -> None:
    k = np.array([0.0, 2.0, 3.0, 4.0, 10.0])
    stock = np.full(5, 4.0)
    capped = sales_cdf(k, np.full(5, 6.0), 2.0, stock)
    uncapped = demand_cdf(k, np.full(5, 6.0), 2.0)
    assert capped[:3] == pytest.approx(uncapped[:3])
    assert capped[3:].tolist() == [1.0, 1.0]
    assert np.all(sales_cdf(k, np.full(5, 6.0), 2.0, np.full(5, np.nan)) == uncapped)


def test_mixture_cdf_averages_over_draws() -> None:
    k, stock = np.array([3.0]), np.array([np.nan])
    draws = np.array([[2.0], [6.0]])
    mixed = mixture_sales_cdf(k, draws, None, stock)
    assert mixed[0] == pytest.approx((stats.poisson.cdf(3, 2.0) + stats.poisson.cdf(3, 6.0)) / 2)
