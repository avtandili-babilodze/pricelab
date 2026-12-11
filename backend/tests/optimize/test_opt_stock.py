"""Expected sales under a stock cap: the closed form, the day aggregation, the edge cases."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from pricelab.optimize.stock import WindowDemand, capped_sales, sum_over_periods

SUPPORT = np.arange(0, 4000)


def nb_pmf(mean: float, size: float) -> np.ndarray:
    if np.isinf(size):
        return stats.poisson.pmf(SUPPORT, mean)
    return stats.nbinom.pmf(SUPPORT, size, size / (size + mean))


def brute_force(pmf: np.ndarray, stock: float) -> tuple[float, float]:
    """E[min(D, s)] and P(D > s) by summing over the support."""
    return float(np.sum(np.minimum(SUPPORT, stock) * pmf)), float(pmf[stock < SUPPORT].sum())


def exact_sum_pmf(means: list[float], size: float) -> np.ndarray:
    """The exact pmf of a sum of independent NB days, by convolution."""
    pmf = np.zeros_like(SUPPORT, dtype=float)
    pmf[0] = 1.0
    for mean in means:
        pmf = np.convolve(pmf, nb_pmf(mean, size))[: len(SUPPORT)]
    return pmf


@pytest.mark.parametrize(
    ("mean", "size", "stock"),
    [
        (10.0, 4.0, 7.0),
        (10.0, 4.0, 7.6),  # fractional stock
        (3.0, 0.5, 0.4),  # very overdispersed, stock below one unit
        (50.0, 2.0, 120.0),  # cap rarely binds
        (40.0, 1e6, 35.0),  # near-Poisson NB
        (20.0, np.inf, 18.3),  # Poisson
        (5.0, 2.0, 0.0),  # no stock at all
        (0.0, 2.0, 3.0),  # no demand at all
    ],
)
def test_capped_sales_matches_brute_force(mean: float, size: float, stock: float) -> None:
    out = capped_sales(WindowDemand(np.array(mean), np.array(size)), stock)
    expected, p_exceed = brute_force(nb_pmf(mean, size), stock)
    assert float(out.expected) == pytest.approx(expected, rel=1e-9, abs=1e-12)
    assert float(out.p_exceed) == pytest.approx(p_exceed, rel=1e-9, abs=1e-12)


def test_unknown_stock_means_no_cap() -> None:
    out = capped_sales(WindowDemand(np.array([5.0, 9.0]), np.array([2.0, np.inf])), np.nan)
    np.testing.assert_allclose(out.expected, [5.0, 9.0])
    assert np.isnan(out.p_exceed).all()


def test_capped_sales_is_monotone_and_bounded() -> None:
    stock = np.linspace(0.0, 300.0, 1201)
    out = capped_sales(WindowDemand(np.array(20.0), np.array(3.0)), stock)
    assert np.all(np.diff(out.expected) >= -1e-12)  # more stock never sells less
    assert np.all(np.diff(out.p_exceed) <= 1e-12)  # ... and never runs out more often
    assert np.all(out.expected <= np.minimum(20.0, stock) + 1e-12)
    assert out.expected[-1] == pytest.approx(20.0, rel=1e-3)


def test_broadcasting_over_draws_scenarios_and_prices() -> None:
    rng = np.random.default_rng(1)
    mu = rng.uniform(0.5, 4.0, size=(30, 2, 5, 7))  # draws, scenarios, prices, days
    demand = sum_over_periods(mu, 4.0)
    out = capped_sales(demand, np.array([[10.0], [np.nan]]))  # one stock per scenario
    assert out.expected.shape == (30, 2, 5)
    np.testing.assert_allclose(out.expected[:, 1], mu[:, 1].sum(axis=-1))  # no cap
    assert np.all(out.expected[:, 0] <= 10.0)


def test_equal_days_aggregate_exactly() -> None:
    """With equal daily means, Σ NB(μ, θ) is exactly NB(Tμ, Tθ): moment matching finds it."""
    days, mean, theta = 7, 2.5, 3.0
    demand = sum_over_periods(np.full(days, mean), theta)
    assert float(demand.mean) == pytest.approx(days * mean)
    assert float(demand.size) == pytest.approx(days * theta)
    exact = exact_sum_pmf([mean] * days, theta)
    for stock in (5.0, 12.0, 17.5, 30.0):
        out = capped_sales(demand, stock)
        expected, p_exceed = brute_force(exact, stock)
        assert float(out.expected) == pytest.approx(expected, rel=1e-8)
        assert float(out.p_exceed) == pytest.approx(p_exceed, rel=1e-8)


@pytest.mark.parametrize(
    ("theta", "max_rel_error", "max_p_error"),
    [(1.0, 0.007, 0.011), (4.0, 0.001, 0.003), (20.0, 0.0002, 0.0005)],
)
def test_unequal_days_moment_matching_error_is_small(
    theta: float, max_rel_error: float, max_p_error: float
) -> None:
    """A week with a slow start and a strong weekend: the moment-matched NB vs. the exact sum.

    The approximation keeps the mean and the variance exactly. The capped expectation and the
    stockout probability are compared with the exact convolution of the daily pmfs over a range
    of stock levels; the bounds are the measured worst cases (rounded up), so a regression in
    the aggregation would show.
    """
    means = [2.0, 2.0, 2.0, 2.0, 3.0, 6.0, 8.0]
    demand = sum_over_periods(np.array(means), theta)
    exact = exact_sum_pmf(means, theta)
    exact_var = float(np.sum(SUPPORT**2 * exact) - np.sum(SUPPORT * exact) ** 2)
    approx_var = float(demand.mean + demand.mean**2 / demand.size)
    assert approx_var == pytest.approx(exact_var, rel=1e-6)
    for stock in np.linspace(0.3, 1.8, 12) * sum(means):
        out = capped_sales(demand, stock)
        expected, p_exceed = brute_force(exact, stock)
        assert abs(float(out.expected) / expected - 1.0) < max_rel_error
        assert abs(float(out.p_exceed) - p_exceed) < max_p_error


def test_moment_matching_known_limit_for_extreme_days() -> None:
    """A documented limit: one day with 10x the demand of the others and θ = 0.5.

    The sum is then far from any single NB; the expected sales are off by up to about 7%
    (measured: 6.9%). Real weekly patterns are much milder (see the test above).
    """
    means = [1.0] * 6 + [10.0]
    demand = sum_over_periods(np.array(means), 0.5)
    exact = exact_sum_pmf(means, 0.5)
    errors = [
        abs(float(capped_sales(demand, stock).expected) / brute_force(exact, stock)[0] - 1.0)
        for stock in np.linspace(0.3, 1.8, 12) * sum(means)
    ]
    assert 0.03 < max(errors) < 0.075


def test_moment_matching_agrees_with_per_day_monte_carlo() -> None:
    """The alternative the docs mention: simulate each day's NB draw and cap the total."""
    rng = np.random.default_rng(7)
    means, theta, stock, n = np.array([1.0, 1.5, 2.0, 2.0, 2.5, 5.0, 7.0]), 2.0, 22.0, 400_000
    daily = rng.negative_binomial(theta, theta / (theta + means), size=(n, len(means)))
    capped = np.minimum(daily.sum(axis=1), stock)
    out = capped_sales(sum_over_periods(means, theta), stock)
    se = capped.std() / np.sqrt(n)
    assert abs(float(out.expected) - capped.mean()) < 4 * se + 0.002 * capped.mean()
    p_mc = float(np.mean(daily.sum(axis=1) > stock))
    assert float(out.p_exceed) == pytest.approx(p_mc, abs=0.01)


def test_poisson_dispersion_none_is_exact_for_unequal_days() -> None:
    means = [1.0, 4.0, 9.0]
    demand = sum_over_periods(np.array(means), None)
    assert np.isinf(demand.size)
    out = capped_sales(demand, 11.0)
    expected, _ = brute_force(stats.poisson.pmf(SUPPORT, sum(means)), 11.0)
    assert float(out.expected) == pytest.approx(expected, rel=1e-10)
