"""The predictive distribution of *sales* when demand is negative binomial and stock caps it.

A fitted demand model gives, for each test row, the expected demand μ and (for a negative-
binomial model) the size θ, so demand D ~ NB(μ, θ) with Var D = μ + μ²/θ; θ = None means
Poisson. What the shop records is sales Y = min(D, S), where S is the stock at the start of the
day. The backtest scores forecasts against Y, so it needs the distribution of Y, not of D.

Expected sales, in closed form. With m = ⌊S⌋ (stock is counted in whole units):

    min(D, S) = D if D ≤ m, else S
    E[min(D, S)] = E[D·1{D ≤ m}] + S·P(D > m)

and the partial mean has a closed form because, for the NB with size r = θ and success
probability p = θ/(θ + μ), k·P_r(D = k) = μ·P_{r+1}(D = k − 1) (same p, size r + 1). Summing
over k ≤ m:

    E[min(D, S)] = μ·F_{NB(θ+1, p)}(m − 1) + S·(1 − F_{NB(θ, p)}(m))

For the Poisson the same identity holds with the Poisson CDF of the same mean in both places.
Unknown stock (NaN) means no cap: E[Y] = μ.

The CDF of sales is that of demand below the stock and 1 from the stock upwards:

    F_Y(k) = F_D(k) for k < S,  F_Y(k) = 1 for k ≥ S.

Parameter uncertainty enters as a mixture: with parameter draws β_1..β_d from the estimated
sampling distribution, F_Y(k) ≈ (1/d)·Σ_j F_Y(k | μ(β_j)) (the posterior predictive under a
flat prior, approximated by the parametric bootstrap). The dispersion θ is held at its estimate.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

_MIN_MEAN = 1e-12
"""Floor for μ so that p = θ/(θ + μ) stays below 1 and the Poisson stays well defined."""


def demand_cdf(k: np.ndarray, mu: np.ndarray, theta: float | None) -> np.ndarray:
    """P(D ≤ k) for D ~ NB(mean μ, size θ), or Poisson(μ) when θ is None. Broadcasts."""
    k_floor = np.floor(np.asarray(k, dtype=float))
    mean = np.maximum(np.asarray(mu, dtype=float), _MIN_MEAN)
    if theta is None:
        return stats.poisson.cdf(k_floor, mean)
    return stats.nbinom.cdf(k_floor, theta, theta / (theta + mean))


def _size_plus_one_cdf(k: np.ndarray, mu: np.ndarray, theta: float | None) -> np.ndarray:
    """The CDF in the partial-mean identity: NB(θ + 1, same p), or the same Poisson."""
    mean = np.maximum(np.asarray(mu, dtype=float), _MIN_MEAN)
    if theta is None:
        return stats.poisson.cdf(k, mean)
    return stats.nbinom.cdf(k, theta + 1.0, theta / (theta + mean))


def whole_stock(stock: np.ndarray) -> np.ndarray:
    """Stock in whole units, ⌊S⌋ clipped at 0; NaN (unknown stock) stays NaN."""
    values = np.asarray(stock, dtype=float)
    return np.where(np.isnan(values), np.nan, np.floor(np.clip(values, 0.0, None)))


def expected_sales(mu: np.ndarray, theta: float | None, stock: np.ndarray) -> np.ndarray:
    """E[min(D, S)] in closed form (module docstring); rows with unknown stock get μ."""
    mean = np.asarray(mu, dtype=float)
    cap = whole_stock(stock)
    known = ~np.isnan(cap)
    capped_stock = np.where(known, cap, 0.0)
    partial_mean = mean * _size_plus_one_cdf(capped_stock - 1.0, mean, theta)
    tail = capped_stock * (1.0 - demand_cdf(capped_stock, mean, theta))
    return np.where(known, partial_mean + tail, mean)


def sales_cdf(k: np.ndarray, mu: np.ndarray, theta: float | None, stock: np.ndarray) -> np.ndarray:
    """P(min(D, S) ≤ k): the demand CDF below the stock, 1 at and above it. Broadcasts.

    `mu` may be 2-D (draws × rows) with `k` and `stock` of shape (rows,).
    """
    cap = whole_stock(stock)
    k_values = np.asarray(k, dtype=float)
    at_or_above_stock = ~np.isnan(cap) & (k_values >= np.where(np.isnan(cap), np.inf, cap))
    return np.where(at_or_above_stock, 1.0, demand_cdf(k_values, mu, theta))


def mixture_sales_cdf(
    k: np.ndarray, mu_draws: np.ndarray, theta: float | None, stock: np.ndarray
) -> np.ndarray:
    """The sales CDF averaged over parameter draws: `mu_draws` has shape (draws, rows)."""
    draws = np.atleast_2d(np.asarray(mu_draws, dtype=float))
    return sales_cdf(k, draws, theta, stock).mean(axis=0)
