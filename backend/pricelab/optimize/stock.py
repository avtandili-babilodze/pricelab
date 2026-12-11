"""Expected sales when stock caps demand, for negative-binomial or Poisson demand.

Notation. Demand in period t of a scenario is Y_t ~ NB(mean μ_t, size θ), with
Var Y_t = μ_t + μ_t²/θ, independent across periods given the model parameters. Over a window
of T periods the total demand is D = Σ_t Y_t. The stock s at the start of the window caps sales
(nothing is restocked inside the window), so sales are min(D, s).

**Step 1: one distribution for the whole window (moment matching).**
D has mean M = Σ μ_t and variance V = Σ (μ_t + μ_t²/θ). We approximate D by a single NB with
the same two moments; its size is

    θ_D = M² / (V − M) = θ · (Σ μ_t)² / Σ μ_t².

This is *exact* when all μ_t are equal: in the (r, p) parameterisation NB(r, p) + NB(r', p) =
NB(r + r', p), and equal means give the same p = θ / (θ + μ), so D ~ NB(Tμ, Tθ) and indeed
θ_D = Tθ. When the μ_t differ (weekends, an event inside the window) it is an approximation that
keeps the mean and the variance right; the tests measure its error against a per-period Monte
Carlo. For Poisson demand (θ = ∞), D ~ Poisson(M) exactly.

**Step 2: E[min(D, s)] in closed form.** For integer-valued D and real s ≥ 0, with k = ⌊s⌋,

    min(D, s) = D · 1{D ≤ k} + s · 1{D > k},

so E[min(D, s)] = E[D · 1{D ≤ k}] + s · P(D > k). The first term has a closed form thanks to
the identity j · P(D = j) = M · P(D⁺ = j − 1), where D⁺ ~ NB(r + 1, p) has the same p
(for Poisson, D⁺ ~ Poisson(M) itself). Summing over j ≤ k:

    E[D · 1{D ≤ k}] = M · F⁺(k − 1),

where F⁺ is the CDF of D⁺. So the expected capped sales need two CDF evaluations, whatever the
stock: no sum over stock levels and no simulation, which is what makes the optimiser's grid
(hundreds of prices × hundreds of parameter draws) cheap.

**Step 3: the stockout probability** is P(D > s) = P(D > k) = 1 − F(k): the chance that some
demand goes unmet.

The CDFs use the regularised incomplete beta and gamma functions:
NB: F(k) = I_p(r, k + 1) and P(D > k) = I_{1−p}(k + 1, r); Poisson: F(k) = Q(k + 1, M) and
P(D > k) = P(k + 1, M) (regularised lower/upper incomplete gamma).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import special


@dataclass(frozen=True)
class WindowDemand:
    """Total demand over a scenario window, as one NB (or Poisson) distribution per element."""

    mean: np.ndarray
    """M = Σ_t μ_t."""
    size: np.ndarray
    """θ_D, the moment-matched NB size; `inf` means Poisson."""


@dataclass(frozen=True)
class CappedSales:
    expected: np.ndarray
    """E[min(D, s)]; equals the mean demand where there is no stock cap."""
    p_exceed: np.ndarray
    """P(D > s); NaN where there is no stock cap."""


def sum_over_periods(mu: np.ndarray, dispersion: float | None) -> WindowDemand:
    """Aggregate per-period expected demand `mu` (last axis = periods) into one NB per window.

    `dispersion` is the model's NB size θ, or None for Poisson demand.
    """
    mu = np.asarray(mu, dtype=float)
    with np.errstate(over="ignore"):  # an absurd bootstrap draw may overflow; it is dropped later
        total = mu.sum(axis=-1)
        sum_sq = (mu**2).sum(axis=-1)
    if dispersion is None or not np.isfinite(dispersion) or dispersion <= 0:
        return WindowDemand(mean=total, size=np.full_like(total, np.inf))
    # θ_D = θ (Σμ)² / Σμ². A window with zero demand gets θ (any value works: D = 0 surely),
    # and so does an overflowing one (its mean is infinite, which `capped_sales` handles).
    ratio = np.ones_like(total)
    usable = (sum_sq > 0) & np.isfinite(sum_sq)
    ratio[usable] = (total[usable] / sum_sq[usable]) * total[usable]
    return WindowDemand(mean=total, size=dispersion * ratio)


def capped_sales(demand: WindowDemand, stock: np.ndarray | float) -> CappedSales:
    """E[min(D, s)] and P(D > s) for D ~ NB(mean, size) (Poisson where size is infinite).

    `stock` broadcasts against `demand.mean`; NaN stock means "no cap" (unknown stock), which
    gives expected sales equal to the mean demand and a NaN stockout probability. The special
    functions run only on the elements that need them (capped NB, capped Poisson): they are
    the cost of the optimiser's grid.
    """
    mean, size, stock = np.broadcast_arrays(
        np.asarray(demand.mean, dtype=float),
        np.asarray(demand.size, dtype=float),
        np.asarray(stock, dtype=float),
    )
    expected = mean.astype(float, copy=True)
    p_exceed = np.full(mean.shape, np.nan)
    has_cap = np.isfinite(stock)
    # The limit of an infinite mean (an overflowing draw): demand surely exceeds the stock.
    endless = has_cap & np.isposinf(mean)
    expected[endless] = np.maximum(stock[endless], 0.0)
    p_exceed[endless] = 1.0
    has_cap &= np.isfinite(mean)
    for poisson in (False, True):
        mask = has_cap & (np.isinf(size) if poisson else np.isfinite(size))
        if not mask.any():
            continue
        e, tail = _capped_subset(mean[mask], size[mask], np.maximum(stock[mask], 0.0), poisson)
        expected[mask], p_exceed[mask] = e, tail
    return CappedSales(expected=expected, p_exceed=p_exceed)


def _capped_subset(
    mean: np.ndarray, size: np.ndarray, s: np.ndarray, poisson: bool
) -> tuple[np.ndarray, np.ndarray]:
    """E[min(D, s)] = M · F⁺(k − 1) + s · P(D > k) with k = ⌊s⌋, for 1-D arrays."""
    k = np.floor(s)
    k_pos = np.maximum(k, 1.0)  # keeps the special functions in their domain; masked below
    if poisson:
        tail = special.gammainc(k + 1.0, mean)  # P(D > k) = P(k + 1, M)
        below = special.gammaincc(k_pos, mean)  # F(k − 1) = Q(k, M)
    else:
        denom = size + mean
        # p = r / (r + M) and 1 − p = M / (r + M), each computed directly for precision.
        p = np.divide(size, denom, out=np.ones_like(mean), where=denom > 0)
        q = np.divide(mean, denom, out=np.zeros_like(mean), where=denom > 0)
        tail = special.betainc(k + 1.0, size, q)  # P(D > k) = I_{1−p}(k + 1, r)
        below = special.betainc(size + 1.0, k_pos, p)  # F⁺(k − 1) = I_p(r + 1, k)
    below = np.where(k >= 1.0, below, 0.0)
    # Guard against rounding: 0 ≤ E[min(D, s)] ≤ min(M, s).
    expected = np.clip(mean * below + s * tail, 0.0, np.minimum(mean, s))
    return expected, tail
