"""Parametric-bootstrap helpers: reproducible draws, percentile intervals, paired changes.

The parametric bootstrap (PLAN 7.4): the fitted model gives point estimates β̂ and their
covariance Σ̂. We draw β⁽¹⁾, ..., β⁽ᴰ⁾ ~ N(β̂, Σ̂) (the model's `draw_params`), recompute the
outcome f(β⁽ᵈ⁾) for each draw, and report the 2.5% and 97.5% quantiles of those values as a 95%
interval. The central value is the plug-in prediction f(β̂), not the mean of the draws: for a
log-link model E[exp(x'β)] > exp(x'β̂) (Jensen), and the plug-in keeps the profit curve's peak
exactly at the recommended price.

The interval describes *parameter* uncertainty (how well the effects are estimated), not the
day-to-day randomness of sales, which is already averaged out inside each expectation.
"""

from __future__ import annotations

import hashlib

import numpy as np

from pricelab import text
from pricelab.schema import Interval, Notice

LEVEL = 0.95

QUANTILE_METHOD = "median_unbiased"
"""How the 2.5% and 97.5% points are read from a finite set of draws (Hyndman & Fan type 8).

NumPy's default ("linear", type 7) pulls extreme quantiles toward the middle, so a percentile
interval from a few hundred draws is a little too narrow: measured on the level intervals, a fresh
value fell inside 93.2% of the time with 100 draws (the category table's default) and 94.5% with
300. Type 8 is approximately median-unbiased for any distribution and gives 94.5% and 94.8%.
"""


def seeded_rng(*parts: str) -> np.random.Generator:
    """A generator seeded from a stable hash of `parts` (Python's `hash` changes per process).

    The what-if engine and the optimiser seed from (dataset, product, model), not from the whole
    request, on purpose: every scenario of a product then uses the *same* parameter draws
    (common random numbers), so moving a slider moves the interval smoothly instead of
    re-rolling it, and the what-if and best-price pages agree with each other.
    """
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def percentile_interval(point: float, draws: np.ndarray, level: float = LEVEL) -> Interval:
    """Plug-in value with the central `level` quantile range of the bootstrap draws.

    Non-finite draws (an overflowing exp for an extreme draw) are ignored; when none is finite
    the interval collapses to the point.
    """
    if not np.isfinite(point):
        raise ValueError(f"non-finite point estimate {point!r}")
    finite = np.asarray(draws, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return Interval(mean=float(point), lo=float(point), hi=float(point), level=level)
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(finite, [tail, 1.0 - tail], method=QUANTILE_METHOD)
    return Interval(mean=float(point), lo=float(lo), hi=float(hi), level=level)


def quantile_band(
    draws: np.ndarray, fallback: np.ndarray, level: float = LEVEL
) -> tuple[np.ndarray, np.ndarray]:
    """The central `level` range of `draws` along axis 0, ignoring non-finite draws.

    Where no draw is finite the band collapses to `fallback` (the point values), so a result
    never carries NaN.
    """
    clean = np.where(np.isfinite(draws), draws, np.nan)
    tail = (1.0 - level) / 2.0
    has_any = np.isfinite(clean).any(axis=0)
    safe = np.where(has_any, clean, 0.0)  # avoids nanquantile's all-NaN warning
    lo, hi = np.nanquantile(safe, [tail, 1.0 - tail], axis=0, method=QUANTILE_METHOD)
    return np.where(has_any, lo, fallback), np.where(has_any, hi, fallback)


def pct_change(new: np.ndarray, old: np.ndarray) -> np.ndarray:
    """Percentage change 100 · (new − old) / |old|, elementwise; NaN where old = 0.

    For old > 0 this is the usual 100 · (new / old − 1). Dividing by |old| keeps the sign right
    when old < 0 (a product sold below cost has a negative profit): moving from a loss of 100 to
    a profit of 50 reads +150%, an improvement.

    Called with *paired* arrays: element d of `new` and of `old` come from the same parameter
    draw. The draw-to-draw noise that both share (say, an uncertain base demand) then cancels in
    the ratio, so the interval of the change is much narrower than one built from two
    independent intervals, and a no-op scenario gives exactly 0 for every draw.
    """
    new = np.asarray(new, dtype=float)
    old = np.asarray(old, dtype=float)
    scale = np.abs(old)
    out = np.full(np.broadcast(new, old).shape, np.nan)
    return 100.0 * np.divide(new - old, scale, out=out, where=scale != 0)


def unstable_draws_notice(draws: np.ndarray) -> Notice | None:
    """A warning when some bootstrap draws gave non-finite predictions (they are left out).

    `draws` has the draw axis first; a draw counts once however many of its values overflowed.
    """
    draws = np.asarray(draws, dtype=float)
    finite = np.isfinite(draws.reshape(len(draws), -1)).all(axis=1)
    bad = int(np.count_nonzero(~finite))
    if bad == 0:
        return None
    were = "was" if bad == 1 else "were"
    return Notice(
        level="warning",
        code="unstable_draws",
        message=f"{text.of_total(bad, len(draws), 'parameter draw')} gave predictions too large "
        f"to compute and {were} left out of the intervals; the model's uncertainty is very "
        "large.",
    )
