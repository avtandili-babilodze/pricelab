"""Point-forecast error metrics and interval coverage for the accuracy backtest.

With actual sales y_i and point forecasts ŷ_i over the n test rows (one row = one product on
one day):

    WAPE = Σ|y_i − ŷ_i| / Σ y_i            weighted absolute percentage error
    MAE  = Σ|y_i − ŷ_i| / n                 mean absolute error, in units
    RMSE = sqrt(Σ(y_i − ŷ_i)² / n)          root mean squared error, in units
    bias = Σ(ŷ_i − y_i) / Σ y_i             positive = over-forecast, as a share of sales

WAPE is the headline metric for retail demand: unlike the plain mean absolute percentage error
it is defined when many days sell zero units, and it weights each product by its volume, so a
fast seller counts more than a product that sells once a month.

Coverage of a prediction interval is the share of actuals that fall inside it. Plain coverage
(`interval_coverage`) is used for intervals with real-valued edges (the conformal intervals);
`pit_coverage_weight` is the version for a discrete predictive distribution, explained there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PointMetrics:
    """WAPE, RMSE, MAE and bias of one model over the pooled test rows."""

    wape: float
    rmse: float
    mae: float
    bias: float
    n: int


def _as_checked_pair(actual: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(actual, dtype=float)
    y_hat = np.asarray(predicted, dtype=float)
    if y.shape != y_hat.shape or y.ndim != 1:
        raise ValueError(
            f"actual and predicted must be 1-D of equal length: {y.shape}, {y_hat.shape}"
        )
    if not (np.isfinite(y).all() and np.isfinite(y_hat).all()):
        raise ValueError("actual and predicted must be finite")
    return y, y_hat


def point_metrics(actual: np.ndarray, predicted: np.ndarray) -> PointMetrics:
    """WAPE, RMSE, MAE and bias (formulas in the module docstring).

    Raises `ValueError` when total actual sales are not positive: WAPE and bias divide by them.
    """
    y, y_hat = _as_checked_pair(actual, predicted)
    total = y.sum()
    if len(y) == 0 or total <= 0:
        raise ValueError("WAPE and bias need positive total actual sales")
    error = y_hat - y
    return PointMetrics(
        wape=float(np.abs(error).sum() / total),
        rmse=float(np.sqrt(np.mean(error**2))),
        mae=float(np.mean(np.abs(error))),
        bias=float(error.sum() / total),
        n=len(y),
    )


def interval_coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Per-row indicator 1{lower ≤ y ≤ upper}; its mean is the coverage."""
    y = np.asarray(actual, dtype=float)
    return ((y >= np.asarray(lower)) & (y <= np.asarray(upper))).astype(float)


def pit_coverage_weight(cdf_below: np.ndarray, cdf_at: np.ndarray, level: float) -> np.ndarray:
    """Per-row coverage of a central interval of a *discrete* predictive distribution.

    A count has no exact 80% interval: for a slow seller P(Y ≤ 1) might be 0.74 and
    P(Y ≤ 2) 0.91, so an interval with whole-number edges covers either too little or too
    much. The fair fix is to let the edge values count *partly*. Write L = F(y − 1) and
    U = F(y) for the predictive CDF F at the observed y; the observed value owns the slice
    [L, U] of probability space, and the central interval owns [a, b] = [(1 − level)/2,
    (1 + level)/2]. The row's weight is the fraction of its slice inside the interval:

        w = |[L, U] ∩ [a, b]| / (U − L)

    This is the expected coverage when ties at the edges are broken at random (the
    non-randomised probability integral transform of Czado, Gneiting and Held, 2009). If F is
    the true distribution, E[w] = Σ_y |[F(y−1), F(y)] ∩ [a, b]| = b − a = level exactly, so a
    correctly specified model scores the nominal coverage in expectation, at any sales volume.
    An outcome with zero predicted probability (U = L) counts as inside only when L ∈ [a, b].
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    lo_band, hi_band = (1.0 - level) / 2.0, (1.0 + level) / 2.0
    low = np.asarray(cdf_below, dtype=float)
    high = np.asarray(cdf_at, dtype=float)
    width = high - low
    overlap = np.clip(np.minimum(high, hi_band) - np.maximum(low, lo_band), 0.0, None)
    point_inside = ((low >= lo_band) & (low <= hi_band)).astype(float)
    safe_width = np.where(width > 0, width, 1.0)
    return np.where(width > 0, overlap / safe_width, point_inside)
