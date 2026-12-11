"""Scores for probability forecasts of a yes/no event (did they discount?).

With outcomes y_i ∈ {0, 1} and forecast probabilities p_i, i = 1..n:

    Brier    = (1/n) Σ (p_i − y_i)²                       0 is perfect; lower is better
    log loss = −(1/n) Σ [y_i log p_i + (1 − y_i) log(1 − p_i)]
    AUC      = P(p_pos > p_neg) + ½ P(p_pos = p_neg)      for a random positive/negative pair

The Brier score and the log loss are *proper* scoring rules: in expectation they are minimised
only by the true probabilities, so they reward calibration and sharpness together. AUC measures
ranking only (any increasing transform of p leaves it unchanged), so a model can have a good AUC
and badly calibrated probabilities; that is why the model is chosen by Brier score. AUC is
computed through the Mann-Whitney statistic with average ranks for ties:

    AUC = (R_pos − n_pos(n_pos + 1)/2) / (n_pos · n_neg)

where R_pos is the sum of the ranks of the positives among all forecasts.

Calibration: forecasts are grouped into 10 equal-width bins [0, 0.1), ..., [0.9, 1.0]; in a
calibrated model each bin's observed rate is close to its mean forecast.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

N_BINS = 10


def _check(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    outcome = np.asarray(y, dtype=float)
    prob = np.asarray(p, dtype=float)
    if outcome.shape != prob.shape or outcome.ndim != 1:
        raise ValueError("y and p must be 1-D arrays of equal length")
    if not np.isin(outcome, (0.0, 1.0)).all():
        raise ValueError("y must be 0 or 1")
    if not ((prob >= 0.0) & (prob <= 1.0)).all():
        raise ValueError("p must be probabilities in [0, 1]")
    return outcome, prob


def auc(y: np.ndarray, p: np.ndarray) -> float | None:
    """Area under the ROC curve; None when the outcomes are all 0 or all 1."""
    outcome, prob = _check(y, p)
    n_pos = int(outcome.sum())
    n_neg = len(outcome) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = stats.rankdata(prob)
    return float((ranks[outcome == 1.0].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    outcome, prob = _check(y, p)
    return float(np.mean((prob - outcome) ** 2))


def log_loss(y: np.ndarray, p: np.ndarray) -> float | None:
    """Mean negative log-likelihood; None (infinite) when a certain forecast was wrong."""
    outcome, prob = _check(y, p)
    likelihood = np.where(outcome == 1.0, prob, 1.0 - prob)
    if (likelihood <= 0.0).any():
        return None
    # + 0.0 turns the −0.0 of a perfect forecast (−mean(log 1)) into 0.0 for display.
    return float(-np.mean(np.log(likelihood))) + 0.0


@dataclass(frozen=True)
class Bin:
    lo: float
    hi: float
    mean_predicted: float
    observed_rate: float
    n: int


def calibration_bins(y: np.ndarray, p: np.ndarray) -> list[Bin]:
    """Non-empty bins of 10 equal-width bins on [0, 1] (the last bin includes 1.0)."""
    outcome, prob = _check(y, p)
    # Rounding first keeps a forecast of exactly 0.3 in [0.3, 0.4) despite 0.3·10 = 2.999...
    index = np.minimum(np.floor(np.round(prob * N_BINS, 9)).astype(int), N_BINS - 1)
    bins = []
    for b in range(N_BINS):
        members = index == b
        count = int(members.sum())
        if count:
            bins.append(
                Bin(
                    lo=b / N_BINS,
                    hi=(b + 1) / N_BINS,
                    mean_predicted=float(prob[members].mean()),
                    observed_rate=float(outcome[members].mean()),
                    n=count,
                )
            )
    return bins
