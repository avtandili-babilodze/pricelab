"""Probability-forecast scores on hand-computed cases."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from pricelab.models.reverse.metrics import auc, brier, calibration_bins, log_loss


def test_auc_hand_computed() -> None:
    # Positives 0.35 and 0.8 against negatives 0.1 and 0.4: 3 of 4 pairs ranked right.
    assert auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])) == pytest.approx(0.75)
    # A tie counts one half.
    assert auc(np.array([0, 1]), np.array([0.5, 0.5])) == pytest.approx(0.5)
    assert auc(np.array([0, 1]), np.array([0.9, 0.1])) == pytest.approx(0.0)


def test_auc_matches_sklearn_with_ties() -> None:
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 500)
    p = np.round(rng.random(500), 1)  # many ties
    assert auc(y, p) == pytest.approx(roc_auc_score(y, p))


def test_auc_undefined_for_one_class() -> None:
    assert auc(np.ones(3), np.array([0.2, 0.5, 0.9])) is None


def test_brier_and_log_loss_hand_computed() -> None:
    y, p = np.array([1, 0, 1]), np.array([0.8, 0.3, 0.5])
    assert brier(y, p) == pytest.approx((0.04 + 0.09 + 0.25) / 3)
    assert log_loss(y, p) == pytest.approx(-(np.log(0.8) + np.log(0.7) + np.log(0.5)) / 3)
    # A certain forecast that turns out wrong has infinite log loss: reported as None.
    assert log_loss(np.array([1, 0]), np.array([1.0, 1.0])) is None
    perfect = log_loss(np.array([1, 0]), np.array([1.0, 0.0]))
    assert perfect == 0.0
    assert str(perfect) == "0.0"  # not "-0.0", which a degenerate backtest used to show


def test_scores_reject_bad_input() -> None:
    with pytest.raises(ValueError, match="0 or 1"):
        brier(np.array([2.0]), np.array([0.5]))
    with pytest.raises(ValueError, match="probabilities"):
        brier(np.array([1.0]), np.array([1.5]))


def test_calibration_bins() -> None:
    y = np.array([0, 1, 1, 1, 0])
    p = np.array([0.05, 0.15, 0.3, 0.95, 1.0])
    bins = calibration_bins(y, p)
    assert [(b.lo, b.hi, b.n) for b in bins] == [
        (0.0, 0.1, 1),
        (0.1, 0.2, 1),
        (0.3, 0.4, 1),
        (0.9, 1.0, 2),
    ]
    last = bins[-1]
    assert last.mean_predicted == pytest.approx(0.975)
    assert last.observed_rate == pytest.approx(0.5)
    assert sum(b.n for b in bins) == len(y)
