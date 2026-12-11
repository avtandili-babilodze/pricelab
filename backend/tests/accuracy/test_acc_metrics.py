"""Point metrics and coverage weights on hand-computed cases."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from pricelab.models.accuracy.metrics import (
    interval_coverage,
    pit_coverage_weight,
    point_metrics,
)


def test_point_metrics_hand_computed() -> None:
    # errors ŷ − y = [1, 0, −1, 3]; Σ|e| = 5, Σe = 3, Σe² = 11, Σy = 12, n = 4.
    scores = point_metrics(np.array([0.0, 2.0, 4.0, 6.0]), np.array([1.0, 2.0, 3.0, 9.0]))
    assert scores.wape == pytest.approx(5 / 12)
    assert scores.mae == pytest.approx(5 / 4)
    assert scores.rmse == pytest.approx(np.sqrt(11 / 4))
    assert scores.bias == pytest.approx(3 / 12)
    assert scores.n == 4


def test_perfect_forecast_scores_zero() -> None:
    y = np.array([3.0, 0.0, 5.0])
    scores = point_metrics(y, y.copy())
    assert (scores.wape, scores.rmse, scores.mae, scores.bias) == (0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("actual", "predicted"),
    [
        (np.zeros(3), np.ones(3)),  # no sales: WAPE undefined
        (np.ones(3), np.ones(2)),  # length mismatch
        (np.array([1.0, np.nan]), np.ones(2)),  # NaN
    ],
)
def test_point_metrics_rejects_bad_input(actual: np.ndarray, predicted: np.ndarray) -> None:
    with pytest.raises(ValueError, match=r"must|positive"):
        point_metrics(actual, predicted)


def test_interval_coverage_counts_edges_as_inside() -> None:
    inside = interval_coverage(
        np.array([1.0, 2.0, 5.0, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.5]),
        np.array([3.0, 2.0, 4.0, 1.0]),
    )
    assert inside.tolist() == [1.0, 1.0, 0.0, 0.0]


def test_pit_weight_hand_cases() -> None:
    # Band for 80%: [0.1, 0.9].
    weights = pit_coverage_weight(
        cdf_below=np.array([0.05, 0.3, 0.85, 0.95, 0.0]),
        cdf_at=np.array([0.15, 0.6, 1.0, 1.0, 0.05]),
        level=0.8,
    )
    # [0.05,0.15]: half inside; [0.3,0.6]: all; [0.85,1]: 0.05/0.15; [0.95,1]: none; [0,0.05]: none.
    assert weights == pytest.approx([0.5, 1.0, 1 / 3, 0.0, 0.0])
    # Zero-width slices (an outcome the model gave probability 0) count by their position.
    point = pit_coverage_weight(np.array([0.5, 1.0]), np.array([0.5, 1.0]), 0.8)
    assert point.tolist() == [1.0, 0.0]


@pytest.mark.parametrize("level", [0.8, 0.95])
@pytest.mark.parametrize("mu", [0.3, 1.7, 12.0])
def test_pit_weight_is_exactly_nominal_under_the_true_distribution(level: float, mu: float) -> None:
    # E[w(Y)] = Σ_y P(Y = y)·w(y) = level for any discrete distribution (here Poisson(μ)):
    # the property that makes the coverage of a correct count model nominal at any volume.
    y = np.arange(0, 200, dtype=float)
    weights = pit_coverage_weight(stats.poisson.cdf(y - 1, mu), stats.poisson.cdf(y, mu), level)
    assert np.sum(stats.poisson.pmf(y, mu) * weights) == pytest.approx(level, abs=1e-10)
