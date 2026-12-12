"""Bootstrap helpers: seeding, percentile intervals, paired changes, robustness to overflow."""

from __future__ import annotations

import numpy as np
import pytest

from pricelab.optimize import best_price, what_if
from pricelab.optimize.best_price import grid_argmax
from pricelab.optimize.uncertainty import (
    pct_change,
    percentile_interval,
    quantile_band,
    seeded_rng,
)
from pricelab.schema import BestPriceRequest, BestPriceResult, Dataset, WhatIfRequest, WhatIfResult
from tests.optimize.opt_stand_in import make_fit, model_for


def test_seeded_rng_is_stable_and_distinct() -> None:
    first = seeded_rng("dataset", "P001", "M2").standard_normal(5)
    np.testing.assert_array_equal(first, seeded_rng("dataset", "P001", "M2").standard_normal(5))
    assert not np.allclose(first, seeded_rng("dataset", "P002", "M2").standard_normal(5))
    # Joining with a separator: ("ab", "c") and ("a", "bc") must not collide.
    assert not np.allclose(
        seeded_rng("ab", "c").standard_normal(3), seeded_rng("a", "bc").standard_normal(3)
    )


def test_percentile_interval_covers_the_central_95_percent() -> None:
    draws = seeded_rng("interval").normal(10.0, 2.0, size=200_000)
    interval = percentile_interval(10.0, draws)
    assert interval.mean == 10.0
    assert interval.lo == pytest.approx(10.0 - 1.95996 * 2.0, abs=0.03)
    assert interval.hi == pytest.approx(10.0 + 1.95996 * 2.0, abs=0.03)


def test_non_finite_draws_are_ignored() -> None:
    interval = percentile_interval(1.0, np.array([0.0, 1.0, 2.0, np.inf, np.nan]))
    assert np.isfinite([interval.lo, interval.hi]).all()
    collapsed = percentile_interval(1.0, np.array([np.nan, np.inf]))
    assert collapsed.lo == collapsed.hi == 1.0
    lo, hi = quantile_band(np.array([[1.0, np.nan], [3.0, np.inf]]), fallback=np.array([0, 7.0]))
    # Median-unbiased quantiles: the 97.5% point of two draws is the larger one (no extrapolation).
    np.testing.assert_allclose(hi, [3.0, 7.0])
    assert lo[1] == 7.0


def test_pct_change_reads_correctly_for_losses() -> None:
    assert pct_change(110.0, 100.0) == pytest.approx(10.0)
    assert pct_change(50.0, -100.0) == pytest.approx(150.0)  # from a loss to a profit
    assert pct_change(-50.0, -100.0) == pytest.approx(50.0)  # a smaller loss is better
    assert np.isnan(pct_change(5.0, 0.0))


def test_grid_argmax_skips_non_finite_values() -> None:
    grid = np.linspace(0.0, 10.0, 11)
    values = np.vstack([-((grid - 3.3) ** 2), np.full(11, np.nan)])
    values[0, 0] = np.inf  # an overflow must not win the argmax
    best = grid_argmax(grid, values)
    assert best[0] == pytest.approx(3.3)
    assert np.isnan(best[1])


def test_overflowing_draws_keep_results_valid(dataset: Dataset) -> None:
    """A huge covariance makes some draws overflow exp(); results must stay finite and valid."""
    fit = make_fit(model_for(dataset, cov_scale=1.5e7))  # sd of log base demand ≈ 310
    result = what_if(dataset, fit, WhatIfRequest(product_id="P001", price=300.0))
    assert WhatIfResult.model_validate_json(result.model_dump_json()) == result
    assert "unstable_draws" in {n.code for n in result.notices}
    best = best_price(dataset, fit, BestPriceRequest(product_id="P001"))
    assert BestPriceResult.model_validate_json(best.model_dump_json()) == best
    assert "unstable_draws" in {n.code for n in best.notices}
