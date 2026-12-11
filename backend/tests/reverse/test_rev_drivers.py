"""The discount-depth regression: clustered covariance, panels and the leader/follower signal."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from pricelab.models.reverse.drivers import cluster_covariance, explain_discount_depth
from pricelab.models.reverse.forecast import prepare
from pricelab.models.reverse.panel import competitor_daily, make_grid
from pricelab.schema import CompetitorForecastConfig
from tests.reverse.reverse_data import PERSONALITIES, make_competitor_market


def _regression_data(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, groups_a, groups_b = 2000, 40, 25
    a = rng.integers(0, groups_a, n)
    b = rng.integers(0, groups_b, n)
    x = np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=n) + 0.3 * a / groups_a])
    shock = rng.normal(size=groups_a)[a] + rng.normal(size=groups_b)[b]
    y = x @ np.array([1.0, 0.5, -0.2]) + shock + rng.normal(size=n)
    return x, y, a, b


def test_one_way_cluster_covariance_matches_statsmodels() -> None:
    x, y, a, _ = _regression_data()
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    ours = cluster_covariance(x, y - x @ beta, [a])
    reference = sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": a}).cov_params()
    assert ours == pytest.approx(np.asarray(reference), rel=1e-8)


def test_two_way_cluster_covariance_is_the_inclusion_exclusion_sum() -> None:
    x, y, a, b = _regression_data(1)
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    both = a * 1000 + b
    expected = (
        cluster_covariance(x, resid, [a])
        + cluster_covariance(x, resid, [b])
        - cluster_covariance(x, resid, [both])
    )
    two_way = cluster_covariance(x, resid, [a, b])
    assert np.linalg.eigvalsh(two_way).min() >= -1e-12
    assert np.linalg.eigvalsh(expected).min() >= 0  # so no eigenvalue was clipped
    assert two_way == pytest.approx(expected, rel=1e-8)


def test_depth_and_reference_price() -> None:
    dataset = make_competitor_market(n_days=140)
    daily, fallback = competitor_daily(dataset, threshold=0.05)
    assert not fallback
    source = dataset.competitor_prices
    assert source is not None
    expected = np.clip(1 - source["price"] / source["original_price"], 0, 1)
    assert daily["depth"].to_numpy() == pytest.approx(expected.to_numpy())
    assert (daily["discounted"] == (daily["depth"] >= 0.05 - 1e-9)).all()

    no_list = make_competitor_market(n_days=140, with_list_price=False)
    daily_fb, used = competitor_daily(no_list, threshold=0.05)
    assert used
    # The trailing 28-day maximum is a list price from the past only: depth is never negative,
    # and a product never cut in its first days shows no discount there.
    assert (daily_fb["depth"] >= 0).all()
    first_day = daily_fb.loc[daily_fb["date"] == daily_fb["date"].min()]
    assert (first_day["depth"] == 0).all()


def test_week_grid_is_anchored_on_the_last_date() -> None:
    grid = make_grid(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-03-31"))
    assert grid.week_of(
        pd.DatetimeIndex(["2024-03-31", "2024-03-25", "2024-03-24", "2024-04-01"])
    ).tolist() == [-1, -1, -2, 0]
    assert grid.start_of(np.array([0]))[0] == pd.Timestamp("2024-04-01")
    first_start = grid.start_of(np.array([grid.first_week]))[0]
    assert first_start >= pd.Timestamp("2024-01-01")
    assert first_start - pd.Timedelta(days=7) < pd.Timestamp("2024-01-01")


@pytest.fixture(scope="module")
def driver_estimates() -> dict[str, tuple[float, float, float]]:
    dataset = make_competitor_market(seed=21, n_days=700)
    prepared = prepare(dataset, CompetitorForecastConfig())
    rows, fit, notices = explain_discount_depth(prepared.product_panel, prepared.weeks)
    assert fit is not None
    assert not [n for n in notices if n.level == "warning"]
    return {e.term: (e.estimate, e.ci_low, e.ci_high) for e in rows}


def test_leaders_discount_ahead_of_events(driver_estimates: dict) -> None:
    leaders = [k for k, v in PERSONALITIES.items() if v == "leader"]
    followers = [k for k, v in PERSONALITIES.items() if v == "follower"]
    for k in leaders:
        estimate, low, _ = driver_estimates[f"pre_event:{k}"]
        assert low > 0, f"{k}: pre-event effect {estimate:.3f} not significant"
    for k in followers:
        assert driver_estimates[f"pre_event:{k}"][0] < min(
            driver_estimates[f"pre_event:{j}"][0] for j in leaders
        )


def test_followers_react_to_rivals_more_than_leaders(driver_estimates: dict) -> None:
    """The reaction is measured beyond each competitor's own last week (Granger style).

    On this market followers start copying 3 days after a leader, so most of the copying
    happens inside the same week and a weekly lag sees only part of it: the follower slopes
    are positive but not significant here. Their significance is tested on the simulator, whose
    campaigns run for weeks (tests/reverse/test_rev_simulated.py). Leaders stop two days into
    the event while followers carry on, so a leader's slope is negative, never positive.
    """
    leaders = [k for k, v in PERSONALITIES.items() if v == "leader"]
    followers = [k for k, v in PERSONALITIES.items() if v == "follower"]

    def reaction(names: list[str]) -> float:
        return float(np.mean([driver_estimates[f"rivals_discount_lag:{k}"][0] for k in names]))

    assert reaction(followers) > reaction(leaders) + 0.1
    assert all(driver_estimates[f"rivals_discount_lag:{k}"][1] < 0 for k in leaders)


def test_driver_terms_are_complete_and_finite(driver_estimates: dict) -> None:
    expected = {
        "weeks_to_event",
        "event_active",
        "event_last_week",
        "own_discount_lag",
        "our_discount_lag",
        "stock_signal",
        "weeks_since_discount",
    }
    assert expected <= set(driver_estimates)
    for estimate, low, high in driver_estimates.values():
        assert np.isfinite([estimate, low, high]).all()
        assert low <= estimate <= high
