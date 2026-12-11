"""No information from after a forecast origin may reach that origin's features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pricelab.models.reverse.events import daily_event_features, extend_calendar
from pricelab.models.reverse.features import FEATURES, STATE_FEATURES
from pricelab.models.reverse.forecast import prepare, split_backtest
from pricelab.retail_calendar import build_calendar
from pricelab.schema import CompetitorForecastConfig
from tests.reverse.reverse_data import make_competitor_market, scramble_after

CONFIG = CompetitorForecastConfig(horizon_weeks=3, holdout_weeks=12)


@pytest.mark.parametrize("cut_week", [-30, -12, -5])
def test_features_at_an_origin_ignore_everything_after_it(cut_week: int) -> None:
    dataset = make_competitor_market(n_days=420)
    original = prepare(dataset, CONFIG)
    cut = original.grid.start_of(np.array([cut_week + 1]))[0] - pd.Timedelta(days=1)  # end of week
    tampered = prepare(scramble_after(dataset, cut, seed=cut_week + 100), CONFIG)

    keys = ["competitor", "category", "origin", "horizon"]
    before = original.rows.set_index(keys).sort_index()
    after = tampered.rows.set_index(keys).sort_index()
    known = before.index.get_level_values("origin") <= cut_week
    features = [f for f in FEATURES if f not in keys]  # the horizon is part of the key
    pd.testing.assert_frame_equal(before.loc[known, features], after.loc[known, features])

    # The perturbation is real: later state features (and labels) do change.
    later = ~known
    assert not before.loc[later, STATE_FEATURES].equals(after.loc[later, STATE_FEATURES])


def test_backtest_split_trains_only_on_labels_known_before_the_test() -> None:
    prepared = prepare(make_competitor_market(n_days=420), CONFIG)
    train, test = split_backtest(prepared.rows, CONFIG.holdout_weeks)
    assert train["target"].max() < test["target"].min()
    assert set(test["target"]) == set(range(-CONFIG.holdout_weeks, 0))
    assert (test["origin"] == test["target"] - test["horizon"]).all()
    assert train["y"].notna().all()
    assert test["y"].notna().all()
    # The live forecast rows start right after the data and have no label.
    future = prepared.rows.loc[prepared.rows["origin"] == -1]
    assert sorted(future["target"].unique()) == [0, 1, 2]
    assert future["y"].isna().all()


def test_daily_event_features_hand_case() -> None:
    calendar = pd.DataFrame(
        {
            "date": pd.date_range("2024-03-20", periods=3, freq="D"),
            "event": pd.Series(["sale"] * 3, dtype="str"),
            "kind": pd.Series(["retail"] * 3, dtype="str"),
        }
    )
    days = pd.DatetimeIndex(["2024-03-01", "2024-03-06", "2024-03-19", "2024-03-21", "2024-03-23"])
    features = daily_event_features(days, calendar)
    assert features["days_to_event"].tolist()[:3] == [19.0, 14.0, 1.0]
    assert np.isinf(features["days_to_event"].iloc[3:]).all()  # no later event
    assert features["event_active"].tolist() == [0.0, 0.0, 0.0, 1.0, 0.0]
    assert features["pre_event"].tolist() == [0.0, 1.0, 1.0, 0.0, 0.0]


def test_holidays_are_not_discount_events_and_the_calendar_extends() -> None:
    calendar = build_calendar(pd.Timestamp("2024-01-01").date(), pd.Timestamp("2024-12-31").date())
    days = pd.DatetimeIndex(["2024-11-23"])  # Giorgoba (a public holiday), not a retail event
    assert daily_event_features(days, calendar)["event_active"].iloc[0] == 0.0
    extended = extend_calendar(calendar, pd.Timestamp("2025-03-01"))
    future = extended.loc[extended["date"] > pd.Timestamp("2024-12-31")]
    assert "valentines_day" in set(future["event"])
    assert set(future["event"]) <= set(calendar["event"])
