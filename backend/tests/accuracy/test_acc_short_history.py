"""A history too short for the requested test window gets a shorter window and a notice."""

from __future__ import annotations

import pandas as pd

from pricelab.models.accuracy.backtest import fit_holdout_to_history
from pricelab.schema import AccuracyConfig

START = pd.Timestamp("2024-03-28")


def test_ninety_days_shrink_an_eight_week_window_to_four() -> None:
    config = fit_holdout_to_history(AccuracyConfig(), START, START + pd.Timedelta(days=89), 56)
    assert config.holdout_weeks == 4


def test_long_history_keeps_the_requested_window() -> None:
    config = AccuracyConfig(holdout_weeks=8, rolling_origins=2)
    out = fit_holdout_to_history(config, START, START + pd.Timedelta(days=729), 56)
    assert out == config


def test_too_short_for_two_weeks_is_left_for_make_folds_to_reject() -> None:
    config = AccuracyConfig()
    out = fit_holdout_to_history(config, START, START + pd.Timedelta(days=60), 56)
    assert out == config


def test_rolling_origins_share_the_spare_days() -> None:
    config = AccuracyConfig(holdout_weeks=8, rolling_origins=2)
    out = fit_holdout_to_history(config, START, START + pd.Timedelta(days=89), 56)
    assert out.holdout_weeks == 2
