"""Time-based train/test splits for the backtest (rolling origins with an expanding window).

A forecast is only honest if the model never saw the period it is scored on, so the data are
split by *time*, never at random: shuffling would let a model learn from days after the ones it
predicts (look-ahead leakage), which no real forecaster can do.

With the last date T, a test window of H weeks and R origins, the test windows are the last R·H
weeks, cut into R successive blocks of 7·H days (oldest first):

    fold r (r = 0..R−1):  test = [T − 7H(R − r) + 1, T − 7H(R − 1 − r)]   (in days)
                          train = everything before the test window (expanding window)

With R = 1 this is the plain split "train on everything up to the last H weeks, test on them".
With R > 1 every model is refitted before each window and the metrics are pooled over all of
them, which averages out the luck of one particular window (for example one that happens to
contain Black Friday).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import pandas as pd

from pricelab.errors import InvalidInput
from pricelab.schema import Dataset
from pricelab.text import article, count, day

MIN_TRAIN_DAYS = 56
"""The first fold must have at least eight weeks of training data."""


@dataclass(frozen=True)
class Fold:
    """One backtest origin: train on [train_start, train_end], test on [test_start, test_end]."""

    index: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    @property
    def train_days(self) -> int:
        return (self.train_end - self.train_start).days + 1


def make_folds(
    first_date: pd.Timestamp,
    last_date: pd.Timestamp,
    holdout_weeks: int,
    rolling_origins: int,
    *,
    min_train_days: int = MIN_TRAIN_DAYS,
) -> list[Fold]:
    """The R successive test windows (formulas in the module docstring), oldest first.

    Raises `InvalidInput` when the data are too short to leave `min_train_days` of training
    data before the first window.
    """
    if holdout_weeks < 1 or rolling_origins < 1:
        raise ValueError("holdout_weeks and rolling_origins must be positive")
    window = pd.Timedelta(days=7 * holdout_weeks)
    one_day = pd.Timedelta(days=1)
    folds = []
    for r in range(rolling_origins):
        test_end = last_date - window * (rolling_origins - 1 - r)
        test_start = test_end - window + one_day
        folds.append(Fold(r, first_date, test_start - one_day, test_start, test_end))
    available = folds[0].train_days
    if available < min_train_days:
        needed = 7 * holdout_weeks * rolling_origins + min_train_days
        windows = (
            f"{article(f'{holdout_weeks}-week')} test window"
            if rolling_origins == 1
            else f"{count(rolling_origins, 'test window')} of {count(holdout_weeks, 'week')}"
        )
        raise InvalidInput(
            f"The accuracy test needs at least {count(needed, 'day')} of data: {windows} plus "
            f"{count(min_train_days, 'day')} of training data before it. The data cover "
            f"{count((last_date - first_date).days + 1, 'day')}. Use a shorter test window or "
            "fewer rolling origins."
        )
    return folds


def truncate_dataset(dataset: Dataset, end: pd.Timestamp) -> Dataset:
    """The dataset as it was known on `end`: every dated row after `end` removed.

    The calendar is kept whole, because holidays are known in advance. Products are kept too;
    a product with no rows left simply has no training data.
    """
    competitors = dataset.competitor_prices
    if competitors is not None:
        competitors = competitors.loc[competitors["date"] <= end].reset_index(drop=True)
        if competitors.empty:
            competitors = None
    true_demand = dataset.true_demand
    if true_demand is not None:
        true_demand = true_demand.loc[true_demand["date"] <= end].reset_index(drop=True)
    sales = dataset.own_sales
    return replace(
        dataset,
        own_sales=sales.loc[sales["date"] <= end].reset_index(drop=True),
        competitor_prices=competitors,
        true_demand=true_demand,
        notes=[*dataset.notes, f"Truncated at {day(end)} for a backtest."],
    )
