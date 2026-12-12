"""Time folds, dataset truncation and the seasonal-naive baseline."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from pricelab.errors import InvalidInput
from pricelab.models.accuracy.naive import seasonal_naive
from pricelab.models.accuracy.splits import Fold, make_folds, truncate_dataset
from tests.accuracy.accuracy_data import make_nb_market

DAY = pd.Timedelta(days=1)


def test_single_fold_tests_the_last_weeks() -> None:
    first, last = pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31")
    (fold,) = make_folds(first, last, holdout_weeks=8, rolling_origins=1)
    assert fold.test_end == last
    assert (fold.test_end - fold.test_start).days + 1 == 56
    assert fold.train_end == fold.test_start - DAY
    assert fold.train_start == first


def test_rolling_folds_are_successive_and_expanding() -> None:
    first, last = pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31")
    folds = make_folds(first, last, holdout_weeks=4, rolling_origins=3)
    assert folds[-1].test_end == last
    for earlier, later in itertools.pairwise(folds):
        assert later.test_start == earlier.test_end + DAY  # contiguous, no overlap
        assert later.train_end == earlier.test_end  # the window joins the next training set
    assert all((f.test_end - f.test_start).days + 1 == 28 for f in folds)


def test_too_short_data_is_rejected() -> None:
    with pytest.raises(InvalidInput, match="at least") as error:
        make_folds(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-03-31"), 8, 2)
    assert str(error.value).startswith(
        "The accuracy test needs at least 168 days of data: 2 test windows of 8 weeks plus "
        "56 days of training data before it. The data cover 91 days."
    )


def test_one_window_is_named_with_its_article() -> None:
    with pytest.raises(InvalidInput, match="an 8-week test window plus"):
        make_folds(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-03-31"), 8, 1)


def test_truncate_dataset_drops_the_future_but_keeps_the_calendar() -> None:
    dataset = make_nb_market(n_products=4, n_days=120, with_competitors=True).dataset
    end = pd.Timestamp("2024-03-01")
    cut = truncate_dataset(dataset, end)
    assert cut.own_sales["date"].max() == end
    assert cut.competitor_prices is not None
    assert cut.competitor_prices["date"].max() == end
    assert cut.calendar.equals(dataset.calendar)
    assert len(dataset.own_sales) > len(cut.own_sales)  # the original is untouched


def _history(days: int, products: tuple[str, ...] = ("a", "b")) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    rows = [
        (d, p, float(i % 50 + (10 if p == "b" else 0)))
        for i, d in enumerate(dates)
        for p in products
    ]
    frame = pd.DataFrame(rows, columns=["date", "product_id", "units_sold"])
    frame["stock_on_hand"] = np.nan
    return frame


def _fold(history: pd.DataFrame, test_days: int) -> Fold:
    first, last = history["date"].min(), history["date"].max()
    test_start = last - pd.Timedelta(days=test_days - 1)
    return Fold(0, first, test_start - DAY, test_start, last)


def test_naive_uses_the_same_weekday_last_year() -> None:
    history = _history(420)
    fold = _fold(history, 28)
    test = history.loc[history["date"] >= fold.test_start].reset_index(drop=True)
    forecast = seasonal_naive(history, test, fold)
    assert forecast.season_days == 364
    lookup = history.set_index(["date", "product_id"])["units_sold"]
    expected = [
        lookup[(d - pd.Timedelta(days=364), p)]
        for d, p in zip(test["date"], test["product_id"], strict=True)
    ]
    assert forecast.values.tolist() == expected
    assert "last year" in forecast.label


def test_naive_without_a_year_repeats_the_last_training_week_only() -> None:
    history = _history(100)
    fold = _fold(history, 21)
    test = history.loc[history["date"] >= fold.test_start].reset_index(drop=True)
    forecast = seasonal_naive(history.loc[history["date"] <= fold.train_end], test, fold)
    assert forecast.season_days == 7
    lookup = history.set_index(["date", "product_id"])["units_sold"]
    horizon = (test["date"] - fold.train_end).dt.days
    source = test["date"] - pd.to_timedelta(7 * ((horizon - 1) // 7 + 1), unit="D")
    assert (source <= fold.train_end).all()  # never a test-period day
    expected = [lookup[(d, p)] for d, p in zip(source, test["product_id"], strict=True)]
    assert forecast.values.tolist() == expected


def test_naive_ignores_test_period_sales_even_if_passed() -> None:
    history = _history(100)
    fold = _fold(history, 21)
    test = history.loc[history["date"] >= fold.test_start].reset_index(drop=True)
    tampered = history.copy()
    tampered.loc[tampered["date"] > fold.train_end, "units_sold"] = 9999.0
    assert np.array_equal(
        seasonal_naive(history, test, fold).values, seasonal_naive(tampered, test, fold).values
    )


def test_naive_is_capped_by_stock_and_falls_back_for_new_products() -> None:
    history = _history(100)
    fold = _fold(history, 7)
    test = history.loc[history["date"] >= fold.test_start].reset_index(drop=True)
    test["stock_on_hand"] = 2.0
    capped = seasonal_naive(history, test, fold).values
    assert capped.max() <= 2.0

    new_rows = test.assign(product_id="new", stock_on_hand=np.nan)
    assert np.all(seasonal_naive(history, new_rows, fold).values == 0.0)
