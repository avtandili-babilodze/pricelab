"""The competitor-discount forecast end to end: drivers, backtest, model choice, forecast.

Steps (PLAN 7.2):

1. Build the weekly panels from daily competitor prices (`panel`).
2. Explain discount depth with the fixed-effects regression (`drivers`).
3. Build leakage-free forecast rows (`features`) and backtest four models on the last
   `holdout_weeks` target weeks: every model is fitted once on rows whose target week ends
   before the holdout starts, and each holdout row is forecast from its own origin's
   information. Metrics are pooled over all horizons 1..horizon_weeks.
4. Choose the model with the lowest Brier score, refit it on every labelled row, and forecast
   P(discount) for each competitor, category and week of the horizon after `as_of`, with the
   expected depth given a discount and the cell's historical rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from pricelab.errors import InvalidInput
from pricelab.models.reverse import metrics as score
from pricelab.models.reverse.classifiers import DepthModel, ProbabilityModel, make_model
from pricelab.models.reverse.drivers import RegressionFit, explain_discount_depth
from pricelab.models.reverse.events import extend_calendar
from pricelab.models.reverse.features import forecast_rows, week_features
from pricelab.models.reverse.panel import (
    WeekGrid,
    cell_weeks,
    competitor_daily,
    discount_week_rates,
    make_grid,
    our_daily_depth,
    product_weeks,
)
from pricelab.progress import ProgressFn, noop_progress, sub_progress
from pricelab.schema import (
    CalibrationBin,
    ClassifierId,
    ClassifierMetrics,
    CompetitorForecastConfig,
    CompetitorForecastResult,
    Dataset,
    DiscountForecastCell,
    Estimate,
    Notice,
)
from pricelab.text import article, count, count_range, day, listing, number, percent, points

MODEL_ORDER: tuple[ClassifierId, ...] = ("base_rate", "last_year", "logistic", "lightgbm")
CALIBRATION_PLOT_MODELS: tuple[ClassifierId, ...] = ("logistic", "lightgbm")
MIN_TRAIN_WEEKS = 12
EXTREME_RATE = 0.05
CANDIDATE_THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)


@dataclass
class Prepared:
    """The weekly data every later step uses."""

    grid: WeekGrid
    daily: pd.DataFrame
    product_panel: pd.DataFrame
    cells: pd.DataFrame
    weeks: pd.DataFrame
    rows: pd.DataFrame
    used_reference_fallback: bool


def prepare(dataset: Dataset, config: CompetitorForecastConfig) -> Prepared:
    """Panels, calendar features and forecast rows (steps 1 and 3 of the module docstring).

    Raises `InvalidInput` when the competitor history has too few complete weeks.
    """
    daily, fallback = competitor_daily(dataset, config.discount_threshold)
    as_of = pd.Timestamp(daily["date"].max())
    grid = make_grid(pd.Timestamp(daily["date"].min()), as_of)
    n_weeks = -grid.first_week
    needed = config.holdout_weeks + MIN_TRAIN_WEEKS + config.horizon_weeks
    if n_weeks < needed:
        raise InvalidInput(
            f"The competitor forecast needs at least {count(needed, 'complete week')} of "
            f"competitor prices for {article(f'{config.holdout_weeks}-week')} backtest; the data "
            f"have {number(max(n_weeks, 0))}. Use a shorter backtest window."
        )
    our = our_daily_depth(dataset)
    calendar = extend_calendar(
        dataset.calendar, as_of + pd.Timedelta(days=7 * (config.horizon_weeks + 9))
    )
    weeks = week_features(grid, calendar, last_week=config.horizon_weeks - 1)
    cells = cell_weeks(daily, our, grid)
    return Prepared(
        grid=grid,
        daily=daily,
        product_panel=product_weeks(daily, our, grid),
        cells=cells,
        weeks=weeks,
        rows=forecast_rows(cells, weeks, config.horizon_weeks),
        used_reference_fallback=fallback,
    )


def split_backtest(rows: pd.DataFrame, holdout_weeks: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Labelled rows split by target week: train = before the last `holdout_weeks`, test = in
    them. Every training label is known before the first test week starts."""
    labelled = rows.loc[(rows["target"] <= -1) & rows["y"].notna()]
    in_test = labelled["target"] >= -holdout_weeks
    return labelled.loc[~in_test].reset_index(drop=True), labelled.loc[in_test].reset_index(
        drop=True
    )


@dataclass
class Evaluation:
    metrics: list[ClassifierMetrics]
    calibration: list[CalibrationBin]
    chosen: ClassifierId
    depth_mae: float | None
    depth_baseline_mae: float | None


def evaluate(
    train: pd.DataFrame, test: pd.DataFrame, threshold: float, progress: ProgressFn
) -> Evaluation:
    """Fit every model on `train`, score it on `test` (step 3)."""
    y = test["y"].to_numpy(dtype=float)
    metrics, calibration, brier = [], [], {}
    for i, model_id in enumerate(MODEL_ORDER):
        model = make_model(model_id)
        progress(i / len(MODEL_ORDER), f"Backtesting: {model.label}")
        model.fit(train)
        p = model.predict(test)
        brier[model_id] = score.brier(y, p)
        metrics.append(
            ClassifierMetrics(
                model_id=model_id,
                label=model.label,
                auc=score.auc(y, p),
                brier=brier[model_id],
                log_loss=score.log_loss(y, p),
                n_test=len(y),
                positive_rate=float(y.mean()),
            )
        )
        if model_id in CALIBRATION_PLOT_MODELS:
            calibration += [
                CalibrationBin(
                    model_id=model_id,
                    bin_lo=b.lo,
                    bin_hi=b.hi,
                    mean_predicted=b.mean_predicted,
                    observed_rate=b.observed_rate,
                    n=b.n,
                )
                for b in score.calibration_bins(y, p)
            ]
    chosen = min(MODEL_ORDER, key=lambda m: (brier[m], MODEL_ORDER.index(m)))

    depth = DepthModel(threshold)
    depth.fit(train)
    positive = test.loc[(test["y"] == 1.0) & test["target_depth"].notna()]
    depth_mae = baseline_mae = None
    if len(positive) and depth.overall is not None:
        truth = positive["target_depth"].to_numpy()
        depth_mae = float(np.mean(np.abs(depth.predict(positive) - truth)))
        baseline_mae = float(np.mean(np.abs(depth.predict_cell_mean(positive) - truth)))
    return Evaluation(metrics, calibration, chosen, depth_mae, baseline_mae)


def live_forecast(
    prepared: Prepared, chosen: ClassifierId, threshold: float
) -> list[DiscountForecastCell]:
    """Refit the chosen model on every labelled row and forecast from the last week (step 4)."""
    rows = prepared.rows
    labelled = rows.loc[(rows["target"] <= -1) & rows["y"].notna()]
    future = rows.loc[(rows["origin"] == -1) & (rows["target"] >= 0)].reset_index(drop=True)
    model: ProbabilityModel = make_model(chosen)
    model.fit(labelled)
    depth = DepthModel(threshold)
    depth.fit(labelled)
    probability = np.clip(model.predict(future), 0.0, 1.0)
    expected_depth = depth.predict(future)

    history = prepared.cells.dropna(subset=["y"])
    rate = history.groupby(["competitor", "category"])["y"].mean()
    starts = prepared.grid.start_of(future["target"].to_numpy())
    cells = [
        DiscountForecastCell(
            competitor=str(row.competitor),
            category=str(row.category),
            week_start=start.date(),
            probability=float(p),
            expected_depth=None if np.isnan(d) else float(d),
            base_rate=float(rate.get((row.competitor, row.category), 0.0)),
        )
        for row, start, p, d in zip(
            future.itertuples(index=False), starts, probability, expected_depth, strict=True
        )
    ]
    return sorted(cells, key=lambda c: (c.competitor, c.category, c.week_start))


def _significant_positive(estimates: list[Estimate], prefix: str) -> list[tuple[str, float]]:
    return [
        (e.term.removeprefix(prefix), e.estimate)
        for e in estimates
        if e.term.startswith(prefix) and e.ci_low is not None and e.ci_low > 0
    ]


def _notes(
    config: CompetitorForecastConfig,
    prepared: Prepared,
    evaluation: Evaluation,
    drivers: list[Estimate],
    fit: RegressionFit | None,
    dataset: Dataset,
) -> list[str]:
    by_id = {m.model_id: m for m in evaluation.metrics}
    chosen = by_id[evaluation.chosen]
    base = by_id["base_rate"]
    test_start = prepared.grid.start_of(np.array([-config.holdout_weeks]))[0]
    notes = [
        f"'Discounts a category in a week' means at least one of the competitor's products in "
        f"that category sold at least {percent(config.discount_threshold)} below its list "
        "price on at least one day of the week.",
        f"Backtest: the models were fitted on the weeks before {day(test_start)} and then "
        f"forecast each of the last {count(config.holdout_weeks, 'week')} "
        f"{count_range(1, config.horizon_weeks, 'week')} ahead, using only what was known at "
        "each forecast origin.",
        f"{chosen.label} has the best Brier score ({chosen.brier:.3f}, against "
        f"{base.brier:.3f} for the base rate; lower is better) and makes the forecast"
        + (f". Its AUC is {chosen.auc:.2f} (0.5 = guessing)." if chosen.auc is not None else "."),
    ]
    if evaluation.depth_mae is not None and evaluation.depth_baseline_mae is not None:
        notes.append(
            "How deep a discount will be, when there is one: in the backtest the depth model was "
            f"off by {points(evaluation.depth_mae)} on average, against "
            f"{points(evaluation.depth_baseline_mae)} for simply using each competitor's "
            "average depth in the category."
        )
    leaders = _significant_positive(drivers, "pre_event:")
    followers = _significant_positive(drivers, "rivals_discount_lag:")
    if leaders:
        notes.append(
            "Discount ahead of retail events (a significant pre-event effect): "
            + listing(
                f"{k} ({points(b)} deeper in the two weeks before an event)" for k, b in leaders
            )
            + "."
        )
    if followers:
        notes.append(
            "Follow rivals' discounts from the previous week, beyond continuing their own (a "
            "significant reaction): "
            + listing(
                f"{k} ({number(10 * b, 1)} points deeper for every 10 points of rivals' discount)"
                for k, b in followers
            )
            + ". This is a timing pattern, not proof of copying: both may react to the same "
            "calendar."
        )
    if fit is not None:
        notes.append(
            f"The depth regression used {count(fit.n_obs, 'product-week')}, with standard "
            f"errors clustered by competitor-product ({count(fit.n_pairs, 'pair')}) and by week "
            f"({count(fit.n_weeks, 'week')})."
        )
    if dataset.truth is not None and dataset.truth.competitor_personalities:
        truth = dataset.truth.competitor_personalities
        notes.append(
            "Simulated data: the true personalities are "
            + ", ".join(f"{k} = {v}" for k, v in sorted(truth.items()))
            + "."
        )
    return notes


def _threshold_hint(prepared: Prepared, current: float) -> str:
    """Suggest the candidate threshold whose share of discount weeks is closest to one half
    (the most informative split), when that share is not itself extreme."""
    rates = discount_week_rates(prepared.daily, prepared.grid, CANDIDATE_THRESHOLDS)
    best = min(rates, key=lambda t: (abs(rates[t] - 0.5), t))
    if abs(best - current) < 1e-9 or not EXTREME_RATE < rates[best] < 1 - EXTREME_RATE:
        return ""
    return (
        f" Over the whole history, {article(f'{percent(best)} threshold')} would make "
        f"{percent(rates[best])} of competitor-category weeks discount weeks."
    )


def _notices(prepared: Prepared, test: pd.DataFrame, threshold: float) -> list[Notice]:
    notices = []
    if prepared.used_reference_fallback:
        notices.append(
            Notice(
                level="info",
                code="no_competitor_list_price",
                message="Some competitor rows have no list price; their discount depth is "
                "measured against the highest price of the previous 28 days.",
            )
        )
    rate = float(test["y"].mean()) if len(test) else 0.0
    if rate > 1 - EXTREME_RATE or rate < EXTREME_RATE:
        notices.append(
            Notice(
                level="warning",
                code="extreme_discount_rate",
                message=f"{percent(rate)} of test weeks count as discount weeks at the "
                f"{percent(threshold)} threshold, so there is little to forecast; try a "
                "different threshold." + _threshold_hint(prepared, threshold),
            )
        )
    return notices


def _unavailable(dataset: Dataset, config: CompetitorForecastConfig) -> CompetitorForecastResult:
    return CompetitorForecastResult(
        dataset_id=dataset.id,
        created_at=datetime.now(UTC),
        config=config,
        available=False,
        unavailable_reason="This dataset has no competitor prices, so there is nothing to "
        "forecast. Upload a competitor_prices table to enable the competitor forecast.",
        notices=[
            Notice(
                level="info",
                code="no_competitor_data",
                message="No competitor data: the competitor forecast is switched off.",
            )
        ],
    )


def run(
    dataset: Dataset, config: CompetitorForecastConfig, *, progress: ProgressFn = noop_progress
) -> CompetitorForecastResult:
    """Steps 1-4 of the module docstring."""
    if dataset.competitor_prices is None or dataset.competitor_prices.empty:
        return _unavailable(dataset, config)
    progress(0.0, "Building weekly competitor panels")
    prepared = prepare(dataset, config)

    progress(0.1, "Explaining competitor discount depth")
    drivers, fit, notices = explain_discount_depth(prepared.product_panel, prepared.weeks)

    progress(0.3, "Backtesting the forecast models")
    train, test = split_backtest(prepared.rows, config.holdout_weeks)
    if train.empty or test.empty:
        raise InvalidInput("Not enough labelled competitor weeks for the backtest.")
    evaluation = evaluate(train, test, config.discount_threshold, sub_progress(progress, 0.3, 0.8))

    chosen_label = next(m.label for m in evaluation.metrics if m.model_id == evaluation.chosen)
    progress(0.8, f"Forecasting with the chosen model ({chosen_label})")
    forecast = live_forecast(prepared, evaluation.chosen, config.discount_threshold)
    result = CompetitorForecastResult(
        dataset_id=dataset.id,
        created_at=datetime.now(UTC),
        config=config,
        available=True,
        as_of=prepared.grid.as_of.date(),
        chosen_model=evaluation.chosen,
        drivers=drivers,
        forecast=forecast,
        metrics=evaluation.metrics,
        calibration=evaluation.calibration,
        notes=_notes(config, prepared, evaluation, drivers, fit, dataset),
        notices=notices + _notices(prepared, test, config.discount_threshold),
    )
    progress(1.0, "Competitor forecast finished")
    return result
