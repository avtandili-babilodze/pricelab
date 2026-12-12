"""The accuracy backtest: seasonal naive vs. the GLM vs. LightGBM on held-out weeks (PLAN 7.3).

For each fold (see `splits`): every model is fitted on the training period only and forecasts
each product-day of the test window. All three are scored on the same rows against actual
units sold, and the rows of all folds are pooled for the metrics.

Demand vs. sales. The truth is *sales*, and on a day that sold out sales are below demand. The
backtest therefore scores forecasts of expected sales wherever stock is known: the GLM's
E[min(D, S)] (closed form for the negative binomial), LightGBM trained on sales with the stock
among its features and capped at it, and the seasonal naive capped at it. Excluding stockout
days instead would select on the outcome (a day is a stockout *because* demand was high),
biasing every model's error downwards on exactly the days that matter. Without stock data the
forecasts are demand forecasts, and a notice says that they overshoot on sold-out days.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from pricelab.errors import InvalidInput
from pricelab.models.accuracy.gbm import (
    build_features,
    feature_labels,
    feature_space,
    fit_gbm,
    predict_gbm,
)
from pricelab.models.accuracy.glm import GlmFitter, fit_glm_with_drivers, glm_forecast
from pricelab.models.accuracy.metrics import PointMetrics, interval_coverage, point_metrics
from pricelab.models.accuracy.naive import WEEK_DAYS, seasonal_naive
from pricelab.models.accuracy.splits import MIN_TRAIN_DAYS, Fold, make_folds, truncate_dataset
from pricelab.models.demand import SCENARIO_COLUMNS, scenario_from_history
from pricelab.progress import ProgressFn, noop_progress, sub_progress
from pricelab.schema import (
    AccuracyConfig,
    AccuracyResult,
    Dataset,
    FeatureImportance,
    ForecastMetrics,
    ForecastModelId,
    Notice,
    PredVsActualPoint,
)
from pricelab.text import article, count, day, day_range, listing, number, points, verb

LIGHTGBM_LABEL = "LightGBM (Poisson)"
MAX_VALIDATION_WEEKS = 8
MIN_VALIDATION_WEEKS = 2


@dataclass(frozen=True)
class BacktestOptions:
    """Settings that are not part of the API config."""

    glm_draws: int = 200
    """Parameter draws for the GLM's predictive intervals (0: ignore parameter uncertainty)."""
    seed: int = 0
    min_train_days: int = MIN_TRAIN_DAYS


@dataclass
class FoldResult:
    """Everything one fold contributes: per-row forecasts and per-fold facts."""

    fold: Fold
    rows: pd.DataFrame
    """Columns: date, product_id, actual, stockout, seasonal_naive, glm, lightgbm, and the
    per-row interval memberships glm_in_80/95 (weights) and lightgbm_in_80/95 (0/1)."""
    naive_label: str
    naive_season_days: int
    glm_model_id: str
    importance: dict[str, float]
    rejected_products: list[str] = field(default_factory=list)
    notices: list[Notice] = field(default_factory=list)


def product_categories(dataset: Dataset) -> dict[str, str]:
    products = dataset.products
    if "category" not in products.columns:
        return {}
    category = products["category"].astype("str").fillna("all")
    return dict(zip(products["product_id"].astype("str"), category, strict=True))


def validation_days(holdout_weeks: int, train_days: int) -> int:
    """Length of LightGBM's early-stopping slice: the test length within [2, 8] weeks, but
    never more than a quarter of the training period."""
    weeks = min(max(holdout_weeks, MIN_VALIDATION_WEEKS), MAX_VALIDATION_WEEKS)
    return min(7 * weeks, train_days // 4)


def _run_fold(
    dataset: Dataset,
    history: pd.DataFrame,
    fold: Fold,
    config: AccuracyConfig,
    fit_glm: GlmFitter,
    options: BacktestOptions,
    rng: np.random.Generator,
    progress: ProgressFn,
) -> FoldResult:
    train = history.loc[history["date"] <= fold.train_end].reset_index(drop=True)
    in_window = history["date"].between(fold.test_start, fold.test_end)
    test = history.loc[in_window & history["product_id"].isin(set(train["product_id"]))]
    test = test.reset_index(drop=True)
    if test.empty:
        raise InvalidInput(
            f"No product in the test window starting {day(fold.test_start)} has any sales "
            "before it, so there is nothing to train on."
        )
    window = f"window {fold.index + 1}"

    progress(0.0, f"Seasonal naive ({window})")
    naive = seasonal_naive(train, test, fold)

    progress(0.05, f"Fitting the GLM on the training period ({window})")
    model = fit_glm(
        truncate_dataset(dataset, fold.train_end),
        config.glm_model,
        sub_progress(progress, 0.05, 0.6),
    )
    progress(0.6, f"GLM forecasts and intervals ({window})")
    actual = test["units_sold"].to_numpy(dtype=float)
    glm, glm_notices = glm_forecast(
        model, test[list(SCENARIO_COLUMNS)], actual, n_draws=options.glm_draws, rng=rng
    )

    progress(0.7, f"Training LightGBM ({window})")
    space = feature_space(train, product_categories(dataset), dataset.calendar)
    valid_from = fold.train_end - pd.Timedelta(
        days=validation_days(config.holdout_weeks, fold.train_days) - 1
    )
    gbm = fit_gbm(
        build_features(train, space),
        train["units_sold"].to_numpy(dtype=float),
        train["stock_on_hand"].to_numpy(dtype=float),
        (train["date"] >= valid_from).to_numpy(),
        labels=feature_labels(space),
        seed=options.seed + fold.index,
    )
    stock = test["stock_on_hand"].to_numpy(dtype=float)
    boosted = predict_gbm(gbm, build_features(test, space), stock)
    progress(1.0, f"Scored {window}")

    rows = pd.DataFrame(
        {
            "date": test["date"].to_numpy(),
            "product_id": test["product_id"].to_numpy(),
            "actual": actual,
            "stockout": test["stockout"].to_numpy(dtype=bool),
            "has_stock": ~np.isnan(stock),
            "seasonal_naive": naive.values,
            "glm": glm.point,
            "lightgbm": boosted.point,
            "glm_in_80": glm.inside_80,
            "glm_in_95": glm.inside_95,
            "lightgbm_in_80": interval_coverage(actual, boosted.lower[0.80], boosted.upper[0.80]),
            "lightgbm_in_95": interval_coverage(actual, boosted.lower[0.95], boosted.upper[0.95]),
        }
    )
    return FoldResult(
        fold=fold,
        rows=rows,
        naive_label=naive.label,
        naive_season_days=naive.season_days,
        glm_model_id=str(model.model_id),
        importance=gbm.importance,
        rejected_products=glm.rejected_products,
        notices=glm_notices,
    )


def _metric(
    model_id: ForecastModelId,
    label: str,
    scores: PointMetrics,
    coverage_80: float | None,
    coverage_95: float | None,
) -> ForecastMetrics:
    return ForecastMetrics(
        model_id=model_id,
        label=label,
        wape=scores.wape,
        rmse=scores.rmse,
        mae=scores.mae,
        bias=scores.bias,
        coverage_80=coverage_80,
        coverage_95=coverage_95,
        n_test=scores.n,
    )


def _pooled_importance(folds: list[FoldResult]) -> list[FeatureImportance]:
    """Gain shares averaged over folds (each fold's shares sum to 1, so the average does)."""
    shares = [f.importance for f in folds if f.importance]
    if not shares:
        return []
    labels = sorted({label for share in shares for label in share})
    mean = {label: sum(s.get(label, 0.0) for s in shares) / len(shares) for label in labels}
    ordered = sorted(mean.items(), key=lambda item: (-item[1], item[0]))
    return [FeatureImportance(feature=label, importance=value) for label, value in ordered]


def _daily_totals(rows: pd.DataFrame) -> list[PredVsActualPoint]:
    totals = rows.groupby("date", sort=True)[["actual", "seasonal_naive", "glm", "lightgbm"]].sum()
    return [
        PredVsActualPoint(
            date=day.date(),
            actual=float(row["actual"]),
            seasonal_naive=float(row["seasonal_naive"]),
            glm=float(row["glm"]),
            lightgbm=float(row["lightgbm"]),
        )
        for day, row in totals.iterrows()
    ]


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _span(fold: Fold) -> str:
    """A test window's length: "8 weeks", or "10 days" when not whole weeks."""
    days = (fold.test_end - fold.test_start).days + 1
    return count(days // 7, "week") if days % 7 == 0 else count(days, "day")


def _notes(
    metrics: dict[str, ForecastMetrics], rows: pd.DataFrame, folds: list[FoldResult]
) -> list[str]:
    """Plain-English reading of the comparison, driven by the numbers."""
    naive, glm, boosted = metrics["seasonal_naive"], metrics["glm"], metrics["lightgbm"]
    best = min(metrics.values(), key=lambda m: m.wape)
    first, last = folds[0].fold, folds[-1].fold
    window = (
        f"the last {len(folds)} windows of {_span(first)} each, refitting every model before "
        "each and pooling the errors"
        if len(folds) > 1
        else day_range(first.test_start, last.test_end)
    )
    notes = [
        f"Every model was fitted only on data before its test window ({window}) and scored on "
        f"{count(glm.n_test, 'product-day')} of actual sales.",
        f"{best.label} has the lowest error: WAPE {_pct(best.wape)}, against "
        + ", ".join(f"{m.label} {_pct(m.wape)}" for m in metrics.values() if m is not best)
        + ". WAPE is total absolute error as a share of total sales.",
    ]
    gap = glm.wape - boosted.wape
    if gap > 0:
        notes.append(
            f"LightGBM forecasts better (its WAPE is {points(gap)} lower), but it explains less: "
            "its importances say which inputs it uses, not by how much a price change moves "
            "sales. The GLM's coefficients are elasticities and lifts with confidence "
            "intervals, which is what pricing decisions need."
        )
    else:
        notes.append(
            f"The GLM forecasts as well as LightGBM or better ({_pct(glm.wape)} vs. "
            f"{_pct(boosted.wape)} WAPE) and also explains: its coefficients are elasticities "
            "and lifts with confidence intervals, while LightGBM's importances only say which "
            "inputs it uses."
        )
    if glm.coverage_95 is not None and boosted.coverage_95 is not None:
        notes.append(
            f"Intervals: the GLM's 80% and 95% intervals contained {_pct(glm.coverage_80 or 0)} "
            f"and {_pct(glm.coverage_95)} of actual sales; LightGBM's conformal intervals "
            f"{_pct(boosted.coverage_80 or 0)} and {_pct(boosted.coverage_95)}. Close to 80% and "
            "95% means the stated uncertainty is honest."
        )
    if naive.wape < min(glm.wape, boosted.wape):
        notes.append(
            "The seasonal-naive baseline beat both models here: the models' inputs explain "
            "less of the test window than last season's pattern does."
        )
    notes.append(
        "This is a conditional forecast: both models were given the actual test-period prices, "
        "competitor prices, stock and events, which are known only after the fact. It measures "
        "how well each explains sales given those inputs; a forecast of the future would also "
        "have to forecast them."
    )
    if rows["has_stock"].any():
        stockouts = float(rows["stockout"].mean())
        notes.append(
            f"The truth is units sold. {_pct(stockouts)} of the test product-days sold out, where "
            "demand exceeded sales, so the models forecast expected sales E[min(demand, stock)] "
            "rather than demand."
        )
    return notes


def _notices(
    dataset: Dataset,
    rows: pd.DataFrame,
    folds: list[FoldResult],
    config: AccuracyConfig,
    skipped: list[str],
    options: BacktestOptions,
) -> list[Notice]:
    notices = list({n.code: n for f in folds for n in f.notices}.values())
    if not rows["has_stock"].any():
        notices.append(
            Notice(
                level="warning",
                code="no_stock_data",
                message="No stock data: the forecasts are demand forecasts, not capped by stock, "
                "so on days that sold out they overshoot sales.",
            )
        )
    if not dataset.capabilities().has_competitors:
        notices.append(
            Notice(
                level="info",
                code="no_competitor_data",
                message="No competitor data: both models forecast without competitor prices.",
            )
        )
    used = sorted({f.glm_model_id for f in folds})
    if used != [config.glm_model]:
        notices.append(
            Notice(
                level="warning",
                code="glm_fallback",
                message=f"The requested GLM {config.glm_model} could not be fitted; "
                f"{listing(used)} {verb(len(used), 'was')} used instead.",
            )
        )
    if any(f.naive_season_days == WEEK_DAYS for f in folds):
        notices.append(
            Notice(
                level="info",
                code="naive_weekly",
                message="Less than a year of history before the test window: the seasonal-naive "
                "baseline repeats the last training week instead of last year.",
            )
        )
    if skipped:
        n = len(skipped)
        shown = listing(skipped) if n <= 5 else f"{', '.join(skipped[:5])} and {number(n - 5)} more"
        notices.append(
            Notice(
                level="info",
                code="products_skipped",
                message=f"{count(n, 'product')} {verb(n, 'was')} left out of the test because "
                f"{'it has' if n == 1 else 'they have'} no usable training history: {shown}.",
            )
        )
    if options.glm_draws == 0:
        notices.append(
            Notice(
                level="info",
                code="glm_plug_in_intervals",
                message="The GLM's intervals use the fitted parameters only (no parameter "
                "uncertainty), so they may be slightly too narrow.",
            )
        )
    return notices


MIN_HOLDOUT_WEEKS = 2
"""Matches AccuracyConfig.holdout_weeks' lower bound."""


def fit_holdout_to_history(
    config: AccuracyConfig,
    first_date: pd.Timestamp,
    last_date: pd.Timestamp,
    min_train_days: int,
) -> AccuracyConfig:
    """Shorten the test window when the history is too short for the requested one.

    A short real dataset (for example 90 days) cannot spare 8 test weeks and still keep
    `min_train_days` of training data. The window is cut to the longest whole number of weeks
    that fits, but never below the schema's minimum of 2 weeks; if even that does not fit, the
    config is returned unchanged and `make_folds` raises the usual `InvalidInput`.
    """
    total_days = (last_date - first_date).days + 1
    spare = total_days - min_train_days
    fitting = spare // (7 * config.rolling_origins)
    if fitting >= config.holdout_weeks or fitting < MIN_HOLDOUT_WEEKS:
        return config
    return config.model_copy(update={"holdout_weeks": int(fitting)})


def _holdout_notice(requested_weeks: int, config: AccuracyConfig) -> list[Notice]:
    if config.holdout_weeks == requested_weeks:
        return []
    if config.rolling_origins > 1:
        windows = count(config.rolling_origins, "test window")
        asked, which = f"{windows} of {count(requested_weeks, 'week')}", "each window"
    else:
        asked, which = f"{article(f'{requested_weeks}-week')} test window", "the window"
    return [
        Notice(
            level="info",
            code="holdout_shortened",
            message=(
                f"The history is too short for {asked}, so {which} was shortened to "
                f"{count(config.holdout_weeks, 'week')}. Short test windows give noisier "
                "accuracy numbers."
            ),
        )
    ]


def run_backtest(
    dataset: Dataset,
    config: AccuracyConfig,
    *,
    fit_glm: GlmFitter = fit_glm_with_drivers,
    options: BacktestOptions | None = None,
    progress: ProgressFn = noop_progress,
) -> AccuracyResult:
    """Run the backtest of the module docstring and assemble the API result."""
    options = options or BacktestOptions()
    progress(0.0, "Preparing the backtest")
    history = scenario_from_history(dataset)
    if history.empty:
        raise InvalidInput("The dataset has no sales rows.")
    history = history.sort_values(["date", "product_id"], ignore_index=True)
    first_date, last_date = history["date"].min(), history["date"].max()
    requested_weeks = config.holdout_weeks
    config = fit_holdout_to_history(config, first_date, last_date, options.min_train_days)
    folds = make_folds(
        first_date,
        last_date,
        config.holdout_weeks,
        config.rolling_origins,
        min_train_days=options.min_train_days,
    )
    rng = np.random.default_rng(options.seed)
    n_folds = len(folds)
    results = [
        _run_fold(
            dataset,
            history,
            fold,
            config,
            fit_glm,
            options,
            rng,
            sub_progress(progress, 0.95 * i / n_folds, 0.95 * (i + 1) / n_folds),
        )
        for i, fold in enumerate(folds)
    ]
    progress(0.95, "Scoring")

    pooled = pd.concat([r.rows for r in results], ignore_index=True)
    predictable = pooled["glm"].notna().to_numpy()
    rows = pooled.loc[predictable].reset_index(drop=True)
    if rows.empty or rows["actual"].sum() <= 0:
        raise InvalidInput("The test windows have no sales to score the forecasts against.")
    skipped = sorted({p for r in results for p in r.rejected_products})
    window_products = set(
        history.loc[history["date"].between(folds[0].test_start, folds[-1].test_end), "product_id"]
    )
    skipped = sorted(set(skipped) | (window_products - set(rows["product_id"])))

    actual = rows["actual"].to_numpy()
    glm_label = "GLM (" + " and ".join(sorted({r.glm_model_id for r in results})) + ")"
    metrics = {
        "seasonal_naive": _metric(
            "seasonal_naive",
            results[0].naive_label,
            point_metrics(actual, rows["seasonal_naive"].to_numpy()),
            None,
            None,
        ),
        "glm": _metric(
            "glm",
            glm_label,
            point_metrics(actual, rows["glm"].to_numpy()),
            float(rows["glm_in_80"].mean()),
            float(rows["glm_in_95"].mean()),
        ),
        "lightgbm": _metric(
            "lightgbm",
            LIGHTGBM_LABEL,
            point_metrics(actual, rows["lightgbm"].to_numpy()),
            float(rows["lightgbm_in_80"].mean()),
            float(rows["lightgbm_in_95"].mean()),
        ),
    }
    result = AccuracyResult(
        dataset_id=dataset.id,
        created_at=datetime.now(UTC),
        config=config,
        train_start=folds[0].train_start.date(),
        train_end=folds[0].train_end.date(),
        test_start=folds[0].test_start.date(),
        test_end=folds[-1].test_end.date(),
        metrics=list(metrics.values()),
        daily_totals=_daily_totals(rows),
        feature_importance=_pooled_importance(results),
        notes=_notes(metrics, rows, results),
        notices=_notices(dataset, rows, results, config, skipped, options)
        + _holdout_notice(requested_weeks, config),
    )
    progress(1.0, "Backtest finished")
    return result
