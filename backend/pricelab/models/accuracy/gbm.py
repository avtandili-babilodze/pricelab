"""LightGBM in the backtest: gradient-boosted trees on the same inputs as the GLM.

Features (built only from the scenario table, so both models see the same information):
product id and category (categorical), log price relative to the product's typical list price,
discount depth, log gap to the cheapest in-stock competitor, the competitors' out-of-stock share,
log(1 + own stock), day of week, day of year, and one column per calendar event holding the
GLM's event exposure: 1 on the event days and a linear build-up ramp before the big retail
events (`features.calendar`). With plain 0/1 event flags the trees could not see the week
before Black Friday coming, which the GLM's ramp does: an unfair comparison.

Objective: Poisson deviance, L(y, ŷ) = 2·[y·log(y/ŷ) − (y − ŷ)], with a log link. Its minimiser
is the conditional *mean* for any non-negative outcome, overdispersed or not (it is a Bregman
divergence), so it targets the same quantity as the GLM without a variance assumption. (A
Tweedie objective would add a variance-power hyperparameter to tune, for no gain in the mean.)

The target is sales, not demand, with own stock among the features, and predictions are capped
at the stock: the trees learn "low stock, low sales" directly.

Early stopping: the last weeks of the training period are held out as a validation slice; the
number of boosting rounds that minimises the validation deviance is kept, and the model is
refitted on the whole training period with that many rounds.

Prediction intervals: split-conformal (Vovk et al.; Lei et al. 2018), normalised for counts.
On the validation slice, with that slice's out-of-sample predictions ŷ:

    σ(ŷ) = sqrt(ŷ + φ·ŷ² + 1/4)     a negative-binomial-shaped scale; φ = 1/θ is fitted by moments,
                                     φ = max(0, Σ[(y − ŷ)² − ŷ]) / Σŷ²; the 1/4 keeps σ ≥ 1/2 unit
    s = |y − ŷ| / σ(ŷ)               the conformity score
    q_α = the ⌈(n + 1)(1 − α)⌉-th smallest score

and the interval for a new row is [max(0, ŷ − q_α·σ), min(ŷ + q_α·σ, stock)]. If validation and
test rows are exchangeable, it covers with probability ≥ 1 − α, without any distributional
assumption. Time series are not exactly exchangeable (the test lies later), which is why the
backtest *measures* the coverage instead of trusting the guarantee. Choosing the number of
rounds on the same slice makes its residuals very slightly optimistic; the refit on more recent
data works the other way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from pricelab.features.calendar import (
    EventCalendar,
    day_numbers,
    event_exposure,
    extended_calendar,
    listed_matrix,
)
from pricelab.models.accuracy.predictive import whole_stock
from pricelab.retail_calendar import event_label

BASE_FEATURE_LABELS: dict[str, str] = {
    "product": "product (base demand)",
    "category": "category",
    "log_rel_price": "log relative price",
    "discount_depth": "discount depth",
    "competitor_gap": "cheapest competitor gap",
    "competitor_oos": "competitors out of stock",
    "log_stock": "own stock",
    "day_of_week": "day of week",
    "day_of_year": "season (day of year)",
}
EVENT_PREFIX = "event_"
CATEGORICAL = ["product", "category"]

LGB_PARAMS: dict[str, object] = {
    "objective": "poisson",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 40,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "cat_smooth": 10.0,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 4,  # fixed, so results do not depend on the machine's core count
    "verbose": -1,
}
MAX_ROUNDS = 2000
PATIENCE = 100
ROUNDS_WITHOUT_VALIDATION = 300
SCALE_FLOOR = 0.25


@dataclass(frozen=True)
class FeatureSpace:
    """What feature building learnt from the training rows only."""

    products: list[str]
    categories: list[str]
    category_of: dict[str, str]
    reference_price: dict[str, float]
    """Median list price of each product over the training period (the typical price p̄)."""
    event_keys: list[str]
    calendar: EventCalendar
    """Event days per key, extended past the training data, for the build-up ramps."""


def feature_space(
    train: pd.DataFrame, category_of: dict[str, str], calendar: pd.DataFrame
) -> FeatureSpace:
    """Learn the product list, categories, typical prices and event keys from training rows.

    `calendar` is the dataset's event table: holidays are known in advance, so the whole table
    may be used (it is extended past the training data exactly as the GLM's is)."""
    products = sorted(train["product_id"].astype(str).unique())
    reference = train.groupby("product_id")["original_price"].median()
    events = sorted(train["events"].explode().dropna().astype(str).unique())
    categories = sorted({category_of.get(p, "all") for p in products})
    return FeatureSpace(
        products=products,
        categories=categories,
        category_of={p: category_of.get(p, "all") for p in products},
        reference_price={str(k): float(v) for k, v in reference.items()},
        event_keys=events,
        calendar=extended_calendar(calendar, pd.Timestamp(train["date"].max()).date()),
    )


def _event_column(index: int) -> str:
    # Positional names: event keys from uploaded calendars may hold characters LightGBM rejects.
    return f"{EVENT_PREFIX}{index}"


def _event_exposures(rows: pd.DataFrame, space: FeatureSpace) -> pd.DataFrame:
    """One column per event key: the GLM's exposure with build-up (`features.calendar`), 1 on
    the event days listed in the row's `events`, a linear ramp in the days before them."""
    keys = space.event_keys
    listed = listed_matrix(rows["events"], keys)
    exposure = event_exposure(day_numbers(rows["date"]), space.calendar, keys, listed=listed)
    return pd.DataFrame(exposure, columns=[_event_column(i) for i in range(len(keys))])


def build_features(rows: pd.DataFrame, space: FeatureSpace) -> pd.DataFrame:
    """The LightGBM feature table for scenario rows (module docstring), index 0..n−1."""
    rows = rows.reset_index(drop=True)
    product = rows["product_id"].astype(str)
    price = rows["price"].to_numpy(dtype=float)
    reference = product.map(space.reference_price).to_numpy(dtype=float)
    frame = pd.DataFrame(
        {
            "product": pd.Categorical(product, categories=space.products),
            "category": pd.Categorical(product.map(space.category_of), categories=space.categories),
            "log_rel_price": np.log(price / reference),
            "discount_depth": 1.0 - price / rows["original_price"].to_numpy(dtype=float),
            "competitor_gap": np.log(rows["competitor_price"].to_numpy(dtype=float) / price),
            "competitor_oos": rows["competitor_out_of_stock_share"].to_numpy(dtype=float),
            "log_stock": np.log1p(rows["stock_on_hand"].to_numpy(dtype=float)),
            "day_of_week": rows["date"].dt.day_of_week.to_numpy(dtype=float),
            "day_of_year": rows["date"].dt.day_of_year.to_numpy(dtype=float),
        }
    )
    return pd.concat([frame, _event_exposures(rows, space)], axis=1)


def feature_labels(space: FeatureSpace) -> dict[str, str]:
    """Human-readable name of every feature column."""
    events = {
        _event_column(i): f"event: {event_label(key)}" for i, key in enumerate(space.event_keys)
    }
    return {**BASE_FEATURE_LABELS, **events}


@dataclass
class GbmFit:
    booster: lgb.Booster
    columns: list[str]
    best_iteration: int
    phi: float
    """Moment estimate of the overdispersion φ = 1/θ on the validation slice."""
    conformal_q: dict[float, float]
    """Conformal score quantile q_α per nominal level 1 − α (0.80 and 0.95)."""
    importance: dict[str, float]
    """Share of total split gain per human-readable feature (sums to 1, or empty)."""


def _capped(prediction: np.ndarray, stock: np.ndarray) -> np.ndarray:
    cap = whole_stock(stock)
    return np.where(np.isnan(cap), prediction, np.minimum(prediction, cap))


def _scale(y_hat: np.ndarray, phi: float) -> np.ndarray:
    return np.sqrt(y_hat + phi * y_hat**2 + SCALE_FLOOR)


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """The ⌈(n + 1)·level⌉-th smallest score (∞ when that rank exceeds n)."""
    ordered = np.sort(np.asarray(scores, dtype=float))
    rank = math.ceil((len(ordered) + 1) * level)
    return float(ordered[rank - 1]) if 1 <= rank <= len(ordered) else math.inf


def _gain_shares(booster: lgb.Booster, labels: dict[str, str]) -> dict[str, float]:
    gains = booster.feature_importance(importance_type="gain")
    by_label: dict[str, float] = {}
    for name, gain in zip(booster.feature_name(), gains, strict=True):
        label = labels.get(name, name)
        by_label[label] = by_label.get(label, 0.0) + float(gain)
    total = sum(by_label.values())
    if total <= 0:
        return {}
    return {label: gain / total for label, gain in by_label.items() if gain > 0}


def fit_gbm(
    features: pd.DataFrame,
    sales: np.ndarray,
    stock: np.ndarray,
    is_validation: np.ndarray,
    *,
    labels: dict[str, str],
    seed: int,
) -> GbmFit:
    """Early-stopped LightGBM with conformal calibration (module docstring)."""
    columns = [c for c in features.columns if features[c].notna().any()]
    x = features[columns]
    y = np.asarray(sales, dtype=float)
    valid = np.asarray(is_validation, dtype=bool)
    params = {**LGB_PARAMS, "seed": seed}
    categorical = [c for c in CATEGORICAL if c in columns]

    phi, quantiles = 0.0, {0.80: math.inf, 0.95: math.inf}
    rounds = ROUNDS_WITHOUT_VALIDATION
    if valid.any() and (~valid).any():
        fit_set = lgb.Dataset(x[~valid], y[~valid], categorical_feature=categorical)
        valid_set = lgb.Dataset(x[valid], y[valid], reference=fit_set)
        first = lgb.train(
            params,
            fit_set,
            num_boost_round=MAX_ROUNDS,
            valid_sets=[valid_set],
            callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
        )
        rounds = max(int(first.best_iteration), 1)
        y_hat = _capped(first.predict(x[valid], num_iteration=rounds), stock[valid])
        y_valid = y[valid]
        phi = max(0.0, float(np.sum((y_valid - y_hat) ** 2 - y_hat)) / float(np.sum(y_hat**2)))
        scores = np.abs(y_valid - y_hat) / _scale(y_hat, phi)
        quantiles = {level: conformal_quantile(scores, level) for level in (0.80, 0.95)}

    full = lgb.train(
        params, lgb.Dataset(x, y, categorical_feature=categorical), num_boost_round=rounds
    )
    return GbmFit(full, columns, rounds, phi, quantiles, _gain_shares(full, labels))


@dataclass
class GbmForecast:
    point: np.ndarray
    lower: dict[float, np.ndarray]
    upper: dict[float, np.ndarray]


def predict_gbm(fit: GbmFit, features: pd.DataFrame, stock: np.ndarray) -> GbmForecast:
    """Point forecasts (capped at stock) and the conformal 80% and 95% intervals."""
    y_hat = _capped(fit.booster.predict(features[fit.columns]), stock)
    scale = _scale(y_hat, fit.phi)
    cap = whole_stock(stock)
    upper_cap = np.where(np.isnan(cap), np.inf, cap)
    lower, upper = {}, {}
    for level, q in fit.conformal_q.items():
        lower[level] = np.maximum(y_hat - q * scale, 0.0)
        upper[level] = np.minimum(y_hat + q * scale, upper_cap)
    return GbmForecast(point=y_hat, lower=lower, upper=upper)
