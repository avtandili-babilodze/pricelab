"""The four discount-probability models compared in the backtest, and the depth model.

- `BaseRateModel`: each (competitor, category) cell's historical share of discount weeks, with
  a Jeffreys prior, (positives + ½)/(weeks + 1), so a cell never seen discounting does not get
  probability 0 (which would make one surprise cost an infinite log loss).
- `LastYearModel`: "they will do what they did in the same week last year" (0 or 1); cells
  without last year's week fall back to the base rate.
- `LogisticModel`: logistic regression, P(y = 1 | x) = 1/(1 + exp(−x'β)), on the features of
  `features` plus competitor and category indicators and competitor-specific slopes for the
  event and follow-the-rivals features (leaders and followers react to different things), and
  a per-competitor *lead-time profile*: indicators for "an event starts within a week" and
  "within one to two weeks" of the target week's start. A slope on weeks_to_event alone is
  monotone, so it cannot say "this shop discounts only in the week before an event"; with the
  indicators each competitor gets its own bump. (It lowered the logistic Brier score on eight
  of ten simulated markets, and from 0.125 to 0.118 on average over the synthetic test
  markets.) It is fitted by L2-penalised maximum likelihood on standardised columns (penalty
  ½‖β‖², which stabilises the many indicator columns). Missing state values (a week with no
  listing) are filled with training means, plus a 0/1 column saying that something was missing.
- `LightGbmModel`: gradient-boosted trees with the binary log-loss objective, competitor and
  category as categorical features; the number of trees is chosen by early stopping on the last
  fifth of the training weeks, then the model is refitted on all training weeks.
- `DepthModel`: ridge regression of the discount depth in weeks they did discount, on the
  logistic design: the expected depth *given* a discount.
"""

from __future__ import annotations

from typing import Protocol

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from pricelab.models.reverse.features import FEATURES
from pricelab.schema import ClassifierId

INTERACTED = ["pre_event_share", "event_share", "weeks_to_event", "others_lag1"]
"""Features that get one slope per competitor in the logistic model."""
LEAD_TIME_BINS: tuple[tuple[float, float], ...] = ((0.0, 1.0), (1.0, 2.0))
"""Bins of weeks_to_event [low, high) that get one indicator per competitor: the lead-time
profile of the logistic and depth models."""

LGB_PARAMS: dict[str, object] = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_data_in_leaf": 20,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 2,
    "verbose": -1,
}
MAX_ROUNDS = 1000
PATIENCE = 50
ROUNDS_WITHOUT_VALIDATION = 200
VALIDATION_SHARE = 0.2


class ProbabilityModel(Protocol):
    model_id: ClassifierId
    label: str

    def fit(self, rows: pd.DataFrame) -> None: ...

    def predict(self, rows: pd.DataFrame) -> np.ndarray: ...


def _cell(rows: pd.DataFrame) -> pd.Series:
    return rows["competitor"].astype(str) + "\x1f" + rows["category"].astype(str)


class BaseRateModel:
    model_id: ClassifierId = "base_rate"
    label = "Base rate"

    def __init__(self) -> None:
        self.rates = pd.Series(dtype=float)
        self.overall = 0.5

    def fit(self, rows: pd.DataFrame) -> None:
        # One vote per (cell, target week): the same week appears once per horizon.
        weeks = rows.drop_duplicates(["competitor", "category", "target"])
        grouped = weeks["y"].groupby(_cell(weeks).to_numpy())
        self.rates = (grouped.sum() + 0.5) / (grouped.count() + 1.0)
        self.overall = float((weeks["y"].sum() + 0.5) / (len(weeks) + 1.0))

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return _cell(rows).map(self.rates).fillna(self.overall).to_numpy(dtype=float)


class LastYearModel:
    model_id: ClassifierId = "last_year"
    label = "Same week last year"

    def __init__(self) -> None:
        self.fallback = BaseRateModel()

    def fit(self, rows: pd.DataFrame) -> None:
        self.fallback.fit(rows)

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        last_year = rows["last_year"].to_numpy(dtype=float)
        return np.where(np.isnan(last_year), self.fallback.predict(rows), last_year)


class LinearDesign:
    """The logistic (and depth) design matrix, with levels and fill values from training."""

    def __init__(self) -> None:
        self.competitors: list[str] = []
        self.categories: list[str] = []
        self.fill: dict[str, float] = {}

    def fit(self, rows: pd.DataFrame) -> LinearDesign:
        self.competitors = sorted(rows["competitor"].astype(str).unique())
        self.categories = sorted(rows["category"].astype(str).unique())
        means = rows[FEATURES].mean()
        self.fill = {
            name: float(means[name]) if pd.notna(means[name]) else 0.0 for name in FEATURES
        }
        return self

    def transform(self, rows: pd.DataFrame) -> np.ndarray:
        numeric = rows[FEATURES].astype(float)
        missing = numeric.isna().any(axis=1).to_numpy(dtype=float)
        filled = numeric.fillna(self.fill)
        competitor = rows["competitor"].astype(str).to_numpy()
        category = rows["category"].astype(str).to_numpy()
        is_k = [(competitor == k).astype(float) for k in self.competitors]
        blocks = [
            filled.to_numpy(),
            missing[:, None],
            np.column_stack(is_k) if is_k else np.empty((len(rows), 0)),
            np.column_stack([(category == c).astype(float) for c in self.categories]),
        ]
        weeks_to_event = filled["weeks_to_event"].to_numpy()
        lead_time = [
            ((weeks_to_event >= low) & (weeks_to_event < high)).astype(float)
            for low, high in LEAD_TIME_BINS
        ]
        if is_k:
            blocks += [
                np.column_stack([k * filled[name].to_numpy() for k in is_k]) for name in INTERACTED
            ]
            blocks += [np.column_stack([k * in_bin for k in is_k]) for in_bin in lead_time]
        return np.column_stack(blocks)


class LogisticModel:
    model_id: ClassifierId = "logistic"
    label = "Logistic regression"

    def __init__(self) -> None:
        self.design = LinearDesign()
        self.pipeline: Pipeline | None = None
        self.constant: float | None = None

    def fit(self, rows: pd.DataFrame) -> None:
        y = rows["y"].to_numpy(dtype=float)
        if np.unique(y).size < 2:
            self.constant = float(y.mean()) if len(y) else 0.5
            return
        self.design.fit(rows)
        self.pipeline = make_pipeline(
            StandardScaler(), LogisticRegression(alpha=1.0, max_iter=5000)
        )
        self.pipeline.fit(self.design.transform(rows), y)

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            return np.full(len(rows), self.constant if self.constant is not None else 0.5)
        return self.pipeline.predict_proba(self.design.transform(rows))[:, 1]


class LightGbmModel:
    model_id: ClassifierId = "lightgbm"
    label = "LightGBM"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.booster: lgb.Booster | None = None
        self.levels: dict[str, list[str]] = {}
        self.constant: float | None = None
        self.rounds = ROUNDS_WITHOUT_VALIDATION

    def _frame(self, rows: pd.DataFrame) -> pd.DataFrame:
        frame = rows[FEATURES].astype(float).reset_index(drop=True)
        for column in ("competitor", "category"):
            frame[column] = pd.Categorical(
                rows[column].astype(str).to_numpy(), categories=self.levels[column]
            )
        return frame

    def fit(self, rows: pd.DataFrame) -> None:
        y = rows["y"].to_numpy(dtype=float)
        if np.unique(y).size < 2:
            self.constant = float(y.mean()) if len(y) else 0.5
            return
        self.levels = {c: sorted(rows[c].astype(str).unique()) for c in ("competitor", "category")}
        x = self._frame(rows)
        params = {**LGB_PARAMS, "seed": self.seed}
        categorical = ["competitor", "category"]
        targets = np.sort(rows["target"].unique())
        n_valid = round(VALIDATION_SHARE * len(targets))
        valid = rows["target"].to_numpy() >= targets[-n_valid] if n_valid >= 2 else None
        self.rounds = ROUNDS_WITHOUT_VALIDATION
        if valid is not None and np.unique(y[~valid]).size == 2:
            first = lgb.train(
                params,
                lgb.Dataset(x[~valid], y[~valid], categorical_feature=categorical),
                num_boost_round=MAX_ROUNDS,
                valid_sets=[lgb.Dataset(x[valid], y[valid], categorical_feature=categorical)],
                callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
            )
            self.rounds = max(int(first.best_iteration), 1)
        self.booster = lgb.train(
            params, lgb.Dataset(x, y, categorical_feature=categorical), num_boost_round=self.rounds
        )

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        if self.booster is None:
            return np.full(len(rows), self.constant if self.constant is not None else 0.5)
        return np.clip(self.booster.predict(self._frame(rows)), 0.0, 1.0)


def make_model(model_id: ClassifierId, seed: int = 0) -> ProbabilityModel:
    models: dict[ClassifierId, type] = {
        "base_rate": BaseRateModel,
        "last_year": LastYearModel,
        "logistic": LogisticModel,
    }
    if model_id == "lightgbm":
        return LightGbmModel(seed)
    return models[model_id]()


class DepthModel:
    """Expected discount depth given a discount (ridge on the logistic design), clipped to
    [threshold, 0.95]. With too few discount weeks it falls back to each cell's mean depth."""

    MIN_ROWS = 30

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self.design = LinearDesign()
        self.pipeline: Pipeline | None = None
        self.cell_mean = pd.Series(dtype=float)
        self.overall: float | None = None

    def fit(self, rows: pd.DataFrame) -> None:
        positive = rows.loc[(rows["y"] == 1.0) & rows["target_depth"].notna()]
        if positive.empty:
            return
        self.cell_mean = positive["target_depth"].groupby(_cell(positive).to_numpy()).mean()
        self.overall = float(positive["target_depth"].mean())
        if len(positive) >= self.MIN_ROWS:
            self.design.fit(positive)
            self.pipeline = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            self.pipeline.fit(self.design.transform(positive), positive["target_depth"].to_numpy())

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        if self.overall is None:
            return np.full(len(rows), np.nan)
        if self.pipeline is None:
            raw = _cell(rows).map(self.cell_mean).fillna(self.overall).to_numpy(dtype=float)
        else:
            raw = self.pipeline.predict(self.design.transform(rows))
        return np.clip(raw, self.threshold, 0.95)

    def predict_cell_mean(self, rows: pd.DataFrame) -> np.ndarray:
        """The baseline the depth model is compared with: each cell's mean depth."""
        if self.overall is None:
            return np.full(len(rows), np.nan)
        return _cell(rows).map(self.cell_mean).fillna(self.overall).to_numpy(dtype=float)
