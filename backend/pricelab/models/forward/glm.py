"""M1 and M2: the negative-binomial GLM with product fixed effects, uncensored and censored.

    log E[demand_it] = α_i + x_it' β,   demand_it ~ NB2(mean, size θ)

M1 treats every observed sale as demand. M2 uses the censored likelihood: on a sold-out day
the observation says only "demand was at least the units sold", so its likelihood is
P(Y >= sales) instead of P(Y = sales) (`likelihood.py`). Both are fitted by Newton's method
with block elimination of the product effects (`engine.py`) and report standard errors
clustered by product.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pricelab.errors import InvalidInput
from pricelab.features.design import FeatureSpec, build_design, learn_feature_spec
from pricelab.models.demand import scenario_from_history
from pricelab.models.forward.engine import (
    FEFit,
    FEProblem,
    add_own_effect_variance,
    cluster_scores,
    clusters_per_column,
    fit_nb_fe,
    information_blocks,
    inverse_information,
    own_effect_variance,
    sandwich,
)
from pricelab.models.forward.fitted import GlmDemandModel
from pricelab.models.forward.terms import is_shown, make_estimate
from pricelab.schema import Dataset, Estimate, ModelId, Notice, SimulationTruth
from pricelab.text import count, verb


@dataclass
class TrainingData:
    """The history in model-ready form, shared by M1-M4."""

    history: pd.DataFrame
    spec: FeatureSpec
    X: np.ndarray
    codes: np.ndarray
    y: np.ndarray
    stockout: np.ndarray
    has_stock: bool
    notices: list[Notice]

    @property
    def n_products(self) -> int:
        return len(self.spec.product_ids)

    @property
    def time_key(self) -> np.ndarray:
        """Row dates as integers, to order each product's rows in time."""
        return self.history["date"].to_numpy(dtype="datetime64[D]").astype(np.int64)


def prepare_training(dataset: Dataset) -> TrainingData:
    """Scenario table of the history -> feature spec and design matrix.

    Rows with a missing or non-positive price or missing units are dropped. Products are kept
    only if they sold at least once on a day that was not sold out: otherwise their demand
    level is not identified (the likelihood keeps improving as α_i -> -inf or +inf).
    """
    history = scenario_from_history(dataset)
    notices: list[Notice] = []
    valid = (
        np.isfinite(history["price"]) & (history["price"] > 0) & np.isfinite(history["units_sold"])
    )
    valid &= history["units_sold"] >= 0
    if (~valid).any():
        n_bad = int((~valid).sum())
        notices.append(
            Notice(
                level="warning",
                code="rows_dropped",
                message=f"{count(n_bad, 'row')} with a missing or invalid price or sales "
                f"{verb(n_bad, 'was')} left out.",
            )
        )
    history = history.loc[valid].reset_index(drop=True)
    history["original_price"] = history["original_price"].where(
        history["original_price"] > 0, history["price"]
    )
    informative = history.loc[~history["stockout"] & (history["units_sold"] > 0), "product_id"]
    keep = history["product_id"].isin(set(informative))
    dropped = history.loc[~keep, "product_id"].nunique()
    if dropped:
        its, they_are = ("its", "it is") if dropped == 1 else ("their", "they are")
        notices.append(
            Notice(
                level="warning",
                code="products_without_sales",
                message=f"{count(dropped, 'product')} never sold on a day with stock left, so "
                f"{its} demand cannot be estimated; {they_are} left out of the models.",
            )
        )
    history = history.loc[keep].reset_index(drop=True)
    if history.empty:
        raise InvalidInput("No product has sales to learn from.")
    spec, feature_notices = learn_feature_spec(
        history, dataset.products, dataset.calendar, dataset.frequency
    )
    design = build_design(history, spec)
    has_stock = bool(history["stock_on_hand"].notna().any() or history["stockout"].any())
    return TrainingData(
        history=history,
        spec=spec,
        X=design.X,
        codes=design.product_codes,
        y=history["units_sold"].to_numpy(dtype=float),
        stockout=history["stockout"].to_numpy(dtype=bool),
        has_stock=has_stock,
        notices=notices + feature_notices,
    )


@dataclass
class GlmFit:
    """A fitted M1/M2/M4 likelihood with its cluster-robust covariance."""

    model_id: ModelId
    data: TrainingData
    problem: FEProblem
    beta_names: list[str]
    fit: FEFit
    cov: np.ndarray
    """Covariance of (α, β, log θ), shape (G + k + 1)²."""
    df: np.ndarray
    """t degrees of freedom per β: products informing the term - 1."""
    cf_residuals: np.ndarray | None = None

    @property
    def n_obs(self) -> int:
        """Rows that carry information (a sold-out day with zero stock carries none)."""
        return int(np.sum(~(self.problem.censored & (self.problem.y == 0))))

    @property
    def n_params(self) -> int:
        return len(self.fit.params)

    @property
    def aic(self) -> float:
        return 2.0 * self.n_params - 2.0 * self.fit.loglik

    def std_errors(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.cov), 0.0, None))

    def beta_index(self, term: str) -> int:
        return self.data.n_products + self.beta_names.index(term)

    def estimates(self, truth: SimulationTruth | None) -> list[Estimate]:
        """Estimates of the reported terms, plus log θ."""
        se = self.std_errors()
        g = self.data.n_products
        rows = [
            make_estimate(term, self.fit.beta[j], se[g + j], self.df[j], truth)
            for j, term in enumerate(self.beta_names)
            if is_shown(term)
        ]
        rows.append(make_estimate("log_theta", self.fit.log_theta, se[-1], g - 1, truth))
        return rows

    def demand_model(self) -> GlmDemandModel:
        k = len(self.fit.params) - 1  # everything but log θ
        return GlmDemandModel(
            model_id=self.model_id,
            spec=self.data.spec,
            beta_names=list(self.beta_names),
            params=self.fit.params[:k].copy(),
            cov=self.cov[:k, :k].copy(),
            dispersion=float(np.exp(self.fit.log_theta)),
            cf_residuals=self.cf_residuals,
        )


def fit_glm(
    data: TrainingData,
    *,
    model_id: ModelId,
    censored: bool,
    extra: tuple[str, np.ndarray] | None = None,
    start: GlmFit | None = None,
    on_iteration: Callable[[int], None] | None = None,
) -> GlmFit:
    """Fit the NB2 GLM with product effects; `censored=True` gives M2's likelihood.

    `extra` appends one more regressor (M4's control function). `start` warm-starts from an
    earlier fit (the shared coefficients; an extra one starts at 0).
    """
    names = list(data.spec.terms)
    X = data.X
    if extra is not None:
        names.append(extra[0])
        X = np.column_stack([X, extra[1]])
    problem = FEProblem(
        y=data.y,
        X=X,
        codes=data.codes,
        n_groups=data.n_products,
        censored=data.stockout if censored else np.zeros(len(data.y), dtype=bool),
    )
    alpha0 = beta0 = None
    log_theta0 = 0.0
    if start is not None:
        alpha0 = start.fit.alpha
        beta0 = np.zeros(len(names))
        beta0[: len(start.fit.beta)] = start.fit.beta[: len(names)]
        log_theta0 = start.fit.log_theta
    fit = fit_nb_fe(
        problem,
        alpha0=alpha0,
        beta0=beta0,
        log_theta0=log_theta0,
        on_iteration=on_iteration,
    )
    if not fit.converged:
        raise RuntimeError(
            f"{model_id} did not converge after {count(fit.n_iter, 'Newton iteration')}."
        )
    blocks = information_blocks(problem, fit.terms)
    cov = sandwich(inverse_information(blocks), cluster_scores(problem, fit.terms))
    cov = add_own_effect_variance(cov, own_effect_variance(problem, fit.terms, data.time_key))
    df = np.maximum(clusters_per_column(problem) - 1, 1).astype(float)
    return GlmFit(model_id, data, problem, names, fit, cov, df)
