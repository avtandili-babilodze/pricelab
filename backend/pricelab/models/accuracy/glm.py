"""The GLM in the backtest: fit on the training cut, then forecast sales with intervals.

Fitting is a parameter (`GlmFitter`), so the backtest can be tested with any `DemandModel`.
The default, `fit_glm_with_drivers`, calls the forward-model package exactly as the Drivers page
does, on the truncated dataset.

Forecasting. The model gives expected demand μ_i for each test row from that row's *actual*
inputs (price, competitor prices and stock, events): those are known after the fact, so this is
a *conditional* forecast ("sales given the prices we set"), the question a pricing model must
answer. The truth is sales, so the point forecast is expected sales E[min(D_i, S_i)] and the
intervals are those of min(D_i, S_i) (see `predictive`). Interval coverage uses the
probability-integral-transform weight of `metrics.pit_coverage_weight`, which is exactly
nominal in expectation for a correctly specified count model.

Parameter uncertainty (optional, on by default): the predictive CDF is averaged over d draws
of the coefficients from their estimated (cluster-robust) covariance, which widens the
intervals of products with little data. The point forecast stays the plug-in E[min(D, S)] at
the point estimates, the forecast the model itself would publish.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from pricelab.errors import InvalidInput
from pricelab.models.accuracy.metrics import pit_coverage_weight
from pricelab.models.accuracy.predictive import expected_sales, mixture_sales_cdf
from pricelab.models.demand import DemandModel
from pricelab.progress import ProgressFn
from pricelab.schema import Dataset, DriversConfig, Notice

GlmModelId = Literal["M1", "M2"]

GlmFitter = Callable[[Dataset, GlmModelId, ProgressFn], DemandModel]
"""Fits a GLM on a (training) dataset: `fitter(train_dataset, model_id, progress)`."""

_CELLS_PER_CHUNK = 2_000_000
"""Draws × rows evaluated at once, to bound memory (about 16 MB per float array)."""


def fit_glm_with_drivers(train: Dataset, model_id: GlmModelId, progress: ProgressFn) -> DemandModel:
    """Fit the requested GLM with `models.forward.fit_drivers`; fall back from M2 to M1.

    M2 (stockout-corrected) needs stock data; when it is skipped or fails, M1 is tried, and the
    returned model's `model_id` says which one was used. Raises `InvalidInput` when none fits.

    `fit_drivers` reports a requested model that was skipped or failed in two ways: as a status
    in its result when another requested model fitted, and as `InvalidInput` when none did
    (here, with one model requested, that is the usual way: M2 on data without stock raises).
    Both lead to the fallback.
    """
    from pricelab.models.forward import fit_drivers  # imported late: a heavy sibling package

    candidates: list[GlmModelId] = ["M2", "M1"] if model_id == "M2" else ["M1"]
    reasons = []
    report = monotone_progress(progress)  # a fallback restarts fit_drivers' progress at 0
    for candidate in candidates:
        try:
            fit = fit_drivers(train, DriversConfig(models=[candidate]), progress=report)
        except InvalidInput as error:
            reasons.append(f"{candidate}: {error}")
            continue
        model = fit.models.get(candidate)
        if model is not None:
            return model
        reasons.extend(
            f"{m.model_id}: {m.status_reason or m.status}"
            for m in fit.result.models
            if m.model_id == candidate
        )
    raise InvalidInput(
        "The GLM could not be fitted on the training period (" + "; ".join(reasons) + ")."
    )


def monotone_progress(progress: ProgressFn) -> ProgressFn:
    """A progress callback that never goes backwards: it reports the highest fraction so far."""
    reached = 0.0

    def report(fraction: float, message: str) -> None:
        nonlocal reached
        reached = max(reached, fraction)
        progress(reached, message)

    return report


@dataclass
class GlmForecast:
    """Point forecasts and per-row interval-coverage weights; NaN rows were not predictable."""

    point: np.ndarray
    inside_80: np.ndarray
    inside_95: np.ndarray
    rejected_products: list[str]
    used_parameter_draws: bool


def predict_demand(model: DemandModel, scenario: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Expected demand per row. Products the model rejects (unseen in training) get NaN.

    The whole table is predicted at once; only if the model rejects it is it retried product
    by product, to find which products to leave out.
    """
    try:
        return _checked(model.predict_mean(scenario), len(scenario)), []
    except InvalidInput:
        pass
    mu = np.full(len(scenario), np.nan)
    rejected = []
    for product, rows in scenario.groupby("product_id", sort=True).indices.items():
        try:
            mu[rows] = _checked(model.predict_mean(scenario.iloc[rows]), len(rows))
        except InvalidInput:
            rejected.append(str(product))
    return mu, rejected


def _checked(mu: np.ndarray, n: int) -> np.ndarray:
    values = np.asarray(mu, dtype=float)
    if values.shape != (n,):
        raise ValueError(f"predict_mean returned shape {values.shape}, expected ({n},)")
    return np.where(np.isfinite(values) & (values >= 0), values, np.nan)


def _mixture_weights(
    model: DemandModel,
    scenario: pd.DataFrame,
    actual: np.ndarray,
    stock: np.ndarray,
    draws: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Coverage weights under the parameter-draw mixture, in row chunks to bound memory."""
    n = len(scenario)
    inside_80, inside_95 = np.empty(n), np.empty(n)
    chunk = max(1, _CELLS_PER_CHUNK // len(draws))
    for start in range(0, n, chunk):
        rows = slice(start, min(start + chunk, n))
        mu_draws = np.asarray(model.predict_mean(scenario.iloc[rows], draws), dtype=float)
        if np.isnan(mu_draws).any():
            raise ValueError("parameter draws gave undefined (NaN) predictions")
        # An extreme draw can overflow exp(); a huge finite mean has the same CDF effect.
        mu_draws = np.clip(mu_draws, 0.0, 1e12)
        y = actual[rows]
        below = mixture_sales_cdf(y - 1.0, mu_draws, model.dispersion, stock[rows])
        at = mixture_sales_cdf(y, mu_draws, model.dispersion, stock[rows])
        inside_80[rows] = pit_coverage_weight(below, at, 0.80)
        inside_95[rows] = pit_coverage_weight(below, at, 0.95)
    return inside_80, inside_95


def glm_forecast(
    model: DemandModel,
    scenario: pd.DataFrame,
    actual: np.ndarray,
    *,
    n_draws: int,
    rng: np.random.Generator,
) -> tuple[GlmForecast, list[Notice]]:
    """Expected sales and interval-coverage weights for the test rows of one fold."""
    notices: list[Notice] = []
    theta = model.dispersion
    if theta is not None and not (np.isfinite(theta) and theta > 0):
        raise InvalidInput(f"The GLM's dispersion θ = {theta} is not a positive number.")
    mu, rejected = predict_demand(model, scenario)
    ok = ~np.isnan(mu)
    stock = scenario["stock_on_hand"].to_numpy(dtype=float)
    y = np.asarray(actual, dtype=float)

    point = np.full(len(scenario), np.nan)
    point[ok] = expected_sales(mu[ok], theta, stock[ok])

    inside_80, inside_95 = np.full(len(scenario), np.nan), np.full(len(scenario), np.nan)
    used_draws = False
    if n_draws > 0 and ok.any():
        try:
            draws = np.atleast_2d(model.draw_params(n_draws, rng))
            inside_80[ok], inside_95[ok] = _mixture_weights(
                model, scenario.loc[ok], y[ok], stock[ok], draws
            )
            used_draws = True
        except (ValueError, np.linalg.LinAlgError) as exc:
            notices.append(
                Notice(
                    level="warning",
                    code="glm_parameter_draws_failed",
                    message="Could not draw GLM parameters for the intervals "
                    f"({exc}); the intervals ignore parameter uncertainty.",
                )
            )
    if not used_draws and ok.any():
        plug_in = mu[ok][np.newaxis, :]
        below = mixture_sales_cdf(y[ok] - 1.0, plug_in, theta, stock[ok])
        at = mixture_sales_cdf(y[ok], plug_in, theta, stock[ok])
        inside_80[ok] = pit_coverage_weight(below, at, 0.80)
        inside_95[ok] = pit_coverage_weight(below, at, 0.95)

    forecast = GlmForecast(point, inside_80, inside_95, rejected, used_draws)
    return forecast, notices
