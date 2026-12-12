"""`fit_drivers`: fit the model ladder M0-M4 and package the results (PLAN 7.1).

Skipping rules (each one becomes a plain-English notice or status reason):

- M2 needs stock information (otherwise it would equal M1);
- M3 needs at least two categories and shrinks M2's elasticities (M1's without stock);
- M4 needs a unit cost that varies within products (the instrument); it adds the control
  function to M2's censored likelihood (to M1's without stock);
- competitor terms need competitor data (see `features.design`).

The primary model (used by What-if and Best price) is M4 if it fitted, else M2, else M1.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

import numpy as np

from pricelab.errors import InvalidInput
from pricelab.models.forward.control_function import (
    WEAK_INSTRUMENT_F,
    cost_variation_problem,
    first_stage,
    fit_control_function,
)
from pricelab.models.forward.glm import GlmFit, TrainingData, fit_glm, prepare_training
from pricelab.models.forward.naive import fit_naive
from pricelab.models.forward.shrinkage import shrink, shrunk_covariance
from pricelab.models.forward.terms import make_estimate
from pricelab.progress import JobCancelled, ProgressFn, noop_progress
from pricelab.schema import (
    ALL_MODELS,
    Dataset,
    DriversConfig,
    DriversResult,
    Estimate,
    ModelFit,
    ModelId,
    Notice,
    SimulationTruth,
)
from pricelab.text import number, percent

MODEL_INFO: dict[ModelId, tuple[str, str]] = {
    "M0": (
        "Naive OLS",
        "OLS of log(1+sales) on log price only, no controls; heteroskedasticity-robust errors.",
    ),
    "M1": (
        "Controlled GLM",
        "Negative-binomial GLM with product fixed effects, seasonality, events, competitor and "
        "stock terms; SEs clustered by product.",
    ),
    "M2": (
        "Stockout-corrected GLM",
        "M1 with a censored likelihood: on sold-out days P(demand ≥ sales) replaces "
        "P(demand = sales).",
    ),
    "M3": (
        "Shrunk per-category",
        "The category elasticities of M2 shrunk toward their precision-weighted mean by "
        "empirical Bayes (DerSimonian-Laird).",
    ),
    "M4": (
        "Instrumented (cost shocks)",
        "M2 plus a control function from a first-stage regression of price on supplier cost; "
        "SEs corrected for the estimated first stage and clustered by product.",
    ),
}

PRIMARY_ORDER: tuple[ModelId, ...] = ("M4", "M2", "M1", "M3", "M0")

_SLICES: dict[ModelId, tuple[float, float]] = {
    "M0": (0.08, 0.1),
    "M1": (0.1, 0.35),
    "M2": (0.35, 0.6),
    "M3": (0.6, 0.62),
    "M4": (0.62, 1.0),
}


@dataclass
class DriversFit:
    """The output of `fit_drivers`: the API result plus the fitted model objects.

    `models` maps each successfully fitted model id to a picklable fitted-model object that
    satisfies `pricelab.models.demand.DemandModel`: `NaiveDemandModel` for M0 and
    `GlmDemandModel` for M1-M4 (see `models.forward.fitted`).
    """

    result: DriversResult
    models: dict[ModelId, Any] = field(default_factory=dict)


@dataclass
class _Ladder:
    """Mutable state while the ladder is being fitted."""

    data: TrainingData
    truth: SimulationTruth | None
    progress: ProgressFn
    fits: dict[ModelId, ModelFit] = field(default_factory=dict)
    models: dict[ModelId, Any] = field(default_factory=dict)
    glms: dict[ModelId, GlmFit] = field(default_factory=dict)
    notices: list[Notice] = field(default_factory=list)

    def iteration_callback(self, model_id: ModelId) -> Callable[[int], None]:
        lo, hi = _SLICES[model_id]

        def report(iteration: int) -> None:
            share = min(iteration / 15.0, 0.95)
            self.progress(
                lo + (hi - lo) * share, f"Fitting {model_id}: Newton iteration {iteration}"
            )

        return report

    def record(
        self,
        model_id: ModelId,
        *,
        estimates: list[Estimate],
        seconds: float,
        n_obs: int,
        n_params: int,
        loglik: float | None,
        aic: float | None,
        model: Any,
    ) -> None:
        name, method = MODEL_INFO[model_id]
        self.fits[model_id] = ModelFit(
            model_id=model_id,
            name=name,
            method=method,
            status="ok",
            n_obs=n_obs,
            n_params=n_params,
            log_likelihood=_finite(loglik),
            aic=_finite(aic),
            fit_seconds=round(seconds, 3),
            estimates=estimates,
        )
        self.models[model_id] = model

    def skip(self, model_id: ModelId, reason: str) -> None:
        name, method = MODEL_INFO[model_id]
        self.fits[model_id] = ModelFit(
            model_id=model_id, name=name, method=method, status="skipped", status_reason=reason
        )
        self.notices.append(
            Notice(
                level="info",
                code=f"{model_id.lower()}_skipped",
                message=f"{model_id} ({name}) was skipped. {reason}",
            )
        )

    def fail(self, model_id: ModelId, error: Exception) -> None:
        name, method = MODEL_INFO[model_id]
        reason = f"The fit failed: {error}"
        self.fits[model_id] = ModelFit(
            model_id=model_id, name=name, method=method, status="failed", status_reason=reason
        )
        self.notices.append(
            Notice(level="warning", code="model_failed", message=f"{model_id} ({name}): {reason}")
        )


def fit_drivers(
    dataset: Dataset, config: DriversConfig, *, progress: ProgressFn = noop_progress
) -> DriversFit:
    """Fit the requested models of the M0-M4 ladder on a dataset.

    Works on any date subset of a dataset (the accuracy backtest fits on a training window).
    Raises `InvalidInput` when there is nothing to fit.
    """
    requested = [m for m in ALL_MODELS if m in config.models]
    progress(0.0, "Preparing features")
    ladder = _Ladder(data=prepare_training(dataset), truth=dataset.truth, progress=progress)
    if dataset.truth is not None:
        ladder.notices.append(
            Notice(
                level="info",
                code="simulated_data",
                message="Simulated data: true values are shown next to the estimates.",
            )
        )
    ladder.notices.extend(ladder.data.notices)
    has_stock = ladder.data.has_stock
    use_m2 = has_stock and ("M2" in requested or "M3" in requested)
    use_m1 = "M1" in requested or ("M3" in requested and not has_stock)

    steps: list[tuple[ModelId, Callable[[], None]]] = []
    if "M0" in requested:
        steps.append(("M0", lambda: _fit_m0(ladder)))
    if use_m1:
        steps.append(("M1", lambda: _fit_m1_m2(ladder, "M1", censored=False)))
    if "M2" in requested and not has_stock:
        ladder.skip("M2", "There is no stock information, so sold-out days cannot be recognised.")
    elif use_m2:
        steps.append(("M2", lambda: _fit_m1_m2(ladder, "M2", censored=True)))
    if "M3" in requested:
        steps.append(("M3", lambda: _fit_m3(ladder)))
    if "M4" in requested:
        steps.append(("M4", lambda: _fit_m4(ladder)))

    for model_id, step in steps:
        progress(_SLICES[model_id][0], f"Fitting {model_id} ({MODEL_INFO[model_id][0]})")
        try:
            step()
        except JobCancelled:
            raise
        except Exception as error:  # a failed model is reported, the others still count
            ladder.fail(model_id, error)

    fitted = [m for m in PRIMARY_ORDER if m in ladder.models]
    if not fitted:
        reasons = "; ".join(f"{m}: {f.status_reason}" for m, f in ladder.fits.items())
        raise InvalidInput(f"No model could be fitted. {reasons}")
    result = DriversResult(
        dataset_id=dataset.id,
        created_at=datetime.now(UTC),
        is_simulated=dataset.truth is not None,
        primary_model_id=fitted[0],
        models=[ladder.fits[m] for m in requested if m in ladder.fits],
        notices=ladder.notices,
    )
    progress(1.0, "Models fitted")
    return DriversFit(
        result=result, models={m: ladder.models[m] for m in requested if m in ladder.models}
    )


# --------------------------------------------------------------------------- the rungs


def _fit_m0(ladder: _Ladder) -> None:
    start = time.perf_counter()
    naive = fit_naive(ladder.data)
    ladder.record(
        "M0",
        estimates=naive.estimates(ladder.truth),
        seconds=time.perf_counter() - start,
        n_obs=naive.n_obs,
        n_params=2,
        loglik=None,
        aic=None,
        model=naive.model,
    )


def _fit_m1_m2(ladder: _Ladder, model_id: ModelId, *, censored: bool) -> None:
    start = time.perf_counter()
    glm = fit_glm(
        ladder.data,
        model_id=model_id,
        censored=censored,
        start=ladder.glms.get("M1"),
        on_iteration=ladder.iteration_callback(model_id),
    )
    ladder.glms[model_id] = glm
    ladder.record(
        model_id,
        estimates=glm.estimates(ladder.truth),
        seconds=time.perf_counter() - start,
        n_obs=glm.n_obs,
        n_params=glm.n_params,
        loglik=glm.fit.loglik,
        aic=glm.aic,
        model=glm.demand_model(),
    )


def _fit_m3(ladder: _Ladder) -> None:
    base = ladder.glms.get("M2") or ladder.glms.get("M1")
    if base is None:
        ladder.skip("M3", "Its base model (M2, or M1 without stock data) did not fit.")
        return
    start = time.perf_counter()
    names = [t for t in base.beta_names if t.startswith("elasticity:")]
    if len(names) < 2:
        ladder.skip("M3", "There is only one product category, so there is nothing to pool.")
        return
    index = np.array([base.beta_index(t) for t in names])
    result = shrink(base.fit.params[index], np.diag(base.cov)[index])
    shrunk = dict(zip(names, result.estimate, strict=True))
    variance = dict(zip(names, result.variance, strict=True))
    df = {t: base.df[base.beta_names.index(t)] for t in names}
    estimates = [
        make_estimate(
            e.term, shrunk[e.term], float(np.sqrt(variance[e.term])), df[e.term], ladder.truth
        )
        if e.term in shrunk
        else e
        for e in base.estimates(ladder.truth)
    ]
    model = base.demand_model()
    params = model.params.copy()
    params[index] = result.estimate
    model = replace(
        model, model_id="M3", params=params, cov=shrunk_covariance(model.cov, index, result)
    )
    low, high = percent(float(result.factor.min())), percent(float(result.factor.max()))
    ladder.notices.append(
        Notice(
            level="info",
            code="shrinkage",
            message=f"M3 pulled each category's elasticity toward the average of "
            f"{number(result.mean, 2)}, by {low if low == high else f'{low} to {high}'} of the "
            f"way (the spread between categories, as a standard deviation, is "
            f"{number(float(np.sqrt(result.tau2)), 2)}).",
        )
    )
    ladder.record(
        "M3",
        estimates=estimates,
        seconds=time.perf_counter() - start,
        n_obs=base.n_obs,
        n_params=base.n_params,
        loglik=base.fit.loglik,
        aic=base.aic,
        model=model,
    )


def _fit_m4(ladder: _Ladder) -> None:
    problem = cost_variation_problem(ladder.data)
    if problem is not None:
        ladder.skip("M4", problem)
        return
    start = time.perf_counter()
    stage1 = first_stage(ladder.data)
    strong = stage1.f_stat >= WEAK_INSTRUMENT_F
    ladder.notices.append(
        Notice(
            level="info" if strong else "warning",
            code="first_stage_f" if strong else "weak_instrument",
            message=f"Instrument check (M4): a 10% rise in supplier cost moves our price by "
            f"{percent(0.1 * stage1.pass_through, 1)}, first-stage F = "
            f"{number(stage1.f_stat, 0)} "
            + (
                "(above 10: a strong instrument)."
                if strong
                else "(below 10: a weak instrument, so M4's estimates are unreliable)."
            ),
        )
    )
    glm = fit_control_function(
        ladder.data,
        stage1,
        censored=ladder.data.has_stock,
        start=ladder.glms.get("M2") or ladder.glms.get("M1"),
        on_iteration=ladder.iteration_callback("M4"),
    )
    ladder.glms["M4"] = glm
    ladder.record(
        "M4",
        estimates=glm.estimates(ladder.truth),
        seconds=time.perf_counter() - start,
        n_obs=glm.n_obs,
        n_params=glm.n_params,
        loglik=glm.fit.loglik,
        aic=glm.aic,
        model=glm.demand_model(),
    )


def _finite(value: float | None) -> float | None:
    return float(value) if value is not None and np.isfinite(value) else None
