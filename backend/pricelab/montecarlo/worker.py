"""One Monte Carlo replication: simulate a market, fit the models, keep the tracked estimates.

This runs in a separate process (joblib), so it takes and returns small picklable objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pricelab.models.forward import fit_drivers
from pricelab.models.forward.terms import true_value
from pricelab.schema import DriversConfig, ModelId, SimulationConfig, ValidationScenario
from pricelab.sim import simulate_market

MAIN_EVENTS = ("black_friday", "pre_new_year")
"""Event lifts tracked in the Monte Carlo (the big ones, which every market contains)."""

Interval = tuple[float, float | None, float | None]
"""(estimate, ci_low, ci_high)."""


@dataclass(frozen=True)
class MarketTask:
    scenario: ValidationScenario
    index: int
    config: SimulationConfig
    models: tuple[ModelId, ...]


@dataclass
class MarketOutcome:
    scenario: ValidationScenario
    index: int
    estimates: dict[ModelId, dict[str, Interval]] = field(default_factory=dict)
    truth: dict[str, float] = field(default_factory=dict)
    failed: list[ModelId] = field(default_factory=list)
    skipped: list[ModelId] = field(default_factory=list)
    error: str | None = None


def tracked_terms(categories: list[str], has_competitors: bool) -> list[str]:
    """Parameters whose bias and coverage the study reports."""
    terms = [f"elasticity:{c}" for c in categories]
    if has_competitors:
        terms += [f"cross:{c}" for c in categories] + ["rho"]
    terms += [f"event:{e}" for e in MAIN_EVENTS] + ["own_low_stock"]
    return terms


def run_market(task: MarketTask) -> MarketOutcome:
    """Simulate one market and fit the requested models. Failures are recorded, not raised."""
    outcome = MarketOutcome(task.scenario, task.index)
    try:
        dataset = simulate_market(task.config, dataset_id=f"mc-{task.scenario}-{task.index}")
        fit = fit_drivers(dataset, DriversConfig(models=list(task.models)))
    except Exception as error:  # a broken market counts as a failure of every model
        outcome.error = f"{type(error).__name__}: {error}"
        outcome.failed = list(task.models)
        return outcome
    truth = dataset.truth
    terms = tracked_terms(
        [c.name for c in task.config.categories], dataset.competitor_prices is not None
    )
    outcome.truth = {
        t: v for t in terms if (v := true_value(t, truth)) is not None and np.isfinite(v)
    }
    for model in fit.result.models:
        if model.status == "failed":
            outcome.failed.append(model.model_id)
            continue
        if model.status == "skipped":
            outcome.skipped.append(model.model_id)
            continue
        by_term = {e.term: (e.estimate, e.ci_low, e.ci_high) for e in model.estimates}
        if "elasticity:all" in by_term:  # M0's pooled elasticity stands for every category
            for c in task.config.categories:
                by_term[f"elasticity:{c.name}"] = by_term["elasticity:all"]
        outcome.estimates[model.model_id] = {t: by_term[t] for t in outcome.truth if t in by_term}
    return outcome
