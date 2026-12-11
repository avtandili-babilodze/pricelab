"""The Monte Carlo scenarios: which simulator settings each one changes, and what theory expects.

Each scenario is built to fool specific methods (PLAN 7.6, read per scenario):

- censoring: many stockouts, price independent of demand shocks. Stockouts hide demand, so the
  models that read sales as demand (M0, M1) are biased; the censored likelihood (M2, its shrunk
  version M3, and M4 which also uses it) is not.
- endogeneity: no stockouts, price reacts to demand shocks. Every model that takes the price as
  given (M0-M3) is biased; only the instrumented M4 is not.
- combined: both problems; only M4 handles both.
"""

from __future__ import annotations

from pricelab.schema import ModelId, ScenarioInfo, SimulationConfig, ValidationScenario

SCENARIO_CODES: dict[ValidationScenario, int] = {"censoring": 0, "endogeneity": 1, "combined": 2}
"""Stable codes for the seeds, so a scenario's markets do not depend on which others run."""

SCENARIOS: dict[ValidationScenario, ScenarioInfo] = {
    "censoring": ScenarioInfo(
        key="censoring",
        label="Stockouts hide demand",
        description="Frequent stockouts; the price does not react to demand shocks.",
        settings={"stockout_level": "high", "price_endogeneity": 0.0},
    ),
    "endogeneity": ScenarioInfo(
        key="endogeneity",
        label="Price reacts to demand",
        description="No stockouts; the shop raises prices when demand is strong and cuts them "
        "when sales are slow.",
        settings={"stockout_level": "none", "price_endogeneity": 1.0},
    ),
    "combined": ScenarioInfo(
        key="combined",
        label="Both problems at once",
        description="Frequent stockouts and a price that reacts to demand shocks.",
        settings={"stockout_level": "high", "price_endogeneity": 1.0},
    ),
}

EXPECTED_UNBIASED: dict[ValidationScenario, frozenset[ModelId]] = {
    "censoring": frozenset({"M2", "M3", "M4"}),
    "endogeneity": frozenset({"M4"}),
    "combined": frozenset({"M4"}),
}


def scenario_config(
    base: SimulationConfig,
    scenario: ValidationScenario,
    *,
    n_products: int,
    n_days: int,
    seed: int,
) -> SimulationConfig:
    """The base market resized, re-seeded and with the scenario's overrides applied."""
    return base.model_copy(
        update={
            **SCENARIOS[scenario].settings,
            "n_products": n_products,
            "n_days": n_days,
            "seed": seed,
        }
    )
