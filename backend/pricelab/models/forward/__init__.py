"""Forward demand models M0-M4 (PLAN 7.1). Owner: track 1 (science).

- `naive`: M0, OLS of log(1+sales) on log price (the trap).
- `glm`: M1 (negative-binomial GLM with product effects) and M2 (the same, censored).
- `shrinkage`: M3, empirical-Bayes shrinkage of the category elasticities.
- `control_function`: M4, the supplier-cost instrument as a control function.
- `likelihood` / `engine`: the NB2 likelihood and its fixed-effects Newton solver with
  cluster-robust standard errors.
- `fitted`: the fitted-model classes that satisfy `models.demand.DemandModel`.
- `ladder`: `fit_drivers`, which fits the requested models and builds the `DriversResult`.
"""

from __future__ import annotations

from pricelab.models.forward.fitted import GlmDemandModel, NaiveDemandModel
from pricelab.models.forward.ladder import DriversFit, fit_drivers

__all__ = ["DriversFit", "GlmDemandModel", "NaiveDemandModel", "fit_drivers"]
