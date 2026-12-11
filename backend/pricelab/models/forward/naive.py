"""M0, the naive model: OLS of log(1 + sales) on log price, pooled over everything.

    log(1 + y_it) = a + b · log p_it + e_it

with heteroskedasticity-robust (HC1) standard errors:
V = (Z'Z)⁻¹ Z' diag(e²) Z (Z'Z)⁻¹ · n / (n - 2), Z = [1, log p].

It is deliberately wrong in every way the PLAN lists: it compares cheap and expensive products
(no product effects), gives discounts the credit for holiday demand (no events or seasons),
reads capped sales as demand (no censoring), and cannot separate a price cut from the weak
demand that caused it (no instrument). The robust errors are honest about noise, not bias, so
its intervals are narrow and wrong.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pricelab.models.forward.fitted import NaiveDemandModel
from pricelab.models.forward.glm import TrainingData
from pricelab.models.forward.terms import make_estimate
from pricelab.schema import Estimate, SimulationTruth


@dataclass
class NaiveFit:
    model: NaiveDemandModel
    n_obs: int

    def estimates(self, truth: SimulationTruth | None) -> list[Estimate]:
        se = float(np.sqrt(self.model.cov[1, 1]))
        return [make_estimate("elasticity:all", self.model.params[1], se, self.n_obs - 2, truth)]


def fit_naive(data: TrainingData) -> NaiveFit:
    log_price = np.log(data.history["price"].to_numpy(dtype=float))
    target = np.log1p(data.y)
    Z = np.column_stack([np.ones(len(target)), log_price])
    zz_inv = np.linalg.inv(Z.T @ Z)
    coef = zz_inv @ (Z.T @ target)
    resid = target - Z @ coef
    n = len(target)
    meat = (Z * resid[:, None] ** 2).T @ Z
    cov = zz_inv @ meat @ zz_inv * n / max(n - 2, 1)
    model = NaiveDemandModel(
        model_id="M0",
        params=coef,
        cov=0.5 * (cov + cov.T),
        smearing=float(np.mean(np.exp(resid))),
    )
    return NaiveFit(model=model, n_obs=n)
