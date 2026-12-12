"""Fitted demand models: the objects `fit_drivers` returns in `DriversFit.models`.

Both classes satisfy `pricelab.models.demand.DemandModel` (a runtime-checkable protocol), are
plain dataclasses of numpy arrays (picklable with joblib) and predict from a *scenario table*
(`models.demand.SCENARIO_COLUMNS`), never from the training design matrix.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from pricelab.errors import InvalidInput
from pricelab.features.design import FeatureSpec, build_design, product_codes
from pricelab.schema import ModelId
from pricelab.text import count, number


def draw_normal(mean: np.ndarray, cov: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """n draws from N(mean, cov), shape (n, k). Uses the eigendecomposition, so a covariance
    that is only positive *semi*-definite (rounding) still works."""
    return rng.multivariate_normal(mean, cov, size=n, method="eigh")


@dataclass
class GlmDemandModel:
    """A fitted log-link demand model with product fixed effects (M1, M2, M3 and M4).

    Expected demand for scenario row r (product i):

        μ_r = exp(α_i + x_r' β) · c(λ)

    where x_r is built from the scenario by `features.build_design` with the stored
    `FeatureSpec` (so any price, competitor price, stock level, event set or future date can be
    predicted), and c(λ) = 1 except for M4, whose control-function term is integrated out:
    c(λ) = mean_k exp(λ v_k) over the first-stage residuals v_k seen in training (the *average
    structural function*: demand when the price is *set*, averaged over the demand shocks,
    rather than conditional on the shock that happened to come with an observed price).

    `params` = (α for each product in `spec.product_ids`, then β in `beta_names` order);
    `param_names` = ("fe:<product_id>", ..., *beta_names). `cov` is their cluster-robust
    covariance (for M4 also corrected for the estimated first stage). `dispersion` is the
    negative-binomial size θ.
    """

    model_id: ModelId
    spec: FeatureSpec
    beta_names: list[str]
    params: np.ndarray
    cov: np.ndarray
    dispersion: float | None
    cf_residuals: np.ndarray | None = None
    """M4 only: a sample of first-stage residuals for the average structural function."""
    param_names: list[str] = field(init=False)

    def __post_init__(self) -> None:
        self.param_names = [f"fe:{p}" for p in self.spec.product_ids] + list(self.beta_names)

    @property
    def n_products(self) -> int:
        return len(self.spec.product_ids)

    def _split(self, params: np.ndarray | None) -> tuple[np.ndarray, bool]:
        values = self.params if params is None else np.asarray(params, dtype=float)
        if values.shape[-1] != len(self.params):
            raise InvalidInput(
                f"Expected {count(len(self.params), 'parameter')}, got {number(values.shape[-1])}."
            )
        return np.atleast_2d(values), values.ndim == 1

    def predict_mean(self, scenario: pd.DataFrame, params: np.ndarray | None = None) -> np.ndarray:
        """Expected demand (before the stock cap) per scenario row; (n,) or (draws, n)."""
        draws, single = self._split(params)
        design = build_design(scenario, self.spec)
        g, k = self.n_products, design.X.shape[1]
        alpha = draws[:, :g][:, design.product_codes]
        beta = draws[:, g : g + k]
        eta = alpha + beta @ design.X.T
        if self.cf_residuals is not None:
            lam = draws[:, self.param_names.index("control_function")]
            log_c = logsumexp(lam[:, None] * self.cf_residuals[None, :], axis=1) - np.log(
                len(self.cf_residuals)
            )
            eta = eta + log_c[:, None]
        mean = np.exp(eta)
        return mean[0] if single else mean

    def elasticity(self, product_id: str, params: np.ndarray | None = None) -> np.ndarray:
        """The own-price elasticity of the product's category (scalar array, or per draw)."""
        draws, single = self._split(params)
        code = product_codes(self.spec, [product_id])[0]
        category = self.spec.categories[int(self.spec.category_index[code])]
        term = f"elasticity:{category}"
        if term not in self.param_names:
            raise InvalidInput(f"The model has no own-price elasticity for category {category}.")
        values = draws[:, self.param_names.index(term)]
        return np.asarray(values[0]) if single else values

    def draw_params(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Parametric-bootstrap draws from N(params, cov), shape (n, k)."""
        return draw_normal(self.params, self.cov, n, rng)


@dataclass
class NaiveDemandModel:
    """M0: OLS of log(1 + sales) on log price, pooled over all products.

    log(1 + y) = a + b log p + e. Expected demand is retransformed with Duan's smearing factor
    s = mean(exp(residuals)):  E[y] = s · exp(a + b log p) - 1 (floored at 0). It ignores
    products, seasons, events, competitors and stock, so it is the trap, not a usable model;
    it satisfies the interface so every model can be compared on the same footing.
    """

    model_id: ModelId
    params: np.ndarray
    cov: np.ndarray
    smearing: float
    dispersion: float | None = None
    param_names: list[str] = field(default_factory=lambda: ["intercept", "elasticity:all"])

    def predict_mean(self, scenario: pd.DataFrame, params: np.ndarray | None = None) -> np.ndarray:
        values = self.params if params is None else np.asarray(params, dtype=float)
        draws = np.atleast_2d(values)
        log_price = np.log(scenario["price"].to_numpy(dtype=float))
        mean = self.smearing * np.exp(draws[:, :1] + draws[:, 1:2] * log_price[None, :]) - 1.0
        mean = np.maximum(mean, 0.0)
        return mean[0] if values.ndim == 1 else mean

    def elasticity(self, product_id: str, params: np.ndarray | None = None) -> np.ndarray:
        values = self.params if params is None else np.asarray(params, dtype=float)
        return np.asarray(values[..., 1])

    def draw_params(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return draw_normal(self.params, self.cov, n, rng)
