"""M4: the control-function correction for price endogeneity, using supplier cost as instrument.

Problem. If the shop raises prices when demand is unexpectedly strong, log p_it is correlated
with the demand shock u_it, and every regression of sales on price is biased (endogeneity).

Instrument. The supplier cost moves our price (cost pass-through) but does not enter demand,
and its shocks are unrelated to demand shocks. Two steps (Rivers-Vuong / Petrin-Train):

1. First stage, OLS with product effects (within transformation):
       log p_it = π_z log c_it + w_it' π_w + a_i + v_it,
   where w_it are all exogenous regressors of the demand model (everything but the own-price
   terms). The residual v_it is the part of the price not explained by cost and the controls:
   it contains the shop's reaction to u_it.
2. Second stage: M2's censored NB likelihood with v_it added as a regressor ("control
   function"): log μ_it = α_i + x_it' β + λ v_it. Given v, the remaining price variation comes
   from the cost shocks only, so β is no longer biased; λ ≠ 0 is itself evidence of
   endogeneity. A linear control function is exact when E[u | v] is linear in v; with the
   log link, a misspecified control function in v alone still leaves the price coefficient
   nearly unbiased, because v is independent of the instrument.

Standard errors (generated regressor). v depends on the estimated π, and ignoring that makes
the second-stage errors too small. The two steps are stacked as one system of estimating
equations Σ_g [g1_g(π); g2_g(θ, π)] = 0 with Jacobian [[A11, 0], [A21, A22]]. Its sandwich
gives, for the second-stage parameters, the cluster-robust covariance with corrected scores

    s̃_g = g2_g - A21 A11⁻¹ g1_g,   V = A22⁻¹ (Σ_g s̃_g s̃_g') A22⁻¹ · G/(G-1),

with A11 = -W̃'W̃ (W̃ the within-transformed first-stage regressors), g1_g = Σ_t W̃_t v_t and
A21 = ∂g2/∂π' = -λ Σ_t (∂²l/∂η²) x̃_t W̃_t' - e_λ Σ_t (∂l/∂η) W̃_t' (x̃ = all second-stage
regressors, product dummies included). This is the Murphy-Topel correction in its stacked
(GMM) form, clustered by product. The first-stage product effects need no correction: an error
in them shifts v by a per-product constant, which the second-stage product effect absorbs.

Prediction. A what-if sets the price, so demand is the *average structural function*
E_u[μ(p, x, u)], not the conditional mean given the shock that came with a historical price.
With the control function that is exp(α_i + x'β) · E_v[exp(λ v)], estimated by the average of
exp(λ v_k) over a sample of first-stage residuals (`GlmDemandModel.cf_residuals`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from pricelab.features.design import group_means, group_sums
from pricelab.models.forward.engine import (
    add_own_effect_variance,
    cluster_scores,
    information_blocks,
    inverse_information,
    own_effect_variance,
    sandwich,
)
from pricelab.models.forward.glm import GlmFit, TrainingData, fit_glm

CF_SAMPLE_SIZE = 4000
"""First-stage residuals kept for the average structural function."""
MIN_PRODUCTS_WITH_COST_VARIATION = 2
WEAK_INSTRUMENT_F = 10.0
"""Staiger-Stock rule of thumb: a first-stage F below 10 means a weak instrument."""


@dataclass(frozen=True)
class FirstStage:
    coef: np.ndarray
    """π: the instrument's coefficient first, then the controls'."""
    residuals: np.ndarray
    """v_it (within-product residuals)."""
    regressors: np.ndarray
    """W̃, the within-transformed first-stage regressors."""
    gram: np.ndarray
    scores: np.ndarray
    """Per-product sums g1_g = Σ_t W̃_t v_t, shape (products, regressors)."""
    f_stat: float
    """Cluster-robust Wald test of the instrument (F with one restriction)."""
    pass_through: float


def cost_variation_problem(data: TrainingData) -> str | None:
    """Why M4 cannot run on this data, or None if it can."""
    cost = data.history["cost"].to_numpy(dtype=float)
    if not np.isfinite(cost).any():
        return "There is no unit cost in the data, so there is no instrument for the price."
    if not (np.isfinite(cost) & (cost > 0)).all():
        return "The unit cost is missing on some rows; the instrument needs it on every row."
    log_cost = np.log(cost)
    spread = np.sqrt(
        np.maximum(
            group_means(data.codes, log_cost**2, data.n_products)
            - group_means(data.codes, log_cost, data.n_products) ** 2,
            0.0,
        )
    )
    if np.sum(spread > 1e-6) < MIN_PRODUCTS_WITH_COST_VARIATION:
        return (
            "The unit cost never changes within a product, so it cannot act as an instrument "
            "(the product effects absorb it)."
        )
    return None


def first_stage(data: TrainingData) -> FirstStage:
    """OLS of log price on log cost and the exogenous controls, with product effects."""
    exogenous = [j for j, t in enumerate(data.spec.terms) if not t.startswith("elasticity:")]
    log_cost = np.log(data.history["cost"].to_numpy(dtype=float))
    W = np.column_stack([log_cost, data.X[:, exogenous]])
    target = np.log(data.history["price"].to_numpy(dtype=float))
    g = data.n_products
    W_within = W - group_means(data.codes, W, g)[data.codes]
    y_within = target - group_means(data.codes, target, g)[data.codes]
    gram = W_within.T @ W_within
    coef = np.linalg.lstsq(W_within, y_within, rcond=None)[0]
    resid = y_within - W_within @ coef
    scores = group_sums(data.codes, W_within * resid[:, None], g)
    gram_inv = np.linalg.pinv(gram)
    cov = gram_inv @ (scores.T @ scores) @ gram_inv * g / max(g - 1, 1)
    f_stat = float(coef[0] ** 2 / cov[0, 0]) if cov[0, 0] > 0 else float("inf")
    return FirstStage(coef, resid, W_within, gram, scores, f_stat, float(coef[0]))


def fit_control_function(
    data: TrainingData,
    stage1: FirstStage,
    *,
    censored: bool,
    start: GlmFit | None = None,
    on_iteration: Callable[[int], None] | None = None,
) -> GlmFit:
    """Second stage with the control function and the generated-regressor-corrected covariance."""
    result = fit_glm(
        data,
        model_id="M4",
        censored=censored,
        extra=("control_function", stage1.residuals),
        start=start,
        on_iteration=on_iteration,
    )
    problem, terms = result.problem, result.fit.terms
    lam = result.fit.beta[-1]
    W = stage1.regressors
    curvature_w = W * terms.d_eta2[:, None]
    a21_alpha = -lam * np.asarray(problem.P @ curvature_w)
    a21_beta = -lam * (problem.X.T @ curvature_w)
    a21_beta[-1] -= terms.d_eta @ W  # v itself depends on π
    a21_a = -lam * (terms.d_eta_a @ W)
    a21 = np.vstack([a21_alpha, a21_beta, a21_a[None, :]])
    # s̃_g = U_g - A21 A11⁻¹ g1_g with A11 = -W̃'W̃.
    correction = stage1.scores @ np.linalg.pinv(stage1.gram) @ a21.T
    scores = cluster_scores(problem, terms) + correction
    blocks = information_blocks(problem, terms)
    result.cov = add_own_effect_variance(
        sandwich(inverse_information(blocks), scores),
        own_effect_variance(problem, terms, data.time_key),
    )
    pick = np.linspace(0, len(stage1.residuals) - 1, min(CF_SAMPLE_SIZE, len(stage1.residuals)))
    result.cf_residuals = stage1.residuals[np.round(pick).astype(int)].copy()
    return result
