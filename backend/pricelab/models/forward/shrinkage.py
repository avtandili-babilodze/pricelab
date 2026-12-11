"""M3: empirical-Bayes shrinkage of the per-category elasticities (a random-effects step).

Input: per-category estimates y_c with standard errors s_c (from M2, or M1 without stock).
Model: y_c | ε_c ~ N(ε_c, s_c²) and ε_c ~ N(μ, τ²): categories differ, but are drawn from a
common distribution.

1. Between-category variance τ² by DerSimonian-Laird (method of moments):
       w_c = 1/s_c²,  ȳ_w = Σ w y / Σ w,  Q = Σ w_c (y_c - ȳ_w)²,
       τ² = max(0, (Q - (C - 1)) / (Σ w - Σ w² / Σ w)).
2. Precision-weighted mean with the random-effects weights w*_c = 1/(s_c² + τ²):
       μ̂ = Σ w* y / Σ w*,   Var(μ̂) = 1 / Σ w*.
3. Posterior mean (shrinkage factor B_c = s_c² / (s_c² + τ²)):
       ε̃_c = (1 - B_c) y_c + B_c μ̂ .
   Noisy categories (large s_c) have large B_c and are pulled further toward μ̂.
4. Posterior variance, with Morris' (1983) allowance for having *estimated* μ and τ²:
       V_c = s_c² (1 - B_c) + B_c² Var(μ̂) + 2 B_c² (y_c - μ̂)² / max(C - 3, 1).
   Without the last two terms the interval would pretend μ and τ² were known and be too narrow.

The shrunk estimate is slightly biased toward μ̂ for an extreme category (by B_c (μ - ε_c)) in
exchange for a smaller error on average: a good trade when categories have little data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Shrinkage:
    raw: np.ndarray
    raw_variance: np.ndarray
    estimate: np.ndarray
    variance: np.ndarray
    tau2: float
    mean: float
    mean_variance: float
    factor: np.ndarray
    """B_c, the share by which each category is pulled toward the mean."""
    linear_map: np.ndarray
    """M with ε̃ = M y for fixed τ² (used to propagate the full covariance)."""


def shrink(estimates: np.ndarray, variances: np.ndarray) -> Shrinkage:
    """DerSimonian-Laird empirical-Bayes shrinkage of estimates with known sampling variances."""
    y = np.asarray(estimates, dtype=float)
    s2 = np.asarray(variances, dtype=float)
    if len(y) < 2:
        raise ValueError("shrinkage needs at least two categories")
    if np.any(s2 <= 0):
        raise ValueError("sampling variances must be positive")
    w = 1.0 / s2
    fixed_mean = float(np.sum(w * y) / np.sum(w))
    q = float(np.sum(w * (y - fixed_mean) ** 2))
    c = len(y)
    denominator = float(np.sum(w) - np.sum(w**2) / np.sum(w))
    tau2 = max(0.0, (q - (c - 1)) / denominator)
    w_star = 1.0 / (s2 + tau2)
    mean = float(np.sum(w_star * y) / np.sum(w_star))
    mean_variance = float(1.0 / np.sum(w_star))
    factor = s2 / (s2 + tau2)
    estimate = (1.0 - factor) * y + factor * mean
    variance = (
        s2 * (1.0 - factor)
        + factor**2 * mean_variance
        + 2.0 * factor**2 * (y - mean) ** 2 / max(c - 3, 1)
    )
    linear_map = np.diag(1.0 - factor) + np.outer(factor, w_star / np.sum(w_star))
    return Shrinkage(
        raw=y,
        raw_variance=s2,
        estimate=estimate,
        variance=variance,
        tau2=tau2,
        mean=mean,
        mean_variance=mean_variance,
        factor=factor,
        linear_map=linear_map,
    )


def shrunk_covariance(cov: np.ndarray, index: np.ndarray, result: Shrinkage) -> np.ndarray:
    """Covariance of the parameter vector after replacing entries `index` by shrunk values.

    J Σ J' with J the identity except for the elasticity block (= M), then each shrunk
    variance is raised to the posterior variance V_c by adding a non-negative diagonal term,
    which keeps the matrix positive semi-definite for the parametric bootstrap.
    """
    jac = np.eye(len(cov))
    jac[np.ix_(index, index)] = result.linear_map
    out = jac @ cov @ jac.T
    extra = np.maximum(result.variance - np.diag(out)[index], 0.0)
    out[index, index] += extra
    return 0.5 * (out + out.T)
