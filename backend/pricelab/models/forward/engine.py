"""Maximum likelihood for the NB2 model with product fixed effects, and cluster-robust errors.

Parameters: θ = (α_1..α_G, β_1..β_k, a): one intercept per product (fixed effects), the
coefficients of the design matrix X, and a = log θ. The linear predictor is

    η_it = α_i + x_it' β (+ offset_it),   μ_it = exp(η_it).

Newton's method with block elimination
--------------------------------------
Each observation touches exactly one α, so the Hessian has an arrowhead shape: a *diagonal*
α-block D (G x G), a dense border B (G x m) and a small dense block C (m x m) for γ = (β, a),
m = k + 1. With N = -H (positive definite near the optimum) the Newton system N δ = g is
solved through the Schur complement

    S = C_N - B_N' D_N⁻¹ B_N,   δ_γ = S⁻¹ (g_γ - B_N' D_N⁻¹ g_α),   δ_α = D_N⁻¹ (g_α - B_N δ_γ),

which costs O(G m² + m³) instead of O((G + m)³). A backtracking line search keeps every step
uphill; if N is not positive definite (possible far from the optimum, because censored terms
are not log-concave everywhere) a ridge is added until it is (Levenberg damping).

Cluster-robust covariance
-------------------------
Daily observations of one product share the persistent demand shock u, so they are not
independent. The sandwich estimator with scores summed per product (cluster) is

    V = N⁻¹ (Σ_g U_g U_g') N⁻¹ · G / (G - 1),   U_g = Σ_{t in product g} ∂l_t/∂θ,

which stays valid under any within-product correlation and under misspecified variance, as
long as products are independent and the mean model is right. G/(G-1) is the usual small-sample
factor (CR1). Confidence intervals use a t distribution with (clusters informing the
parameter - 1) degrees of freedom, because a category's elasticity is informed only by that
category's products and few clusters make the variance estimate itself noisy.

One gap of that estimator: each product effect α_i is its own cluster, and the first-order
condition makes its score sum exactly zero at the estimate, so the sandwich sees no sampling
noise in α_i at all (only the part passed on from β). `own_effect_variance` fills that gap
with a within-product Newey-West (Bartlett) estimate of the score-sum variance, added as
diag(f_i · HAC_i / D_i²) to the α-block. Without it, intervals on demand *levels* covered the
truth for only about 60% of products instead of 95%; elasticities and changes were never
affected.

f_i is a fixed-b correction (Kiefer & Vogelsang 2005, `fixed_b_factor`). The HAC is computed
from residual scores that sum to zero, which biases it down by about the share of the data
inside one kernel window, and it is an estimate itself, which fattens the tails of
(α̂ - α) / se. On the default market (730 days, bandwidth 15) f = 1.063. Measured over 20
simulated markets on the simulator's uncensored demand with the shared terms at their true
values: realised error / se had sd 1.056 (93.7% coverage) with the plain HAC, 1.024 (94.5%)
with f, and 1.019 (94.6%) with the exact variance computed from the true shock process. A
longer or data-driven bandwidth does not help here: the scores are only weakly autocorrelated
(lag-1 correlation about 0.03), so extra lags add mostly demeaning bias.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from pricelab.features.design import group_matrix
from pricelab.models.forward.likelihood import NBTerms, nb_loglik, nb_terms

LOG_THETA_BOUNDS = (-6.0, 12.0)
"""θ between 0.0025 and 160,000: beyond that the NB is degenerate or indistinguishable from
the Poisson, and the likelihood is flat in a."""


@dataclass
class FEProblem:
    """Data of one fit: counts, design, product codes, censoring flags and an optional offset."""

    y: np.ndarray
    X: np.ndarray
    codes: np.ndarray
    n_groups: int
    censored: np.ndarray
    offset: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.P: sp.csr_matrix = group_matrix(self.codes, self.n_groups)

    @property
    def k(self) -> int:
        return self.X.shape[1]

    def eta(self, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
        eta = alpha[self.codes] + self.X @ beta
        return eta if self.offset is None else eta + self.offset


@dataclass
class FEFit:
    alpha: np.ndarray
    beta: np.ndarray
    log_theta: float
    loglik: float
    n_iter: int
    converged: bool
    terms: NBTerms
    """Per-observation derivatives at the estimate (for standard errors)."""

    @property
    def params(self) -> np.ndarray:
        """(α, β, a) as one vector."""
        return np.concatenate([self.alpha, self.beta, [self.log_theta]])


@dataclass(frozen=True)
class Blocks:
    """The negative Hessian N = -H in arrowhead form and the gradient."""

    d: np.ndarray
    """Diagonal of the α-block of N, shape (G,)."""
    b: np.ndarray
    """α-γ border of N, shape (G, m)."""
    c: np.ndarray
    """γ-block of N, shape (m, m)."""
    g_alpha: np.ndarray
    g_gamma: np.ndarray


def information_blocks(problem: FEProblem, terms: NBTerms) -> Blocks:
    """Gradient and negative Hessian of the log-likelihood, in block form."""
    X, P = problem.X, problem.P
    w = -terms.d_eta2
    wx = X * w[:, None]
    c = np.empty((problem.k + 1, problem.k + 1))
    c[: problem.k, : problem.k] = X.T @ wx
    c[: problem.k, problem.k] = c[problem.k, : problem.k] = -(X.T @ terms.d_eta_a)
    c[problem.k, problem.k] = -terms.d_a2.sum()
    b = (
        np.column_stack([P @ wx, -(P @ terms.d_eta_a)])
        if problem.k
        else -(P @ terms.d_eta_a)[:, None]
    )
    return Blocks(
        d=np.asarray(P @ w),
        b=np.asarray(b),
        c=c,
        g_alpha=np.asarray(P @ terms.d_eta),
        g_gamma=np.concatenate([X.T @ terms.d_eta, [terms.d_a.sum()]]),
    )


def newton_step(blocks: Blocks) -> tuple[np.ndarray, np.ndarray]:
    """Solve N δ = g by block elimination, adding a ridge if N is not positive definite."""
    scale = max(
        float(np.max(np.abs(blocks.d), initial=0.0)), float(np.max(np.abs(np.diag(blocks.c))))
    )
    ridge = 0.0
    for _ in range(30):
        d = blocks.d + ridge
        c = blocks.c + ridge * np.eye(len(blocks.c))
        if np.all(d > 0):
            schur = c - blocks.b.T @ (blocks.b / d[:, None])
            try:
                chol = np.linalg.cholesky(schur)
            except np.linalg.LinAlgError:
                chol = None
            if chol is not None:
                rhs = blocks.g_gamma - blocks.b.T @ (blocks.g_alpha / d)
                step_gamma = np.linalg.solve(chol.T, np.linalg.solve(chol, rhs))
                step_alpha = (blocks.g_alpha - blocks.b @ step_gamma) / d
                return step_alpha, step_gamma
        ridge = max(ridge * 10.0, 1e-8 * max(scale, 1.0))
    raise np.linalg.LinAlgError("could not regularise the Hessian")


def fit_nb_fe(
    problem: FEProblem,
    *,
    alpha0: np.ndarray | None = None,
    beta0: np.ndarray | None = None,
    log_theta0: float = 0.0,
    max_iter: int = 200,
    tol: float = 1e-7,
    on_iteration: Callable[[int], None] | None = None,
) -> FEFit:
    """Maximise the (censored) NB2 log-likelihood with product fixed effects by damped Newton.

    Stops when the Newton decrement δ'g (twice the predicted remaining gain) is below `tol`.
    `on_iteration(i)` is called after every iteration (progress reporting and cancellation).
    """
    y, cens = problem.y, problem.censored
    if alpha0 is None:
        means = np.asarray(problem.P @ y) / np.maximum(
            np.bincount(problem.codes, minlength=problem.n_groups), 1
        )
        alpha0 = np.log(means + 0.1)
    alpha = np.asarray(alpha0, dtype=float).copy()
    beta = np.zeros(problem.k) if beta0 is None else np.asarray(beta0, dtype=float).copy()
    a = float(log_theta0)
    eta = problem.eta(alpha, beta)
    current = float(nb_loglik(eta, y, cens, a).sum())
    converged = False
    iteration = 0
    for iteration in range(1, max_iter + 1):
        if on_iteration is not None:
            on_iteration(iteration)
        terms = nb_terms(eta, y, cens, a)
        blocks = information_blocks(problem, terms)
        step_alpha, step_gamma = newton_step(blocks)
        decrement = float(step_alpha @ blocks.g_alpha + step_gamma @ blocks.g_gamma)
        if decrement < tol:
            converged = True
            break
        accepted = False
        size = 1.0
        for _ in range(40):
            new_alpha = alpha + size * step_alpha
            new_beta = beta + size * step_gamma[:-1]
            new_a = float(np.clip(a + size * step_gamma[-1], *LOG_THETA_BOUNDS))
            new_eta = problem.eta(new_alpha, new_beta)
            trial = float(nb_loglik(new_eta, y, cens, new_a).sum())
            if np.isfinite(trial) and trial >= current - 1e-10 * abs(current):
                accepted = True
                break
            size *= 0.5
        if not accepted:
            break
        alpha, beta, a, eta = new_alpha, new_beta, new_a, new_eta
        improvement, current = trial - current, trial
        if improvement < 1e-12 * max(abs(current), 1.0) and decrement < 1e3 * tol:
            converged = True
            break
    terms = nb_terms(eta, y, cens, a)
    return FEFit(alpha, beta, a, current, iteration, converged, terms)


# --------------------------------------------------------------------------- covariance


def inverse_information(blocks: Blocks) -> np.ndarray:
    """N⁻¹ for the arrowhead N, assembled from the Schur complement (full (G+m)² matrix)."""
    d_inv = 1.0 / blocks.d
    bd = blocks.b * d_inv[:, None]  # D⁻¹ B
    schur_inv = np.linalg.inv(blocks.c - blocks.b.T @ bd)
    top_right = -bd @ schur_inv  # -D⁻¹ B S⁻¹
    top_left = np.diag(d_inv) + bd @ schur_inv @ bd.T  # D⁻¹ + D⁻¹ B S⁻¹ B' D⁻¹
    g = len(d_inv)
    out = np.empty((g + len(schur_inv), g + len(schur_inv)))
    out[:g, :g] = top_left
    out[:g, g:] = top_right
    out[g:, :g] = top_right.T
    out[g:, g:] = schur_inv
    return 0.5 * (out + out.T)


def cluster_scores(problem: FEProblem, terms: NBTerms) -> np.ndarray:
    """Per-product sums of the score vector, shape (G, G + m)."""
    P = problem.P
    alpha_part = sp.diags(np.asarray(P @ terms.d_eta)).toarray()
    beta_part = np.asarray(P @ (problem.X * terms.d_eta[:, None]))
    a_part = np.asarray(P @ terms.d_a)[:, None]
    return np.hstack([alpha_part, beta_part, a_part])


def sandwich(inverse_info: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """N⁻¹ (U'U) N⁻¹ · G/(G-1) with U the (clusters x params) score sums."""
    n_clusters = scores.shape[0]
    meat = scores.T @ scores
    cov = inverse_info @ meat @ inverse_info
    cov *= n_clusters / max(n_clusters - 1, 1)
    return 0.5 * (cov + cov.T)


OWN_EFFECT_MAX_LAG = 14
"""Bartlett lags for the within-product score autocorrelation (two weeks of daily data)."""

Z_975 = 1.959963984540054
"""The normal 97.5% quantile: the critical value of a 95% interval."""

KV_BARTLETT = (Z_975, 2.9694, 0.4160, -0.5324)
"""Kiefer & Vogelsang (2005): the fixed-b 97.5% critical value of a t statistic whose variance
is a Bartlett HAC estimate with bandwidth b = M / n, approximated by the cubic
c(b) = 1.96 + 2.9694 b + 0.4160 b² - 0.5324 b³ (c(0) is the normal quantile)."""


def fixed_b_factor(bandwidth: np.ndarray, n_rows: np.ndarray) -> np.ndarray:
    """(c(b) / 1.96)², b = bandwidth / n_rows: the factor that turns a Bartlett HAC variance
    into one whose normal 95% interval has the fixed-b width c(b) · se.

    Why it is needed: the HAC is computed from residual scores that sum to exactly zero, which
    makes it too small by about b (the share of the data inside one kernel window), and it is
    itself an estimate, whose noise makes the t ratio heavier-tailed than a normal. Fixed-b
    asymptotics (b held fixed as n grows) price in both. For 730 daily rows and M = 15 the factor
    is 1.063 (a direct simulation of a mean of 730 white-noise values gives 1.052).
    """
    b = np.clip(np.asarray(bandwidth, dtype=float) / np.maximum(n_rows, 1), 0.0, 1.0)
    a0, a1, a2, a3 = KV_BARTLETT
    critical = a0 + a1 * b + a2 * b**2 + a3 * b**3
    return (critical / Z_975) ** 2


def own_effect_variance(
    problem: FEProblem,
    terms: NBTerms,
    time: np.ndarray,
    *,
    max_lag: int = OWN_EFFECT_MAX_LAG,
) -> np.ndarray:
    """Var(α̂_i) from product i's own data: f_i · HAC_i / D_i², shape (G,).

    HAC_i = γ_0 + 2 Σ_{l=1..L} (1 - l/(L+1)) γ_l, with γ_l the lag-l autocovariance of the
    per-row α-scores ∂l_t/∂η_t of product i, rows taken in `time` order. Bartlett weights keep
    it non-negative; L is capped at the product's row count minus one. f_i is the fixed-b
    factor (`fixed_b_factor`) for bandwidth L + 1 and the product's row count.
    """
    order = np.lexsort((time, problem.codes))
    codes = problem.codes[order]
    score = terms.d_eta[order]
    g = problem.n_groups
    counts = np.bincount(codes, minlength=g)
    lag_cap = np.maximum(np.minimum(max_lag, counts - 1), 0)
    hac = np.bincount(codes, weights=score * score, minlength=g)
    for lag in range(1, max_lag + 1):
        same = codes[lag:] == codes[:-lag]
        products = np.where(same, score[lag:] * score[:-lag], 0.0)
        gamma = np.bincount(codes[lag:], weights=products, minlength=g)
        weight = np.where(lag <= lag_cap, 1.0 - lag / (lag_cap + 1.0), 0.0)
        hac += 2.0 * weight * gamma
    info = np.asarray(problem.P @ -terms.d_eta2)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = fixed_b_factor(lag_cap + 1.0, counts) * np.maximum(hac, 0.0) / info**2
    return np.where(np.isfinite(out), out, 0.0)


def add_own_effect_variance(cov: np.ndarray, own: np.ndarray) -> np.ndarray:
    """Add Var(α̂_i) from the product's own data to the α-diagonal of a full covariance."""
    g = len(own)
    out = cov.copy()
    out[np.arange(g), np.arange(g)] += own
    return out


def clusters_per_column(problem: FEProblem) -> np.ndarray:
    """For each β column, the number of products with a non-zero value in it."""
    nonzero = np.asarray(problem.P @ (problem.X != 0).astype(float)) > 0
    return nonzero.sum(axis=0)
