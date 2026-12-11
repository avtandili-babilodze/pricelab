"""Negative-binomial (NB2) log-likelihood with stockout censoring, and its derivatives.

Model: Y ~ NB(mean μ, size θ), so Var(Y) = μ + μ²/θ, with μ = exp(η) (log link) and the size
parametrised as a = log θ (unconstrained, and a nicer likelihood surface).

Uncensored observation y (the usual NB2 log pmf):

    l = lnΓ(y+θ) - lnΓ(θ) - lnΓ(y+1) + θ log(θ/(θ+μ)) + y log(μ/(θ+μ))
    ∂l/∂η   = θ (y - μ) / (θ + μ)
    ∂²l/∂η² = -θ μ (y + θ) / (θ + μ)²
    ∂l/∂θ   = ψ(y+θ) - ψ(θ) + log(θ/(θ+μ)) + (μ - y)/(θ+μ)
    ∂²l/∂θ² = ψ'(y+θ) - ψ'(θ) + 1/θ - 1/(θ+μ) - (μ - y)/(θ+μ)²
    ∂²l/∂η∂θ = μ (y - μ) / (θ+μ)²

and by the chain rule ∂l/∂a = θ ∂l/∂θ, ∂²l/∂a² = θ ∂l/∂θ + θ² ∂²l/∂θ².

Censored observation (sold out: demand was at least c = units sold = stock):

    l = log P(Y >= c) = log I_x(c, θ),   x = μ / (θ + μ)

with I the regularised incomplete beta function (the NB tail identity). Differentiating
I_x(c, θ) in x gives the Beta(c, θ) density, and dx/dη = x(1 - x), which simplifies to

    ∂l/∂η   = c · P(Y = c) / P(Y >= c)
    ∂²l/∂η² = s · θ (c - μ) / (θ + μ) - s²,   s = ∂l/∂η.

(In the Poisson limit this is the familiar d/dμ P(Y >= c) = P(Y = c - 1).) The derivative of
I_x(c, θ) in its second parameter has no closed form, so the a-derivatives of censored terms
are central finite differences of these exact expressions. An observation censored at c = 0
carries no information (P(Y >= 0) = 1) and contributes nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import special, stats

_A_STEP = 1e-3
"""Step in a = log θ for the finite differences of censored terms (error ~ 1e-7 relative)."""


@dataclass(frozen=True)
class NBTerms:
    """Per-observation log-likelihood and derivatives in η and a = log θ."""

    loglik: np.ndarray
    d_eta: np.ndarray
    d_eta2: np.ndarray
    d_a: np.ndarray
    d_a2: np.ndarray
    d_eta_a: np.ndarray


def nb_loglik(eta: np.ndarray, y: np.ndarray, censored: np.ndarray, log_theta: float) -> np.ndarray:
    """Per-observation log-likelihood only (for line searches)."""
    theta = float(np.exp(log_theta))
    out = np.zeros(len(y))
    free = ~censored
    out[free] = _uncensored_loglik(eta[free], y[free], theta)
    cens = censored & (y > 0)
    out[cens] = _censored_loglik_and_score(eta[cens], y[cens], theta)[0]
    return out


def nb_terms(eta: np.ndarray, y: np.ndarray, censored: np.ndarray, log_theta: float) -> NBTerms:
    """Per-observation log-likelihood and its first and second derivatives."""
    n = len(y)
    fields = {name: np.zeros(n) for name in NBTerms.__dataclass_fields__}
    free = ~censored
    for name, values in _uncensored_terms(eta[free], y[free], log_theta).items():
        fields[name][free] = values
    cens = censored & (y > 0)
    if cens.any():
        for name, values in _censored_terms(eta[cens], y[cens], log_theta).items():
            fields[name][cens] = values
    return NBTerms(**fields)


# --------------------------------------------------------------------------- uncensored


def _uncensored_loglik(eta: np.ndarray, y: np.ndarray, theta: float) -> np.ndarray:
    mu = np.exp(eta)
    # θ log(θ/(θ+μ)) = -θ log1p(μ/θ) and y log(μ/(θ+μ)) = -y log1p(θ/μ): stable for any μ.
    return (
        special.gammaln(y + theta)
        - special.gammaln(theta)
        - special.gammaln(y + 1.0)
        - theta * np.log1p(mu / theta)
        - y * np.log1p(theta / mu)
    )


def _uncensored_terms(eta: np.ndarray, y: np.ndarray, log_theta: float) -> dict[str, np.ndarray]:
    theta = float(np.exp(log_theta))
    mu = np.exp(eta)
    tm = theta + mu
    d_theta = (
        special.digamma(y + theta) - special.digamma(theta) - np.log1p(mu / theta) + (mu - y) / tm
    )
    d_theta2 = (
        special.polygamma(1, y + theta)
        - special.polygamma(1, theta)
        + 1.0 / theta
        - 1.0 / tm
        - (mu - y) / tm**2
    )
    return {
        "loglik": _uncensored_loglik(eta, y, theta),
        "d_eta": theta * (y - mu) / tm,
        "d_eta2": -theta * mu * (y + theta) / tm**2,
        "d_a": theta * d_theta,
        "d_a2": theta * d_theta + theta**2 * d_theta2,
        "d_eta_a": theta * mu * (y - mu) / tm**2,
    }


# --------------------------------------------------------------------------- censored


def _censored_loglik_and_score(
    eta: np.ndarray, c: np.ndarray, theta: float
) -> tuple[np.ndarray, np.ndarray]:
    """log P(Y >= c) and its η-derivative c · P(Y = c) / P(Y >= c), for c >= 1."""
    mu = np.exp(eta)
    x = mu / (theta + mu)
    log_pmf_c = (
        special.gammaln(c + theta)
        - special.gammaln(theta)
        - special.gammaln(c + 1.0)
        - theta * np.log1p(mu / theta)
        - c * np.log1p(theta / mu)
    )
    tail = special.betainc(c, theta, x)
    with np.errstate(divide="ignore"):
        log_tail = np.log(tail)
    tiny = ~(tail > 1e-300)
    if tiny.any():
        # Far in the upper tail (stock far above demand) the tail underflows. There the ratio of
        # consecutive probabilities r = P(c+1)/P(c) = x (c + θ)/(c + 1) is below 1 and falls
        # with c, so P(Y >= c) ≈ P(Y = c) / (1 - r): a geometric-series bound, tight for c >> μ.
        ratio = x[tiny] * (c[tiny] + theta) / (c[tiny] + 1.0)
        log_tail[tiny] = np.where(
            ratio < 1.0,
            log_pmf_c[tiny] - np.log1p(-np.minimum(ratio, 1.0 - 1e-12)),
            stats.nbinom.logsf(c[tiny] - 1, theta, 1.0 - x[tiny]),
        )
    return log_tail, c * np.exp(log_pmf_c - log_tail)


def _censored_terms(eta: np.ndarray, c: np.ndarray, log_theta: float) -> dict[str, np.ndarray]:
    theta = float(np.exp(log_theta))
    mu = np.exp(eta)
    loglik, score = _censored_loglik_and_score(eta, c, theta)
    up_l, up_s = _censored_loglik_and_score(eta, c, float(np.exp(log_theta + _A_STEP)))
    down_l, down_s = _censored_loglik_and_score(eta, c, float(np.exp(log_theta - _A_STEP)))
    return {
        "loglik": loglik,
        "d_eta": score,
        "d_eta2": score * theta * (c - mu) / (theta + mu) - score**2,
        "d_a": (up_l - down_l) / (2.0 * _A_STEP),
        "d_a2": (up_l - 2.0 * loglik + down_l) / _A_STEP**2,
        "d_eta_a": (up_s - down_s) / (2.0 * _A_STEP),
    }
