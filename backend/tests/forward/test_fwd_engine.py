"""The fixed-effects Newton solver and its cluster-robust covariance, on synthetic NB data."""

from __future__ import annotations

import numpy as np
import pytest
from joblib import Parallel, delayed

from pricelab.models.forward.engine import (
    FEProblem,
    cluster_scores,
    fit_nb_fe,
    information_blocks,
    inverse_information,
    sandwich,
)

BETA = np.array([-2.0, 0.6, 0.25])
THETA = 3.0


def synthetic(seed: int, *, groups: int = 40, days: int = 250, censor: bool = False) -> FEProblem:
    """NB2 counts with product effects; optionally capped by a random stock level."""
    rng = np.random.default_rng(seed)
    n = groups * days
    codes = np.repeat(np.arange(groups), days)
    X = rng.normal(0.0, 0.15, (n, len(BETA)))
    alpha = rng.normal(0.5, 0.8, groups)
    mu = np.exp(alpha[codes] + X @ BETA)
    demand = rng.poisson(mu * rng.gamma(THETA, 1 / THETA, n)).astype(float)
    if not censor:
        return FEProblem(demand, X, codes, groups, np.zeros(n, bool))
    stock = np.maximum(np.floor(np.exp(alpha[codes]) * rng.uniform(0.5, 3.0, n)), 1.0)
    return FEProblem(np.minimum(demand, stock), X, codes, groups, demand >= stock)


def standard_errors(problem: FEProblem, *, robust: bool = True) -> tuple[np.ndarray, np.ndarray]:
    fit = fit_nb_fe(problem)
    blocks = information_blocks(problem, fit.terms)
    inverse = inverse_information(blocks)
    cov = sandwich(inverse, cluster_scores(problem, fit.terms)) if robust else inverse
    g = problem.n_groups
    return fit.beta, np.sqrt(np.diag(cov))[g : g + len(BETA)]


@pytest.mark.parametrize("censor", [False, True], ids=["uncensored", "censored"])
def test_recovers_the_parameters(censor: bool) -> None:
    problem = synthetic(1, censor=censor)
    fit = fit_nb_fe(problem)
    assert fit.converged
    assert fit.n_iter <= 15
    beta, se = standard_errors(problem)
    assert np.all(np.abs(beta - BETA) < 4 * se)
    assert np.exp(fit.log_theta) == pytest.approx(THETA, rel=0.15)


def test_robust_and_model_errors_agree_for_independent_data() -> None:
    problem = synthetic(2)
    _, robust = standard_errors(problem)
    _, model = standard_errors(problem, robust=False)
    np.testing.assert_allclose(robust / model, 1.0, atol=0.2)


def test_inverse_information_matches_dense_inverse() -> None:
    problem = synthetic(3, groups=8, days=60)
    fit = fit_nb_fe(problem)
    blocks = information_blocks(problem, fit.terms)
    dense = np.block([[np.diag(blocks.d), blocks.b], [blocks.b.T, blocks.c]])
    np.testing.assert_allclose(
        inverse_information(blocks), np.linalg.inv(dense), rtol=1e-8, atol=1e-12
    )


def test_gradient_is_zero_at_the_estimate() -> None:
    problem = synthetic(4, censor=True)
    fit = fit_nb_fe(problem)
    blocks = information_blocks(problem, fit.terms)
    assert np.max(np.abs(blocks.g_alpha)) < 1e-4
    assert np.max(np.abs(blocks.g_gamma)) < 1e-3


def _replicate(seed: int, censor: bool) -> tuple[np.ndarray, np.ndarray]:
    return standard_errors(synthetic(seed, groups=30, days=200, censor=censor))


@pytest.mark.slow
@pytest.mark.parametrize("censor", [False, True], ids=["uncensored", "censored"])
def test_intervals_cover_95_percent(censor: bool) -> None:
    """Over 300 synthetic datasets the cluster-robust 95% intervals cover the truth 93-97%."""
    results = Parallel(n_jobs=-1)(delayed(_replicate)(s, censor) for s in range(300))
    beta = np.array([b for b, _ in results])
    se = np.array([s for _, s in results])
    covered = np.abs(beta - BETA) <= 1.96 * se
    assert 0.93 <= covered.mean() <= 0.97
    assert np.all(
        np.abs(beta.mean(axis=0) - BETA) < 3 * beta.std(axis=0) / np.sqrt(len(beta)) + 0.01
    )
