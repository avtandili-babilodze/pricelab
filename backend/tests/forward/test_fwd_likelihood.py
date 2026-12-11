"""The NB2 likelihood: analytic derivatives against finite differences, and censoring identities."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from pricelab.models.forward.likelihood import nb_loglik, nb_terms

RNG = np.random.default_rng(0)
ETA = RNG.normal(0.5, 1.2, 400)
LOG_THETA = 0.8
Y = RNG.poisson(np.exp(ETA)).astype(float)
H = 1e-5


@pytest.fixture(params=[False, True], ids=["uncensored", "censored"])
def censored(request: pytest.FixtureRequest) -> np.ndarray:
    return np.full(len(Y), request.param) & (Y > 0) if request.param else np.zeros(len(Y), bool)


def test_eta_derivatives_match_finite_differences(censored: np.ndarray) -> None:
    terms = nb_terms(ETA, Y, censored, LOG_THETA)
    up = nb_terms(ETA + H, Y, censored, LOG_THETA)
    down = nb_terms(ETA - H, Y, censored, LOG_THETA)
    np.testing.assert_allclose(
        terms.d_eta, (up.loglik - down.loglik) / (2 * H), rtol=1e-5, atol=1e-8
    )
    np.testing.assert_allclose(
        terms.d_eta2, (up.d_eta - down.d_eta) / (2 * H), rtol=1e-5, atol=1e-8
    )


def test_log_theta_derivatives_match_finite_differences(censored: np.ndarray) -> None:
    terms = nb_terms(ETA, Y, censored, LOG_THETA)
    up = nb_terms(ETA, Y, censored, LOG_THETA + H)
    down = nb_terms(ETA, Y, censored, LOG_THETA - H)
    np.testing.assert_allclose(terms.d_a, (up.loglik - down.loglik) / (2 * H), rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(terms.d_a2, (up.d_a - down.d_a) / (2 * H), rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(
        terms.d_eta_a, (up.d_eta - down.d_eta) / (2 * H), rtol=1e-4, atol=1e-7
    )


def test_uncensored_loglik_is_the_nb_pmf() -> None:
    theta = np.exp(LOG_THETA)
    mu = np.exp(ETA)
    expected = stats.nbinom.logpmf(Y, theta, theta / (theta + mu))
    np.testing.assert_allclose(nb_loglik(ETA, Y, np.zeros(len(Y), bool), LOG_THETA), expected)


def test_censored_loglik_is_the_tail_of_the_same_distribution() -> None:
    """log P(Y >= c) = log(1 - sum of the pmf below c)."""
    theta = np.exp(LOG_THETA)
    cens = Y > 0
    got = nb_loglik(ETA, Y, cens, LOG_THETA)[cens]
    mu = np.exp(ETA[cens])
    below = [
        stats.nbinom.pmf(np.arange(int(c)), theta, theta / (theta + m)).sum()
        for c, m in zip(Y[cens], mu, strict=True)
    ]
    np.testing.assert_allclose(got, np.log1p(-np.array(below)), rtol=1e-9, atol=1e-12)


def test_censoring_at_zero_carries_no_information() -> None:
    zero = np.zeros(5)
    terms = nb_terms(np.linspace(-1, 2, 5), zero, np.ones(5, bool), LOG_THETA)
    for values in (terms.loglik, terms.d_eta, terms.d_eta2, terms.d_a, terms.d_a2):
        np.testing.assert_array_equal(values, 0.0)


def test_censored_score_is_c_times_pmf_over_tail() -> None:
    theta = np.exp(LOG_THETA)
    c, eta = np.array([3.0]), np.array([1.1])
    p = theta / (theta + np.exp(eta))
    expected = c * stats.nbinom.pmf(c, theta, p) / stats.nbinom.sf(c - 1, theta, p)
    np.testing.assert_allclose(nb_terms(eta, c, np.array([True]), LOG_THETA).d_eta, expected)


def test_far_tail_stays_finite() -> None:
    """Stock far above the expected demand: P(Y >= c) is astronomically small but finite."""
    terms = nb_terms(np.array([-4.0]), np.array([400.0]), np.array([True]), 2.0)
    assert np.isfinite(terms.loglik).all()
    assert terms.loglik[0] < -500
    assert np.isfinite(terms.d_eta).all()


def test_tail_bound_agrees_with_the_exact_tail_where_both_work() -> None:
    """P(Y >= 150) with mean 0.37 is about 1e-190: small, but betainc still resolves it."""
    log_theta, eta, c = 2.0, np.array([-1.0]), np.array([150.0])
    theta, mu = np.exp(log_theta), np.exp(eta)
    x = mu / (theta + mu)
    ratio = x * (c + theta) / (c + 1)
    bound = stats.nbinom.logpmf(c, theta, 1 - x) - np.log1p(-ratio)
    exact = nb_loglik(eta, c, np.array([True]), log_theta)
    assert exact[0] < -400
    np.testing.assert_allclose(bound, exact, rtol=1e-4)
