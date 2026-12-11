"""M3's empirical-Bayes shrinkage (DerSimonian-Laird) and its covariance."""

from __future__ import annotations

import numpy as np
import pytest

from pricelab.models.forward.shrinkage import shrink, shrunk_covariance


def test_dersimonian_laird_by_hand() -> None:
    y = np.array([-2.0, -1.5, -2.6, -1.8])
    s2 = np.array([0.04, 0.01, 0.09, 0.02])
    w = 1 / s2
    mean_fixed = np.sum(w * y) / np.sum(w)
    q = np.sum(w * (y - mean_fixed) ** 2)
    tau2 = (q - 3) / (np.sum(w) - np.sum(w**2) / np.sum(w))
    result = shrink(y, s2)
    assert result.tau2 == pytest.approx(tau2)
    w_star = 1 / (s2 + tau2)
    assert result.mean == pytest.approx(np.sum(w_star * y) / np.sum(w_star))
    b = s2 / (s2 + tau2)
    np.testing.assert_allclose(result.estimate, (1 - b) * y + b * result.mean)
    np.testing.assert_allclose(result.linear_map @ y, result.estimate)


def test_noisier_categories_are_pulled_further() -> None:
    result = shrink(np.array([-2.0, -1.0, -3.0]), np.array([0.01, 0.2, 0.01]))
    assert result.factor[1] > 5 * result.factor[0]
    moved = np.abs(result.estimate - result.raw)
    assert moved[1] > moved[0]


def test_identical_categories_pool_completely() -> None:
    result = shrink(np.array([-2.0, -2.0, -2.0, -2.0]), np.array([0.01, 0.02, 0.03, 0.04]))
    assert result.tau2 == 0.0
    np.testing.assert_allclose(result.factor, 1.0)
    np.testing.assert_allclose(result.estimate, -2.0)


def test_posterior_variance_accounts_for_estimated_mean_and_spread() -> None:
    y = np.array([-2.2, -1.6, -1.8, -1.5, -2.8, -2.4])
    s2 = np.full(6, 0.04)
    result = shrink(y, s2)
    naive = s2 * (1 - result.factor)  # as if μ and τ² were known
    assert np.all(result.variance > naive)
    # Narrower than the raw intervals on average; an extreme category can be slightly wider,
    # because it is the one most affected by not knowing τ².
    assert np.mean(result.variance) < np.mean(s2)
    assert np.argmax(result.variance) == np.argmax(np.abs(y - result.mean))


def test_shrunk_covariance_is_psd_with_posterior_variances() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(size=(8, 8))
    cov = a @ a.T / 8 + np.eye(8) * 0.01
    index = np.array([2, 3, 4, 5])
    result = shrink(np.array([-2.0, -1.2, -2.5, -1.9]), np.diag(cov)[index])
    out = shrunk_covariance(cov, index, result)
    assert np.min(np.linalg.eigvalsh(out)) > -1e-12
    np.testing.assert_allclose(
        np.diag(out)[index], np.maximum(result.variance, np.diag(out)[index])
    )
    np.testing.assert_allclose(np.diag(out)[index], result.variance, rtol=1e-9)


def test_shrinkage_lowers_the_total_error() -> None:
    """Stein's lesson: with many noisy categories, pooling beats the raw estimates on average."""
    rng = np.random.default_rng(42)
    raw_error, shrunk_error = 0.0, 0.0
    for _ in range(400):
        truth = rng.normal(-2.0, 0.3, 8)
        s2 = rng.uniform(0.02, 0.3, 8)
        y = truth + rng.normal(0, np.sqrt(s2))
        result = shrink(y, s2)
        raw_error += np.sum((y - truth) ** 2)
        shrunk_error += np.sum((result.estimate - truth) ** 2)
    assert shrunk_error < 0.8 * raw_error


def test_needs_two_categories() -> None:
    with pytest.raises(ValueError, match="two"):
        shrink(np.array([-2.0]), np.array([0.1]))
