"""Unit tests for src/icc.py (Inverse Covariance Clustering, paper Sec. 3.1)."""
from __future__ import annotations

import numpy as np
import pytest

from src.icc import (
    _average_persistence,
    fit_icc,
    identify_sparse_states,
    mahalanobis_sq,
    normal_gain,
    student_t_gain,
)


def test_mahalanobis_nonnegative(synthetic_returns: np.ndarray) -> None:
    mu = synthetic_returns.mean(axis=0)
    sigma = np.cov(synthetic_returns, rowvar=False)
    sigma_inv = np.linalg.inv(sigma)
    d2 = mahalanobis_sq(synthetic_returns, mu, sigma_inv)
    assert np.all(d2 >= 0)
    # the point at mu itself has zero distance
    zero = mahalanobis_sq(mu[None, :], mu, sigma_inv)
    assert zero[0] == pytest.approx(0.0, abs=1e-10)


def test_gain_is_higher_for_matching_regime() -> None:
    """Held-out days drawn from regime A should get a higher Normal/Student-t
    gain (Eq. 2, Eq. 4) under regime A's (mu, Sigma) than under a regime B's
    (mu, Sigma) whose mean is far away: the quadratic Mahalanobis term (Eq. 3)
    dominates when the covariances share the same scale, so the matching
    distribution gives the smaller distance and hence the higher gain."""
    rng = np.random.default_rng(7)
    n = 5
    cov = 0.0001 * (np.eye(n) + 0.2 * np.ones((n, n)))
    mu_a, mu_b = np.full(n, 0.002), np.full(n, -0.02)
    held_out_a = rng.multivariate_normal(mu_a, cov, size=30)

    gain_own = normal_gain(held_out_a, mu_a, cov)
    gain_other = normal_gain(held_out_a, mu_b, cov)
    assert gain_own.mean() > gain_other.mean()
    gain_own_t = student_t_gain(held_out_a, mu_a, cov)
    gain_other_t = student_t_gain(held_out_a, mu_b, cov)
    assert gain_own_t.mean() > gain_other_t.mean()


def test_average_persistence_single_run() -> None:
    labels = np.array([0, 0, 0, 1, 1, 0, 0])
    # runs: [0,0,0]=3, [1,1]=2, [0,0]=2 -> mean = 7/3
    assert _average_persistence(labels) == pytest.approx(7.0 / 3.0)


def test_fit_icc_recovers_two_regimes(synthetic_returns: np.ndarray) -> None:
    """On data built from two alternating 30-day regimes, ICC clustering
    (Eq. 4-5) tuned toward 30-day persistence should recover a labeling with
    substantial agreement with the true regime sequence (up to label swap)."""
    result = fit_icc(
        synthetic_returns, gain_fn="student_t", n_clusters=2,
        gamma_grid=[0.0, 1.0, 3.0, 5.0, 10.0, 20.0], target_persistence=30.0, seed=0,
    )
    labels = result["labels"]
    assert labels.shape == (synthetic_returns.shape[0],)
    assert set(np.unique(labels)) <= {0, 1}
    true_regime = (np.arange(len(labels)) // 30) % 2
    agree = max(np.mean(labels == true_regime), np.mean(labels == (1 - true_regime)))
    assert agree > 0.55
    assert result["persistence"] > 1.0


def test_identify_sparse_states_uses_tail_window() -> None:
    labels = np.array([1] * 40 + [0] * 20)
    sparse0, sparse1 = identify_sparse_states(labels, prevalence_window=20)
    assert sparse0 == 0
    assert sparse1 == 1


def test_student_t_gain_matches_formula_on_small_case() -> None:
    """Regression check of Eq. 4 against a direct formula evaluation on a toy
    2-asset, 3-day sample with a known covariance."""
    r = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    mu = np.zeros(2)
    sample_cov = np.eye(2)
    nu = 5.0
    gain = student_t_gain(r, mu, sample_cov, nu=nu)
    scale = (1 - 2 / nu) * sample_cov
    scale_inv = np.linalg.inv(scale)
    _, logdet_inv = np.linalg.slogdet(scale_inv)
    d2 = np.einsum("ti,ij,tj->t", r - mu, scale_inv, r - mu)
    expected = 0.5 * logdet_inv - (nu + 2) / 2.0 * np.log(1.0 + d2 / nu)
    np.testing.assert_allclose(gain, expected)
