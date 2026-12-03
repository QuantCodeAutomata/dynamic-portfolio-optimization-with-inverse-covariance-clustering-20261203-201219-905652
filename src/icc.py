"""Inverse Covariance Clustering (ICC) for market-state temporal clustering.

Implements the ICC-PO methodology of Sec. 3.1: a set of n assets' daily
log-returns is partitioned into K temporal clusters by iteratively assigning
each day to the cluster of largest *penalized* gain, Eq. 5, where the
unpenalized gain is either the multivariate Normal log-likelihood gain
(Eq. 2-3) or the multivariate Student-t log-likelihood gain (Eq. 3-4).

Custom implementation: Context7 was checked for hmmlearn (Gaussian/HMM
clustering) and no library implements this specific penalized point-clustering
assignment rule (Eq. 5) with a Student-t gain and a cluster-persistence-tuned
switching penalty; it is implemented here from the paper's equations.
"""
from __future__ import annotations

import numpy as np

from src.config import (
    GAMMA_GRID,
    GAMMA_TARGET_PERSISTENCE_DAYS,
    ICC_MAX_ITER,
    ICC_N_INIT,
    N_CLUSTERS,
    STUDENT_T_NU,
)


def _safe_inv_and_logdet(sigma: np.ndarray) -> tuple[np.ndarray, float]:
    """Inverse and log-determinant of a covariance matrix, with a small ridge
    added only if the matrix is singular (can happen when a cluster has very
    few observations relative to the number of assets)."""
    n = sigma.shape[0]
    ridge = 0.0
    for _ in range(8):
        try:
            sigma_r = sigma + ridge * np.eye(n)
            inv = np.linalg.inv(sigma_r)
            sign, logdet = np.linalg.slogdet(sigma_r)
            if sign > 0:
                return inv, logdet
        except np.linalg.LinAlgError:
            pass
        ridge = 1e-8 if ridge == 0.0 else ridge * 10
    raise np.linalg.LinAlgError("Covariance matrix could not be inverted/regularized")


def mahalanobis_sq(r: np.ndarray, mu: np.ndarray, sigma_inv: np.ndarray) -> np.ndarray:
    """Mahalanobis distance squared d_{t,k}^2, Eq. 3, for each row of ``r``."""
    diff = r - mu
    return np.einsum("ti,ij,tj->t", diff, sigma_inv, diff)


def normal_gain(r: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Normal log-likelihood gain G_{t,k}^{No}, Eq. 2."""
    n = r.shape[1]
    sigma_inv, _ = _safe_inv_and_logdet(sigma)
    sign, logdet_inv = np.linalg.slogdet(sigma_inv)
    d2 = mahalanobis_sq(r, mu, sigma_inv)
    return 0.5 * logdet_inv - n * d2 / 2.0


def student_t_gain(r: np.ndarray, mu: np.ndarray, sample_cov: np.ndarray,
                    nu: float = STUDENT_T_NU) -> np.ndarray:
    """Student-t log-likelihood gain G_{t,k}^{St}, Eq. 4.

    ``sample_cov`` is the sample covariance of cluster k; the scale matrix is
    (1 - 2/nu) * sample_cov for nu > 2 (paper Sec. 3.1, note under Eq. 4), and
    this scale matrix is used both for the Mahalanobis distance (Eq. 3) and
    for the log-determinant term.
    """
    n = r.shape[1]
    scale = (1.0 - 2.0 / nu) * sample_cov
    scale_inv, _ = _safe_inv_and_logdet(scale)
    sign, logdet_inv = np.linalg.slogdet(scale_inv)
    d2 = mahalanobis_sq(r, mu, scale_inv)
    return 0.5 * logdet_inv - (nu + n) / 2.0 * np.log(1.0 + d2 / nu)


def _cluster_stats(r: np.ndarray, labels: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    mask = labels == k
    cluster_r = r[mask]
    mu = cluster_r.mean(axis=0)
    cov = np.cov(cluster_r, rowvar=False)
    return mu, np.atleast_2d(cov)


def _gain_matrix(r: np.ndarray, labels: np.ndarray, gain_fn: str, n_clusters: int) -> np.ndarray:
    """Unpenalized gain G_{t,k} for every day t and every cluster k, given the
    current label assignment used to estimate each cluster's (mu_k, Sigma_k).
    """
    gains = np.zeros((r.shape[0], n_clusters))
    for k in range(n_clusters):
        mu, cov = _cluster_stats(r, labels, k)
        if gain_fn == "student_t":
            gains[:, k] = student_t_gain(r, mu, cov)
        elif gain_fn == "normal":
            gains[:, k] = normal_gain(r, mu, cov)
        else:
            raise ValueError(f"Unknown gain_fn {gain_fn!r}")
    return gains


def _run_icc(r: np.ndarray, gain_fn: str, gamma: float, n_clusters: int,
             rng: np.random.Generator, max_iter: int = ICC_MAX_ITER) -> np.ndarray:
    """One run of the ICC iterative reassignment (Eq. 5) from a single random
    initial label assignment; returns the converged (or max_iter-truncated)
    label vector."""
    t_len = r.shape[0]
    labels = rng.integers(0, n_clusters, size=t_len)
    # Guarantee every cluster has at least a couple of observations at start.
    for k in range(n_clusters):
        if np.sum(labels == k) < 2:
            idx = rng.choice(t_len, size=2, replace=False)
            labels[idx] = k

    for _ in range(max_iter):
        gains = _gain_matrix(r, labels, gain_fn, n_clusters)
        prev_label = np.roll(labels, 1)
        prev_label[0] = labels[0]
        penalized = gains - gamma * (np.arange(n_clusters)[None, :] != prev_label[:, None])
        new_labels = np.argmax(penalized, axis=1)
        # keep every cluster non-empty to avoid singular covariances
        for k in range(n_clusters):
            if np.sum(new_labels == k) < 2:
                worst = np.argsort(penalized[:, k])[::-1][:2]
                new_labels[worst] = k
        if np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
    return labels


def _average_persistence(labels: np.ndarray) -> float:
    """Average run length (number of consecutive days with the same label)."""
    runs = []
    cur = 1
    for i in range(1, len(labels)):
        if labels[i] == labels[i - 1]:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    return float(np.mean(runs))


def fit_icc(r: np.ndarray, gain_fn: str = "student_t", n_clusters: int = N_CLUSTERS,
            gamma_grid: list[float] | None = None,
            target_persistence: float = GAMMA_TARGET_PERSISTENCE_DAYS,
            n_init: int = ICC_N_INIT, seed: int = 0) -> dict:
    """Fit ICC clustering on a training return matrix ``r`` (T x n).

    Tunes gamma on ``gamma_grid`` (paper Sec. 3.1: "gamma ... estimated in the
    train set through a grid search so that the average cluster persistence
    is of a given length") to match ``target_persistence`` days, then returns
    the best labeling found at that gamma across ``n_init`` random
    initializations (ranked by total unpenalized gain of the final labels).

    Returns a dict with keys: labels, gamma, persistence.
    """
    gamma_grid = gamma_grid if gamma_grid is not None else GAMMA_GRID
    rng = np.random.default_rng(seed)

    best_gamma = gamma_grid[0]
    best_gap = np.inf
    gamma_to_labels = {}
    for gamma in gamma_grid:
        # One representative init per gamma during the grid search keeps the
        # search itself cheap; the winning gamma is then refined with n_init.
        labels = _run_icc(r, gain_fn, gamma, n_clusters, np.random.default_rng(seed))
        persistence = _average_persistence(labels)
        gamma_to_labels[gamma] = labels
        gap = abs(persistence - target_persistence)
        if gap < best_gap:
            best_gap = gap
            best_gamma = gamma

    best_labels = None
    best_score = -np.inf
    for init_idx in range(n_init):
        labels = _run_icc(r, gain_fn, best_gamma, n_clusters, np.random.default_rng(seed + init_idx + 1))
        gains = _gain_matrix(r, labels, gain_fn, n_clusters)
        score = gains[np.arange(len(labels)), labels].sum()
        if score > best_score:
            best_score = score
            best_labels = labels

    return {
        "labels": best_labels,
        "gamma": best_gamma,
        "persistence": _average_persistence(best_labels),
    }


def student_t_gain_from_precision(r: np.ndarray, mu: np.ndarray, precision: np.ndarray,
                                   nu: float = STUDENT_T_NU) -> np.ndarray:
    """Student-t log-likelihood gain G_{t,k}^{St}, Eq. 4, evaluated directly
    from a (possibly sparse, e.g. TMFG-LoGo) precision matrix rather than a
    sample covariance. Used by Experiment 4 (off-sample persistence), where
    the Full/Sparse0/Sparse1 precision matrices are already estimated once
    on the training set and must be applied, unchanged, to every test day.
    """
    n = r.shape[1]
    sign, logdet = np.linalg.slogdet(precision)
    d2 = mahalanobis_sq(r, mu, precision)
    return 0.5 * logdet - (nu + n) / 2.0 * np.log(1.0 + d2 / nu)


def identify_sparse_states(labels: np.ndarray, prevalence_window: int) -> tuple[int, int]:
    """Identify 'Sparse 0' as the cluster label most abundant among the last
    ``prevalence_window`` training days, and 'Sparse 1' as the other (only
    supports N_CLUSTERS == 2, as used throughout the paper's experiments)."""
    tail = labels[-prevalence_window:]
    values, counts = np.unique(tail, return_counts=True)
    sparse0 = int(values[np.argmax(counts)])
    other_labels = [lab for lab in np.unique(labels) if lab != sparse0]
    sparse1 = int(other_labels[0]) if other_labels else sparse0
    return sparse0, sparse1
