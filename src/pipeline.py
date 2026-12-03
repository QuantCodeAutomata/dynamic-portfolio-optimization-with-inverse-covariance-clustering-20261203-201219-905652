"""Shared ICC-PO pipeline: one train/test resampling -> portfolio metrics.

This module is the single shared implementation of the 'resampling' unit used
by every experiment (Sec. 3, 4): given a training return panel and a test
return panel, it (1) clusters the training period into two ICC states,
(2) builds Full/Sparse/Sparse0/Sparse1 covariance estimates, (3) computes
SLS and CLA minimum-variance weights for each state plus a naive 1/n
benchmark, and (4) evaluates every portfolio on the test period.
"""
from __future__ import annotations

import numpy as np

from src.config import N_CLUSTERS, SPARSE0_PREVALENCE_WINDOW
from src.icc import fit_icc, identify_sparse_states
from src.portfolio import (
    cla_min_variance_weights,
    naive_weights,
    portfolio_performance,
    sls_min_variance_weights,
)
from src.sparse_covariance import tmfg_logo_precision

STATES = ("Full", "Sparse", "Sparse0", "Sparse1")
SOLVERS = ("SLS", "CLA")


def _solve_weights(cov: np.ndarray, solver: str) -> np.ndarray:
    if solver == "SLS":
        return sls_min_variance_weights(cov)
    if solver == "CLA":
        return cla_min_variance_weights(cov)
    raise ValueError(f"Unknown solver {solver!r}")


def run_one_resampling(train_returns: np.ndarray, test_returns: np.ndarray,
                        gain_fn: str = "student_t", seed: int = 0) -> dict:
    """Run the full ICC-PO pipeline on one train/test split.

    Parameters
    ----------
    train_returns : (T_train, n) array of daily log-returns.
    test_returns : (T_test, n) array of daily log-returns.
    gain_fn : "student_t" (Eq. 4) or "normal" (Eq. 2).
    seed : seed controlling ICC random initializations, for reproducibility.

    Returns
    -------
    dict with:
      - "icc": {"gamma", "persistence", "sparse0_label", "sparse1_label"}
      - "performance": {state: {solver: {"return", "volatility", "sharpe"}}}
      - "train_full_precision", "train_sparse0_precision",
        "train_sparse1_precision", "train_full_cov": (used by Experiment 4)
      - "mu": {state: training-set mean vector} (used by Experiment 4)
    """
    n = train_returns.shape[1]

    icc_result = fit_icc(train_returns, gain_fn=gain_fn, n_clusters=N_CLUSTERS, seed=seed)
    labels = icc_result["labels"]
    sparse0_label, sparse1_label = identify_sparse_states(labels, SPARSE0_PREVALENCE_WINDOW)

    full_cov = np.cov(train_returns, rowvar=False)
    full_cov = np.atleast_2d(full_cov)
    full_precision = np.linalg.pinv(full_cov)

    sparse_precision_all = tmfg_logo_precision(train_returns)

    r0 = train_returns[labels == sparse0_label]
    r1 = train_returns[labels == sparse1_label]
    sparse0_precision = tmfg_logo_precision(r0) if len(r0) > 1 else sparse_precision_all
    sparse1_precision = tmfg_logo_precision(r1) if len(r1) > 1 else sparse_precision_all

    cov_by_state = {
        "Full": full_precision,
        "Sparse": sparse_precision_all,
        "Sparse0": sparse0_precision,
        "Sparse1": sparse1_precision,
    }
    mu_by_state = {
        "Full": train_returns.mean(axis=0),
        "Sparse": train_returns.mean(axis=0),
        "Sparse0": r0.mean(axis=0) if len(r0) > 0 else train_returns.mean(axis=0),
        "Sparse1": r1.mean(axis=0) if len(r1) > 0 else train_returns.mean(axis=0),
    }

    performance: dict = {}
    for state in STATES:
        precision = cov_by_state[state]
        # Minimum-variance solvers operate on the covariance (inverse of the
        # precision matrix used for sparsification / Mahalanobis distances).
        cov_for_opt = np.linalg.pinv(precision)
        performance[state] = {}
        for solver in SOLVERS:
            w = _solve_weights(cov_for_opt, solver)
            performance[state][solver] = portfolio_performance(w, test_returns)

    naive_w = naive_weights(n)
    performance["Naive"] = {
        "SLS": portfolio_performance(naive_w, test_returns),
        "CLA": portfolio_performance(naive_w, test_returns),
    }

    return {
        "icc": {
            "gamma": icc_result["gamma"],
            "persistence": icc_result["persistence"],
            "sparse0_label": sparse0_label,
            "sparse1_label": sparse1_label,
        },
        "performance": performance,
        "train_full_precision": full_precision,
        "train_sparse0_precision": sparse0_precision,
        "train_sparse1_precision": sparse1_precision,
        "mu": mu_by_state,
    }


def aggregate_resamplings(results: list[dict], percentiles: tuple[int, int] = (5, 95)) -> dict:
    """Aggregate per-state, per-solver performance metrics over a list of
    ``run_one_resampling`` outputs: mean, std, and percentile pair."""
    states = list(STATES) + ["Naive"]
    metrics = ("return", "volatility", "sharpe")
    out: dict = {}
    for state in states:
        out[state] = {}
        for solver in SOLVERS:
            out[state][solver] = {}
            for metric in metrics:
                values = np.array([r["performance"][state][solver][metric] for r in results])
                out[state][solver][metric] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    f"p{percentiles[0]}": float(np.percentile(values, percentiles[0])),
                    f"p{percentiles[1]}": float(np.percentile(values, percentiles[1])),
                }
    return out
