"""Portfolio weight optimization and performance evaluation (Sec. 3.3).

The paper's optimal portfolio is the global minimum-variance, no-short-sale
portfolio: minimize w' Sigma w subject to sum(w) = 1, 0 <= w_i <= 1. Two
solvers are used, as stated in the experiment implementation notes:
  - SLS: scipy.optimize.minimize(method="SLSQP") on the quadratic objective.
  - CLA: the Critical Line Algorithm (Markowitz), via the pyportfolioopt
    library (PyPortfolioOpt CLA.min_volatility), used here in place of the
    unavailable "portfoliolab" package named in the paper's implementation
    notes, since both implement the same Critical Line Algorithm for the
    minimum-variance frontier (Bailey & Lopez de Prado).
"""
from __future__ import annotations

import numpy as np
from pypfopt.cla import CLA
from scipy.optimize import minimize

from src.config import SLS_WEIGHT_BOUNDS, SLSQP_MAXITER, TRADING_DAYS_PER_YEAR


def naive_weights(n: int) -> np.ndarray:
    """1/n equal-weight benchmark portfolio."""
    return np.full(n, 1.0 / n)


def sls_min_variance_weights(cov: np.ndarray) -> np.ndarray:
    """Minimum-variance weights via scipy SLSQP (paper Sec. 3.3)."""
    n = cov.shape[0]
    w0 = naive_weights(n)

    def objective(w: np.ndarray) -> float:
        return float(w @ cov @ w)

    def objective_grad(w: np.ndarray) -> np.ndarray:
        return 2.0 * cov @ w

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}]
    bounds = [SLS_WEIGHT_BOUNDS] * n
    result = minimize(
        objective, w0, jac=objective_grad, method="SLSQP", bounds=bounds,
        constraints=constraints, options={"maxiter": SLSQP_MAXITER, "ftol": 1e-12},
    )
    w = np.clip(result.x, SLS_WEIGHT_BOUNDS[0], SLS_WEIGHT_BOUNDS[1])
    w = w / w.sum()
    return w


def cla_min_variance_weights(cov: np.ndarray) -> np.ndarray:
    """Minimum-variance weights via the Critical Line Algorithm (PyPortfolioOpt
    CLA), with a dummy expected-returns vector since the min-volatility
    objective does not depend on expected returns."""
    n = cov.shape[0]
    dummy_returns = np.zeros(n)
    try:
        cla = CLA(dummy_returns, cov, weight_bounds=SLS_WEIGHT_BOUNDS)
        cla.min_volatility()
        weights = np.array([cla.weights[0][i] for i in range(n)], dtype=float)
    except Exception:
        # CLA can fail to converge on near-singular / highly sparse
        # covariance matrices; fall back to the SLS solution.
        weights = sls_min_variance_weights(cov)
    weights = np.clip(weights, SLS_WEIGHT_BOUNDS[0], SLS_WEIGHT_BOUNDS[1])
    total = weights.sum()
    if total <= 0:
        return naive_weights(n)
    return weights / total


def portfolio_performance(weights: np.ndarray, test_returns: np.ndarray,
                           trading_days: int = TRADING_DAYS_PER_YEAR) -> dict:
    """Annualized return, volatility, and Sharpe ratio of a fixed-weight
    portfolio applied to ``test_returns`` (T_test x n daily log-returns),
    following the paper's annualization rule: daily mean/std multiplied by
    sqrt(trading_days) (Sharpe) or trading_days (return) resp. sqrt(trading_days)
    (volatility).
    """
    port_daily = test_returns @ weights
    daily_mean = float(np.mean(port_daily))
    daily_std = float(np.std(port_daily, ddof=1)) if len(port_daily) > 1 else 0.0
    ann_return = daily_mean * trading_days
    ann_vol = daily_std * np.sqrt(trading_days)
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0.0
    return {"return": ann_return, "volatility": ann_vol, "sharpe": sharpe}
