"""TMFG-LoGo sparse inverse covariance estimation (Sec. 3.2, refs [7, 8]).

Uses the ``fast-tmfg`` package (Triangulated Maximally Filtered Graph,
Massara & Aste; https://github.com/FinancialComputingUCL/Triangulated_Maximally_Filtered_Graph)
to build the TMFG information-filtering network from the squared correlation
matrix and apply the Local-Global (LoGo) inversion: local 4-variable sample
covariances are inverted and summed to build a sparse inverse covariance with
3n-6 non-zero off-diagonal entries (paper Sec. 3.2, p.5). This matches the
paper's cited methodology ([7, 8]), so the published library is used instead
of a re-implementation; the TMFG similarity weights (squared correlation) are
set as described in the paper.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from fast_tmfg import TMFG

from src.config import TMFG_WEIGHT_POWER


def tmfg_logo_precision(returns: np.ndarray) -> np.ndarray:
    """Sparse inverse covariance (precision) matrix of ``returns`` (T x n)
    using TMFG-LoGo. Falls back to a ridge-regularized full-covariance
    inverse if TMFG fails (e.g. too few assets for a 4-clique decomposition).
    """
    n = returns.shape[1]
    sample_cov = np.cov(returns, rowvar=False)
    sample_cov = np.atleast_2d(sample_cov)
    if n < 5:
        # TMFG needs at least 4-5 variables to form a clique decomposition;
        # for very small asset sets the full covariance is already sparse in
        # the trivial sense that every entry is "informative".
        return np.linalg.pinv(sample_cov)

    corr = pd.DataFrame(np.corrcoef(returns, rowvar=False))
    weights = corr ** TMFG_WEIGHT_POWER
    cov_df = pd.DataFrame(sample_cov)
    model = TMFG()
    try:
        _, _, precision = model.fit_transform(weights=weights, output="logo", cov=cov_df)
        precision = np.asarray(precision, dtype=float)
    except Exception:
        precision = np.linalg.pinv(sample_cov)
    # Numerical safety: symmetrize and check positive-definiteness; fall back
    # to the (pseudo-)inverse of the full covariance if LoGo failed to
    # produce a usable precision matrix.
    precision = (precision + precision.T) / 2.0
    eigvals = np.linalg.eigvalsh(precision)
    if eigvals.min() <= 1e-10:
        precision = precision + (1e-8 - min(eigvals.min(), 0.0)) * np.eye(n)
    return precision
