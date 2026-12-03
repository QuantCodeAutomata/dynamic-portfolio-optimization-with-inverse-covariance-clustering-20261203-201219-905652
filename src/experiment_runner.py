"""Shared experiment-running utilities (Sec. 4).

Draws random consecutive train/test windows, runs the ICC-PO pipeline
(``src/pipeline.py``) on each, and aggregates performance across
re-samplings. Every experiment script in ``exp/`` calls these functions
instead of re-implementing the re-sampling loop.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.pipeline import run_one_resampling
from src.resampling import draw_random_stock_subset, sample_train_test_window


def run_resamplings(returns: pd.DataFrame, train_len: int, test_len: int,
                     n_resamples: int, gain_fn: str, seed: int = 0,
                     n_stocks: int | None = None) -> list[dict]:
    """Run ``n_resamples`` random consecutive train/test windows through the
    ICC-PO pipeline (Sec. 4: "we randomly select ... a train and test set of
    pre-specified lengths"). If ``n_stocks`` is given, a fresh random stock
    subset of that size is drawn without replacement for every re-sampling
    (Experiments 5-6: "randomly select 100 stocks ... re-chosen for each
    re-sampling"); otherwise every column of ``returns`` is used.
    """
    rng = np.random.default_rng(seed)
    results = []
    values = returns.values
    n_rows = values.shape[0]
    for _ in range(n_resamples):
        if n_stocks is not None:
            cols = draw_random_stock_subset(returns.columns, n_stocks, rng)
            col_idx = [returns.columns.get_loc(c) for c in cols]
            panel = values[:, col_idx]
        else:
            panel = values
        train_sl, test_sl = sample_train_test_window(n_rows, train_len, test_len, rng)
        train, test = panel[train_sl], panel[test_sl]
        seed_i = int(rng.integers(0, 2 ** 31 - 1))
        results.append(run_one_resampling(train, test, gain_fn=gain_fn, seed=seed_i))
    return results


def summary_table(agg: dict) -> pd.DataFrame:
    """Flatten an ``aggregate_resamplings`` dict (state -> solver -> metric ->
    stat -> value) into one tidy row per (state, solver)."""
    rows = []
    for state, by_solver in agg.items():
        for solver, metrics in by_solver.items():
            row = {"state": state, "solver": solver}
            for metric, stats in metrics.items():
                for stat_name, value in stats.items():
                    row[f"{metric}_{stat_name}"] = value
            rows.append(row)
    return pd.DataFrame(rows)
