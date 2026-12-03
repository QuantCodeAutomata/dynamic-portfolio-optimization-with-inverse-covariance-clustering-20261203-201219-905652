"""Random consecutive train/test window sampling shared by every experiment.

Paper Sec. 4: "we randomly select, for a given number of times, a train and
test set of pre-specified lengths from the whole historical sample" -- used
identically across Experiments 1, 2, 3, 4, 5 and 6 with different (L, H)
pairs and, for Experiments 5-6, a randomly drawn stock subset as well.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import TRADING_DAYS_PER_YEAR


def years_to_trading_days(years: float) -> int:
    """Convert a training duration in years to a number of trading days,
    using the paper's 252-trading-day year (Sec. 4)."""
    return max(int(round(years * TRADING_DAYS_PER_YEAR)), 2)


def sample_train_test_window(
    n_rows: int, train_len: int, test_len: int, rng: np.random.Generator
) -> tuple[slice, slice]:
    """Draw one random consecutive (train, test) window from ``n_rows`` rows
    of daily data: train immediately precedes test, both consecutive calendar
    (trading-day) blocks, as in the paper's re-sampling procedure (Sec. 4)."""
    total = train_len + test_len
    if total > n_rows:
        raise ValueError(
            f"train_len+test_len={total} exceeds the {n_rows} available rows"
        )
    start = int(rng.integers(0, n_rows - total + 1))
    train = slice(start, start + train_len)
    test = slice(start + train_len, start + total)
    return train, test


def draw_random_stock_subset(
    columns: pd.Index, n_stocks: int, rng: np.random.Generator
) -> list[str]:
    """Randomly draw ``n_stocks`` tickers from ``columns`` without
    replacement (Experiments 5-6: "randomly select 100 stocks from each
    market's constituents ... re-chosen for each re-sampling")."""
    n_stocks = min(n_stocks, len(columns))
    idx = rng.choice(len(columns), size=n_stocks, replace=False)
    return [columns[i] for i in sorted(idx)]
