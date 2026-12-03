"""Shared pytest fixtures.

Registers the ``market_data`` marker and provides a session-scoped fixture
that loads a small, cached slice of real NASDAQ data through
``data/data_loader.py`` for tests that need real market data. The fixture is
skipped automatically when ``DATALOADER_API_KEY`` / ``MASSIVE_API_KEY`` are
absent from the environment.
"""
from __future__ import annotations

import os

import numpy as np
import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "market_data: test requires a live QuantX Dataloader / Massive API call"
    )


@pytest.fixture(scope="session")
def synthetic_returns() -> np.ndarray:
    """Synthetic daily log-returns (T=300, n=12) with two latent regimes, used
    by unit tests of the ICC/TMFG/portfolio components so they do not depend
    on market data."""
    rng = np.random.default_rng(42)
    n, t = 12, 300
    regime = (np.arange(t) // 30) % 2  # alternating 30-day blocks, two states
    cov_a = 0.0001 * (np.eye(n) + 0.3 * np.ones((n, n)))
    cov_b = 0.0003 * (np.eye(n) + 0.6 * np.ones((n, n)))
    mu_a, mu_b = np.full(n, 0.0008), np.full(n, -0.0004)
    out = np.zeros((t, n))
    for i in range(t):
        if regime[i] == 0:
            out[i] = rng.multivariate_normal(mu_a, cov_a)
        else:
            out[i] = rng.multivariate_normal(mu_b, cov_b)
    return out


@pytest.fixture(scope="session")
def market_slice(request: pytest.FixtureRequest):
    """A reduced real-data slice: 8 NASDAQ tickers, 2011-2012, through the
    shared Dataloader loader. Cached across test runs via pytest's cache dir
    so repeated test sessions do not re-download it."""
    if not os.environ.get("DATALOADER_API_KEY") or not os.environ.get("MASSIVE_API_KEY"):
        pytest.skip("DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    from data.data_loader import load_ohlcv, log_returns

    tickers = ["AAPL", "MSFT", "AMZN", "GOOGL", "INTC", "CSCO", "ADBE", "NVDA"]
    bars, meta = load_ohlcv(tickers, "2011-01-01", "2012-06-01")
    returns = log_returns(bars)
    return returns, meta
