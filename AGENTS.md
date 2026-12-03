# AGENTS.md

Guide for coding agents and contributors working on this repository.

## What this implements

A replication of **"Dynamic Portfolio Optimization with Inverse Covariance
Clustering"** (ICC-PO): Inverse Covariance Clustering (ICC) of daily asset
log-returns into temporal states (Sec. 3.1, Eq. 2-5), TMFG-LoGo sparse
inverse-covariance estimation per state (Sec. 3.2), and minimum-variance
portfolio construction with an SLSQP solver and a Critical Line Algorithm
(CLA) solver, plus a naive 1/n benchmark (Sec. 3.3). The Sec. 4 experiments
re-sample random consecutive train/test windows of NASDAQ/FTSE/HS300 equity
returns and compare off-sample portfolio performance across portfolio
"states" (Full, Sparse, Sparse 0, Sparse 1, Naive).

The shared pipeline (`src/`, `data/`) is implemented and unit-tested. The six
experiment driver scripts (`exp/exp1.py` .. `exp/exp6.py`) that would call
this pipeline to reproduce the paper's Sec. 4 tables and figures were not
completed; see `results/RESULTS.md` ("Not reproduced") for what remains.

## Layout

- `src/config.py` — every experiment parameter as a module-level UPPER_CASE
  variable with a comment on its meaning, unit and source (paper section/
  equation, or "not specified in the paper").
- `src/icc.py` — ICC clustering: Normal gain (Eq. 2), Mahalanobis distance
  (Eq. 3), Student-t gain (Eq. 4), switching-penalized gain and gamma grid
  search (Eq. 5), Sparse 0/Sparse 1 identification.
- `src/sparse_covariance.py` — TMFG-LoGo sparse precision estimation.
- `src/portfolio.py` — SLS (SLSQP) and CLA minimum-variance solvers, naive
  1/n weights, annualized return/volatility/Sharpe performance.
- `src/resampling.py` — random consecutive train/test window sampling and
  random stock-subset sampling (Sec. 4).
- `src/pipeline.py` — one shared train/test resampling -> portfolio
  performance pipeline, used identically by every experiment.
- `src/experiment_runner.py` — runs `n_resamples` resamplings through the
  pipeline and aggregates them into a summary table.
- `data/data_loader.py` — NASDAQ/FTSE/HS300 universe construction and OHLCV
  loading through the QuantX Dataloader REST API
  (`https://quantx-api.limex.pro/apis/dataloader`, `POST /fetch-ohlcvs`),
  with log-return computation.
- `exp/` — experiment entry points, run as `python -m exp.<name>`; not yet
  written (see "What this implements" above).
- `tests/` — unit tests on synthetic fixtures (`tests/test_icc.py`) and a
  market-data fixture (`tests/conftest.py`, `@pytest.mark.market_data`).
- `results/RESULTS.md` — paper comparison, deviations, and what was not
  reproduced.

## Commands

Setup:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY
```

Tests:

```bash
python -m pytest -m "not market_data"   # unit tests, no network access
python -m pytest                        # also runs market-data integration tests
```

Reproduction entry point:

```bash
./reproduce.sh
```

Experiments (once written, each run as a module from the repository root):

```bash
python -m exp.exp1   # Training Duration Sensitivity Analysis
python -m exp.exp2   # Core performance, Student-t ICC gain, NASDAQ top-100
python -m exp.exp3   # Core performance, Normal ICC gain, NASDAQ top-100
python -m exp.exp4   # Off-sample log-likelihood persistence
python -m exp.exp5   # Multi-market robustness, Student-t gain
python -m exp.exp6   # Multi-market robustness, Normal gain
```

## Conventions

- All experiment parameters live only in `src/config.py` as module-level
  UPPER_CASE variables (no classes, no dataclasses, no parameter dicts).
- Market data is loaded only through `data/data_loader.py`; no other module
  calls the QuantX Dataloader or Massive REST APIs directly.
- `DATALOADER_API_KEY` and `MASSIVE_API_KEY` are read from the environment
  (via `.env`, never committed) and used only in requests to those two APIs.
- Unit tests use synthetic fixtures and do not require network access; tests
  marked `@pytest.mark.market_data` require real API keys and are skipped
  otherwise.
- Raw or market-derived time series (prices, returns, equity curves, signals,
  weights) and interactive `.html` plots are never committed; `results/`
  holds only aggregate summary tables (`.csv`/`.json`, never indexed by
  date/bar) and static `.png`/`.pdf` figures.
- After a rerun, the experiment commands overwrite the files in `results/`;
  the numbers and verdicts written in `results/RESULTS.md` must then be
  checked against the newly produced files and updated by hand — they are
  not regenerated automatically.
