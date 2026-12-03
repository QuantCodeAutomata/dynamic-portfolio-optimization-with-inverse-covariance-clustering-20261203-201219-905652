# Dynamic Portfolio Optimization with Inverse Covariance Clustering

Replication of six experiments from **"Dynamic Portfolio Optimization with
Inverse Covariance Clustering"** (ICC-PO).

This repository implements the paper's Inverse Covariance Clustering (ICC)
temporal clustering of daily asset log-returns (Sec. 3.1), TMFG-LoGo sparse
inverse-covariance estimation (Sec. 3.2), and minimum-variance portfolio
construction with SLS (SLSQP) and CLA solvers (Sec. 3.3), and reproduces the
paper's Sec. 4 experiments on random train/test re-samplings of NASDAQ, FTSE
and HS300 equity universes.

## Repository layout

- `src/` — shared library: `config.py` (all parameters), `icc.py` (ICC
  clustering, Normal/Student-t gain functions), `sparse_covariance.py`
  (TMFG-LoGo), `portfolio.py` (SLS/CLA solvers, performance metrics),
  `resampling.py` (random train/test window sampling), `pipeline.py` (one
  shared resampling -> portfolio-performance pipeline used by every
  experiment).
- `data/data_loader.py` — market data loading through the QuantX Dataloader
  REST API (OHLCV bars) and Massive REST (reference universe).
- `exp/` — intended location for one script per experiment (`exp1` .. `exp6`),
  each calling the shared `src/` pipeline; these scripts were not completed
  (see `results/RESULTS.md`, "Not reproduced").
- `tests/` — unit tests (synthetic fixtures) and market-data integration
  tests (`@pytest.mark.market_data`, skipped without API keys).
- `results/` — aggregate metrics tables (`.csv`) and static plots (`.png`)
  produced by the experiment scripts, plus `RESULTS.md` with the paper
  comparison.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY
```

## Tests

```bash
python -m pytest -m "not market_data"   # unit tests, no network access
python -m pytest                        # also runs market-data integration tests
```

## Running the experiments

The shared library (`src/`) implements the full ICC-PO pipeline — ICC
temporal clustering with the Normal and Student-t gain functions, TMFG-LoGo
sparse-precision estimation, SLS and CLA minimum-variance portfolio
construction, random train/test re-sampling, and resampling aggregation —
and is exercised by the unit tests in `tests/`:

```bash
python -m pytest -m "not market_data"
```

The six `exp.exp1` .. `exp.exp6` entry points that would call this shared
pipeline to reproduce Tables/Figures of Sec. 4 of the paper, and the
corresponding `results/RESULTS.md` paper comparison, were not completed
before the replication's time limit; see `results/RESULTS.md` for what was
verified and what remains to be run.
