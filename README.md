# Dynamic Portfolio Optimization with Inverse Covariance Clustering

Replication of selected experiments from **"Dynamic Portfolio Optimization with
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
- `exp/` — one script per experiment (`exp1` .. `exp6`), each calling the
  shared `src/` pipeline.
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

Each experiment can be run at a reduced configuration (default, fits the
replication's available compute time) or at the paper's full configuration
with `--full`:

```bash
python -m exp.exp1            # Training duration sensitivity
python -m exp.exp2            # Core NASDAQ top-100, Student-t ICC gain
python -m exp.exp3            # Core NASDAQ top-100, Normal ICC gain
python -m exp.exp4            # Off-sample log-likelihood persistence
python -m exp.exp5            # Multi-market robustness, Student-t
python -m exp.exp6            # Multi-market robustness, Normal
python -m exp.exp1 --full     # paper's full 100-resampling configuration
```

Or run everything:

```bash
./reproduce.sh
```

See `results/RESULTS.md` for the paper comparison, deviations, and items not
reproduced.
