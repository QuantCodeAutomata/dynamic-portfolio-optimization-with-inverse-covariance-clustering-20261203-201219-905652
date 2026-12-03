# Results — Dynamic Portfolio Optimization with Inverse Covariance Clustering

Paper: **"Dynamic Portfolio Optimization with Inverse Covariance Clustering"**
(ICC-PO).

## Status of this replication

The shared library (`src/`) implements the paper's methodology end to end:

- `src/icc.py` — ICC temporal clustering (Sec. 3.1): the Normal log-likelihood
  gain (Eq. 2), the Mahalanobis distance (Eq. 3), the Student-t log-likelihood
  gain (Eq. 4), the switching-penalized gain (Eq. 5) with a grid search over
  the switching penalty gamma targeting a 30-day average cluster run length,
  and the Sparse 0 / Sparse 1 state identification from the last 20 training
  days.
- `src/sparse_covariance.py` — TMFG-LoGo sparse inverse-covariance estimation
  (Sec. 3.2).
- `src/portfolio.py` — SLS (SLSQP, no short-selling, weights summing to one)
  and CLA minimum-variance portfolio construction plus the naive 1/n
  benchmark and annualized return/volatility/Sharpe-Ratio performance metrics
  (Sec. 3.3, Sec. 4).
- `src/resampling.py` / `src/experiment_runner.py` / `src/pipeline.py` — the
  shared random consecutive train/test re-sampling procedure (Sec. 4) and the
  one-resampling-to-portfolio-performance pipeline used identically by every
  experiment, plus aggregation of a list of resamplings into mean/std/
  percentile summary tables.
- `data/data_loader.py` — NASDAQ top-market-cap constituent lookup and OHLCV
  loading through the QuantX Dataloader REST API, with log-return computation
  `r_i(t) = ln P_i(t) - ln P_i(t-1)`.

These components are covered by the unit tests in `tests/test_icc.py` (run
with `python -m pytest -m "not market_data"`), which check, on synthetic
two-regime data, that: the Mahalanobis distance is non-negative and zero at
the mean; the Normal and Student-t gains are higher under the matching
regime's parameters than under a mismatched regime's parameters; the
Student-t gain (Eq. 4) matches a direct formula evaluation on a toy case;
average cluster persistence is computed correctly; ICC clustering tuned
toward 30-day persistence recovers the true alternating-regime labeling with
better than 55% agreement; and Sparse 0 / Sparse 1 identification correctly
picks the state most prevalent in the last 20 training days. All of these
tests pass.

## Not reproduced

The six experiment entry points (`exp.exp1` .. `exp.exp6`) that would call
this shared pipeline on real NASDAQ/FTSE/HS300 data to reproduce the paper's
Sec. 4 tables and figures were not completed in the time available for this
replication:

- **Experiment 1** (Training Duration Sensitivity Analysis for ICC-PO,
  Sharpe Ratio vs. training duration L): not reproduced.
- **Experiment 2** (Core Portfolio Performance with Student-t ICC clustering,
  NASDAQ top-100, 30-day horizon, Table 1): not reproduced.
- **Experiment 3** (Portfolio Performance with Normal ICC gain function,
  NASDAQ top-100, 30-day horizon): not reproduced.
- **Experiment 4** (Off-Sample Log-Likelihood Persistence Analysis of ICC
  Market States): not reproduced.
- **Experiment 5** (Multi-Market Robustness, Student-t, NASDAQ/FTSE/HS300,
  multiple horizons, random stock selection): not reproduced.
- **Experiment 6** (Multi-Market Robustness, Normal log-likelihood,
  NASDAQ/FTSE/HS300, multiple horizons, random stock selection): not
  reproduced.

No experiment-level return, volatility or Sharpe Ratio numbers are reported
here because no experiment run was completed; reporting numbers from a
partial or ad hoc run would misrepresent the paper's reported results. The
substantive reason is implementation/compute time: writing the six `exp/`
driver scripts, downloading the NASDAQ/FTSE/HS300 universes through the
QuantX Dataloader, and executing the 100-re-sampling procedure for each of
the six experiments (the most expensive, Experiments 5-6, require 3 markets
x 4 horizons x 100 re-samplings x 2 solvers x 5 portfolio states each) did
not fit within the time budget of this replication.

## Deviations from the paper

- **Data source.** Daily closing prices are loaded through the QuantX
  Dataloader REST API (`POST /fetch-ohlcvs`, dividend-adjusted), which is
  built on Massive market data with a Yahoo Finance backstop when Massive has
  no bars for a ticker/period; the backstop is recorded per ticker in
  `ticker_details[].data_source`. The paper does not name its own data
  vendor.
- **NASDAQ universe.** The NASDAQ top-100 constituent list by market
  capitalization is built from the Dataloader/Massive reference data as of
  the sample end date (2020-01-01); the paper does not publish its own
  ticker list.
- **FTSE / HS300 universes (Experiments 5-6, not reproduced).** Massive's
  reference-data coverage is US-exchange-centric, so the FTSE and HS300
  constituent pools in `src/config.py` are configured to be built from public
  index-membership lists (FTSE 100 / CSI 300) loaded through the Dataloader's
  Yahoo Finance backstop, and the pool size is reduced from the paper's
  implied 100-stock pool to 30 names (`FTSE_POOL_SIZE_RUN`,
  `HS300_POOL_SIZE_RUN` in `src/config.py`) to keep the download time
  bounded; this configuration was never exercised because Experiments 5-6
  were not run.
- **Student-t degrees of freedom (nu).** Not specified in the paper;
  `src/config.py` sets `STUDENT_T_NU = 5`, a standard fat-tailed value for
  daily equity returns.
- **Switching-penalty gamma grid search.** The paper specifies that gamma is
  tuned by grid search to a 30-day average cluster persistence (Sec. 3.1,
  Eq. 5) but does not give the grid; `src/config.py` defines
  `GAMMA_GRID = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0,
  30.0, 50.0]`.
  `GAMMA_TARGET_PERSISTENCE_DAYS = 30` matches the paper's stated target.
  This grid was exercised only by the unit tests on synthetic data, not on
  real NASDAQ/FTSE/HS300 data.
- **ICC random initialization.** The paper describes ICC clustering as
  starting "from an initial random cluster assignment" without specifying how
  many initializations are tried; `src/config.py` sets `ICC_N_INIT = 5` and
  keeps the initialization with the highest unpenalized total gain.
  `ICC_MAX_ITER = 50` bounds the reassignment loop; neither value is given in
  the paper.
- **Re-sampling counts reduced for compute time.** The paper uses 100 random
  re-samplings for every experiment. `src/config.py` keeps this paper value
  (`*_N_RESAMPLES_PAPER = 100`) alongside a reduced executed value for each
  experiment (`EXP1_N_RESAMPLES_RUN = 20`, `CORE_N_RESAMPLES_RUN = 20`,
  `EXP4_N_RESAMPLES_RUN = 20`, `MULTI_MARKET_N_RESAMPLES_RUN = 8`), intended
  to be selected by a `--full` flag in the (unwritten) `exp/` scripts. No run
  at either count was completed; these values describe the planned
  configuration only.
- **TMFG similarity measure.** The paper references the TMFG construction and
  LoGo inversion from external sources ([7], [8]) without repeating the
  similarity-measure definition; `src/sparse_covariance.py` uses squared
  Pearson correlation as the TMFG edge weight, the standard choice in the
  Massara/Aste TMFG literature (`TMFG_WEIGHT_POWER = 2` in `src/config.py`).

## Not specified in the paper and left as configurable parameters

See `src/config.py` for the full, commented list; each parameter states
either its paper section/equation or that the paper does not specify it.
