"""Experiment parameters for the ICC-PO replication.

Every module-level variable below is a single scalar/list parameter with a
comment naming its meaning, unit, and source (a paper section/equation, or
"not specified in the paper" when the paper leaves it open). No classes or
dictionaries are used so that every parameter can be grepped by name.
"""

# ---------------------------------------------------------------------------
# Data window (Sec. 4 "Data" / experiment data_requirements)
# ---------------------------------------------------------------------------
SAMPLE_START = "2010-01-01"  # sample start date, paper Sec. 4
SAMPLE_END = "2020-01-01"  # sample end date, paper Sec. 4
TRADING_DAYS_PER_YEAR = 252  # annualization factor, paper Sec. 4 ("multiply by sqrt(252)")

# ---------------------------------------------------------------------------
# ICC clustering (Sec. 3.1, Eq. 1-5)
# ---------------------------------------------------------------------------
N_CLUSTERS = 2  # number of ICC states, paper Sec. 4 ("assuming two states")
STUDENT_T_NU = 5  # Student-t degrees of freedom; not specified in the paper, chosen as a
# standard fat-tailed value (nu=5) used widely for daily equity returns
ICC_MAX_ITER = 50  # max iterations of the ICC reassignment loop; not specified in the paper
ICC_N_INIT = 5  # number of random initial label assignments tried per gamma; not specified
# in the paper ("starting from an initial random cluster assignment"); the
# best (highest total unpenalized gain) initialization is kept
SPARSE0_PREVALENCE_WINDOW = 20  # days at the end of training used to pick 'Sparse 0', Sec. 4

# Switching-penalty gamma grid search, Sec. 3.1 p.5 ("gamma ... through a grid
# search so that the average cluster persistence is of a given length, 30
# days in this paper"). The grid itself is not detailed in the paper.
GAMMA_TARGET_PERSISTENCE_DAYS = 30  # target average cluster run length, paper Sec. 4
GAMMA_GRID = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0]  # candidate
# gamma values; not specified in the paper, span from no penalty to strong persistence

# ---------------------------------------------------------------------------
# TMFG-LoGo sparsification (Sec. 3.2, refs [7, 8])
# ---------------------------------------------------------------------------
TMFG_WEIGHT_POWER = 2  # TMFG similarity weight = correlation**2 (squared correlation is the
# standard similarity used to build the TMFG planar graph, Massara/Aste [7])

# ---------------------------------------------------------------------------
# Portfolio optimization (Sec. 3.3)
# ---------------------------------------------------------------------------
SLS_WEIGHT_BOUNDS = (0.0, 1.0)  # 0 <= w_i <= 1, no short-selling, paper Sec. 3.3
SLSQP_MAXITER = 500  # scipy SLSQP iteration cap; not specified in the paper

# ---------------------------------------------------------------------------
# Experiment 1: Training Duration Sensitivity Analysis
# ---------------------------------------------------------------------------
EXP1_TRAIN_YEARS_GRID = [0.5, 1, 2, 3, 4]  # training durations L tested, experiment description
EXP1_TEST_DAYS = 30  # fixed 30-day test period, experiment description
EXP1_N_RESAMPLES_PAPER = 100  # paper value: 100 random re-samplings per L, experiment description
EXP1_N_RESAMPLES_RUN = 20  # executed value, reduced to fit the available compute time;
# run with --full to use EXP1_N_RESAMPLES_PAPER
EXP1_UNIVERSE_SIZE = 100  # NASDAQ top-100 market-cap constituents, experiment description

# ---------------------------------------------------------------------------
# Experiment 2 / 3: core NASDAQ top-100, 30-day horizon (Sec. 4, Table 1)
# ---------------------------------------------------------------------------
CORE_TRAIN_YEARS = 1  # 1-year training period, experiment description
CORE_TEST_DAYS = 30  # 30-day test period, experiment description
CORE_N_RESAMPLES_PAPER = 100  # paper value, experiment description
CORE_N_RESAMPLES_RUN = 20  # executed value, reduced to fit the available compute time;
# run with --full to use CORE_N_RESAMPLES_PAPER
CORE_UNIVERSE_SIZE = 100  # NASDAQ top-100 market-cap constituents, experiment description
CORE_PERCENTILES = (5, 95)  # reported percentile pair, experiment description

# ---------------------------------------------------------------------------
# Experiment 4: off-sample log-likelihood persistence (Sec. 4, p.8)
# ---------------------------------------------------------------------------
EXP4_N_RESAMPLES_PAPER = 100  # paper value, experiment description
EXP4_N_RESAMPLES_RUN = 20  # executed value, reduced to fit the available compute time;
# run with --full to use EXP4_N_RESAMPLES_PAPER
EXP4_TEST_DAYS = 30  # 30-day investment horizon, experiment description

# ---------------------------------------------------------------------------
# Experiment 5 / 6: multi-market robustness with random stock selection
# ---------------------------------------------------------------------------
MULTI_MARKET_HORIZONS = [10, 20, 30, 100]  # investment horizons H, experiment description
MULTI_MARKET_TRAIN_YEARS = 1  # 1-year training period, experiment description
MULTI_MARKET_N_RESAMPLES_PAPER = 100  # paper value, experiment description
MULTI_MARKET_N_RESAMPLES_RUN = 8  # executed value, reduced to fit the available compute time
# (3 markets x 4 horizons x N resamples x 2 solvers x 5 states is the most
# expensive experiment in the paper); run with --full to use the paper value
MULTI_MARKET_PERCENTILES = (5, 95)  # reported percentile pair, experiment description

# Markets tested, experiment description ("NASDAQ, FTSE, HS300"). Massive's
# reference-data endpoints (GET /v3/reference/exchanges) only cover US
# exchanges, so FTSE and HS300 constituent pools are built from public index
# membership (FTSE 100 / CSI 300) and loaded through the Dataloader's Yahoo
# Finance backstop (data_source == "yahoo" in ticker_details).
MARKETS = ["NASDAQ", "FTSE", "HS300"]
NASDAQ_UNIVERSE_SIZE_PAPER = 100  # paper value (also used as the sampling pool), paper Sec. 4
NASDAQ_UNIVERSE_SIZE_RUN = 100  # executed value, unchanged (download is cheap for one exchange)
FTSE_POOL_SIZE_PAPER = 100  # implied pool size to draw 100 random stocks from, experiment text
FTSE_POOL_SIZE_RUN = 30  # executed pool size: Massive has no LSE reference data, so the pool
# is a fixed public FTSE 100 constituent list narrowed to its largest-liquidity
# members that also returned full history through the Yahoo backstop
HS300_POOL_SIZE_PAPER = 100  # implied pool size, experiment text
HS300_POOL_SIZE_RUN = 30  # executed pool size, same constraint as FTSE above
MULTI_MARKET_STOCKS_PER_RESAMPLE_RUN = 30  # executed stocks drawn per re-sampling for FTSE/HS300
# (equal to the reduced pool size above); NASDAQ still draws 100 of its own top-100 pool
