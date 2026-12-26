"""Experiment parameters.  Sections, tables and equations refer to the paper."""

# ------------------------------------------------------------------ data access
MASSIVE_API_ROOT = "https://api.massive.com"  # REST root of the tick and reference data
FRENCH_ROOT = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"  # factor library
SEC_ROOT = "https://data.sec.gov"  # EDGAR: state of incorporation and share counts
SEC_USER_AGENT = "intraday-replication quantcode@limex.com"  # contact EDGAR requires
# public stock-day files of the authors named in footnote 14
ITI_URL = ("https://www.dropbox.com/scl/fi/hypqrf51w15v4jgrq4srk/ITIs_extended_1993_2024.zip"
           "?rlkey=qqxm5doaiqr5grwrfwrwayulu&dl=1")  # Bogousslavsky, Fos and Muravyev (2024)
HFOIV_URL = "https://www.dropbox.com/s/0lz1556gqb0r2hv/HFOIV_data.zip?dl=1"  # Bogousslavsky, Collin-Dufresne
QIDRES_URL = ("https://www.dropbox.com/scl/fo/t4nzlewaqpwlq1av72rqp/AJYTFZAYEH8gpbYepf4MnNA"
              "?rlkey=nxxs2bf3mvo3b8d2k8rp2aukn&dl=1")  # Barardehi, Dixon and Liu (2026)
MIA_URL = "https://www.travislakejohnson.com/miadata1996to2018.csv"  # Johnson and So (2018)
CPIE_URL = "https://www.dropbox.com/s/45b42e89gaafg0n/cpie_data.zip?dl=1"  # Duarte, Hu and Young (2020)
HTTP_ATTEMPTS = 6  # attempts per request before the run fails
SLICE_THREADS = 20  # parallel tick requests per process
DOWNLOAD_PROCESSES = 3  # months downloaded at the same time
DAY_THREADS = 3  # stock-days processed at the same time per process
CACHE_DIR = "/tmp/qca"  # downloaded and derived series, outside the repository

# ------------------------------------------------------------------ sample (Section 3.1)
FIRST_MONTH = "2003-12"  # first training month
FIRST_TEST_MONTH = "2005-01"  # first month of the prediction sample
LAST_MONTH = "2025-12"  # last month of the prediction sample
SESSION_SECONDS = 23_400  # 9:30-16:00 in seconds
BAR_SECONDS = 300  # length of an interval in seconds
BARS_PER_DAY = 78  # five-minute intervals per full day
FIRST_FORECAST_BAR = 2  # interval ending 9:40 (1-based), first forecast time
LAST_FORECAST_BAR = 77  # interval ending 15:55, last forecast time
MIN_NONZERO_RETURNS = 20  # nonzero one-second returns required in interval t
MIN_PRICE = 1.0  # previous close in dollars
OFF_EXCHANGE_START = "2007-01"  # first month of off-exchange and retail signals
ODD_LOT_START = "2014-01"  # first month of odd-lot signals and of sale condition I
MARKET_TICKER = "SPY"  # market proxy
UNIVERSE_SIZE_PAPER = 0  # 0 keeps every eligible stock (about 2,099 per day)
UNIVERSE_SIZE_RUN = 50  # stocks per month with the largest dollar volume
DAYS_PER_MONTH_PAPER = 0  # 0 keeps every full trading day of the month
DAYS_PER_MONTH_RUN = 3  # consecutive full trading days per month
RANKING_DAYS = 5  # sessions before the month used for the dollar-volume ranking

HORIZONS = (1, 2, 3, 4, 5, 6)  # forecast horizons of the paper in five-minute intervals
HORIZONS_RUN = (1, 3, 6)  # horizons forecast in the executed configuration
UNIVERSE_SIZES = (25, 50, 100, 200)  # universes compared in the check of the universe size
UNIVERSE_BROAD_SIZES = (50, 200, 500, 1000)  # universes compared on the characteristic sorts
UNIVERSE_BROAD_MONTHS = ("2006-06", "2010-06", "2014-06", "2018-06")  # months of the broad check
UNIVERSE_CHECK_MONTHS = ("2008-12", "2010-06")  # first and last month of that check
UNIVERSE_CHECK_MODELS = ("LS", "GBT", "NN3")  # models of the checks of universe and training size
TRAINING_LENGTHS = (6, 12, 24)  # months of training data compared; the paper uses 12
TRAINING_CHECK_YEARS = (2008, 2012, 2016, 2020)  # test years of that comparison

# ------------------------------------------------------------------ characteristics (Table IA1)
TRAILING_BARS = 78  # five-minute returns in a trailing window, one trading day
LARGE_TRADE_DOLLARS = (20_000.0, 50_000.0, 100_000.0)  # large-trade cut-offs in dollars
DEPTH_BANDS = (0.0005, 0.001, 0.002, 0.003, 0.005)  # distance to the NBBO midpoint
BVC_DEGREES_OF_FREEDOM = 0.25  # Student t; not specified in the paper, Easley et al. (2016)
DELAY_LAGS = 4  # lagged market returns: Dimson beta (paper), price delay (not specified)
TAIL_FRACTION = 0.05  # left tail of the Hill estimator
MAX_QUOTE_DEVIATION = 0.10  # log distance of a trade to the midpoint; not specified in the paper
MAX_RELATIVE_SPREAD = 0.25  # widest NBBO kept, share of the midpoint; not specified in the paper
NYSE_GROUP = (1, 10, 11)  # exchange ids of NYSE American, NYSE, NYSE Arca
NASDAQ_GROUP = (2, 12, 17)  # exchange ids of Nasdaq BX, Nasdaq, Nasdaq PSX
OFF_EXCHANGE_ID = 4  # FINRA facilities, exchange code D

# ------------------------------------------------------------------ inference (Sections 3.3, 3.4)
TRADING_DAYS_PER_MONTH = 21  # days in the monthly scaling of coefficients
MONTHLY_NW_LAGS = 1  # Newey-West lags of monthly return statistics
INTERVAL_NW_LAGS = 76  # Newey-West lags of the five-minute coefficient series
DM_NW_LAGS = 20  # Newey-West lags of the daily Diebold-Mariano series
FACTORS = ("MKT", "SMB", "HML", "RMW", "CMA", "MOM")  # five factors plus momentum
BONFERRONI_T = 3.63  # 5% threshold for 174 tests
SIGNIFICANT_T = 1.96  # 5% threshold of a single test
MIN_CROSS_SECTION = 20  # stocks required in a regression; not specified in the paper
MIN_UNEXPLAINED_SHARE = 0.01  # variance a signal must keep after the controls; not specified in the paper
MIN_IDENTIFIED_SHARE = 0.5  # share of intervals in which a controlled slope must be identified; not specified in the paper
QUINTILES = 5  # portfolios of the unconditional sorts
TERCILES = 3  # groups of the conditional sorts
CONTROLS = ("lagRet1", "Size", "Sec_RV", "EffectiveSpread", "PriceImpactLag", "DepthImb_Sh_Total",
            "Turnover_Total", "yday_Ret", "OrdImb_Sh_Total", "VPIN")  # regression controls

# ------------------------------------------------------------------ models (Section 3.5.1, IA2)
SEED = 0  # base random seed; not specified in the paper
TRAIN_MONTHS = 12  # length of the training window in months
RETRAIN_MONTHS_PAPER = 1  # months between re-estimations of the models
RETRAIN_MONTHS_RUN = 12  # executed value
NN_SEEDS_PAPER = 10  # networks averaged per architecture
NN_SEEDS_RUN = 1  # executed value
TUNE_EACH_TARGET_PAPER = True  # settings are chosen separately for every horizon and target
TUNE_EACH_TARGET_RUN = False  # settings chosen for the five-minute return are reused
SHAP_CHUNK = 20_000  # rows per TreeSHAP call, limits memory
SHAP_STRIDE_PAPER = 1  # every test observation enters the SHAP averages
SHAP_STRIDE_RUN = 10  # executed value: every tenth cross-section
MODEL_PROCESSES = 4  # estimation windows run at the same time
HUBER_QUANTILE = 0.999  # quantile of the training target used as Huber threshold
HUBER_ITERATIONS = 12  # reweighting steps of the linear Huber solver
PENALTY_GRID = (1e-6, 1e-5, 1e-4)  # l1/l2 strengths of RID, LAS and EN
ELASTIC_NET_ALPHA = 0.5  # share of the l1 penalty in EN
PCR_COMPONENTS = (1, 5, 15, 30)  # numbers of principal components
MODEL_THREADS = 1  # threads of one model fit; windows run in parallel processes
TREE_MAX_BIN = 63  # histogram bins of the tree learners; not specified in the paper
RF_TREES_PAPER = 300  # trees of the random forest
RF_TREES_RUN = 100  # executed value
RF_DEPTH = (15, 25)  # maximum depths of the random forest
RF_MIN_LEAF = 1  # minimum rows per leaf; not specified in the paper
RF_LEAF_CHECK = (1, 100, 1000)  # leaf sizes compared in the sensitivity check
GBT_TREES = 1000  # boosting rounds
GBT_DEPTH = (4, 6, 8)  # maximum depths of boosted trees
GBT_LR = (0.01, 0.1)  # learning rates of boosting
GBT_MIN_LEAF = 1000  # minimum rows per leaf
GBT_L2 = 10.0  # l2 penalty on leaf values
GBT_ROW_FRACTION = 0.5  # rows sampled per iteration
GBT_COLUMN_FRACTION = 0.5  # columns sampled per iteration
NN_LAYERS = (32, 16, 8, 4, 2)  # units per hidden layer; NNk uses the first k
NN_LR = (0.001, 0.01)  # Adam learning rates
NN_L2 = (1e-6, 1e-5)  # l2 penalties
NN_BATCH = 10_000  # rows per gradient step
NN_EPOCHS = 100  # maximum epochs
NN_PATIENCE = 5  # epochs without improvement before stopping
BATCH_NORM_MOMENTUM = 0.1  # update rate of the running statistics; PyTorch default

# ------------------------------------------------------------------ evaluation (Sections 5 and 6)
RECESSIONS = (("2007-12", "2009-06"), ("2020-02", "2020-04"))  # NBER recessions, first to last month
FIRST_HALF_HOUR_BAR = 6  # interval ending 10:00: first forecast of the half hour ending 10:30
HALF_HOURS = tuple(f"{10 + (30 * k + 30) // 60}:{(30 * k + 30) % 60:02d}" for k in range(12))  # end times
SHAP_SHOWN = 50  # signals in the importance figure
SESSION_SHOWN = 15  # signals compared across sessions
INFORMATION_SIGNALS = ("PriceImpactLag",)  # conditioning characteristics, Table 7
INFORMATION_MEASURES = ("ITI(13D)", "ITI(impatient)", "ITI(short)", "QIDRes", "MIA", "CPIE(PIN)",
                        "CPIE(DY)")  # published daily measures, Table 7
INVENTORY_SIGNALS = ("RealizedSpreadLag", "SD_ShImb")  # conditioning characteristics, Table 8
INVENTORY_MEASURES = ("HFOIV",)  # published daily measure, Table 8
DIRECTION_SIGNALS = ("OrdImb_Sh_Total", "lagRet1")  # order flow and past returns, by leg
ATTENTION_SIGNALS = ("Size", "PriceDelay1")  # conditioning characteristics of attention
ARBITRAGE_SIGNALS = ("EffectiveSpread", "RelSpreadSum_all", "SD_EffSpread", "Illiq_Amihud", "Price",
                     "Sec_RV", "IdioVol", "Realized_Jump")  # costs of arbitrage
RETAIL_SIGNALS = ("OrdImb_Sh_RetailSubpenny", "OrdImb_Num_RetailSubpenny", "OrdImb_Sh_RetailQMid",
                  "OrdImb_Num_RetailQMid")  # retail flow, by leg
