# Intraday Characteristics and the Cross-Section of Intraday Stock Returns

Replication of Fred Liu and Lars Stentoft, "Intraday Characteristics and the Cross-Section of
Intraday Stock Returns" (December 9, 2026).

The paper builds 174 firm-specific intraday characteristics and 13 calendar variables from
tick-level trades and quotes, and tests how well they predict five- to thirty-minute returns of US
common stocks, one by one and jointly in thirteen linear and nonlinear models. This repository
implements the characteristics, the portfolio sorts, the regressions, the models and the
evaluation, and runs them on tick data of the Massive REST API.

The executed run covers all months of the paper's sample, December 2003 to December 2025, with
fewer stocks, days and model estimations than the paper. `results/RESULTS.md` gives the results next
to the paper's values, the executed configuration and every deviation.

## Setup

Python 3.12, 4 CPU cores and 8 GiB of memory are enough for the executed configuration.

```bash
pip install -r requirements.txt
cp .env.example .env            # then enter the two API keys
```

Only `MASSIVE_API_KEY` is used by the code, because trades, quotes, unadjusted daily summaries and
reference data are not served by the QuantX Dataloader. The remaining inputs are public: the
Kenneth French library, SEC EDGAR and the stock-day files that the authors of the information and
inventory measures publish.

## Run

```bash
python -m pytest                          # all tests; market-data tests are skipped without a key
python -m pytest -m "not market_data"     # unit tests only

python -m data.data_loader                # download the tick panel (about 3 hours)
python -m exp.exp1                        # portfolio sorts, Table 1 and Figure 2
python -m exp.exp2                        # Fama-MacBeth regressions, Tables 2 and 3
python -m exp.exp3                        # model forecasts, Tables 4, 5, 6 and 12, Figure 5
python -m exp.exp4                        # signal importance and time of day, Figures 6 to 11
python -m exp.exp5                        # conditional sorts, Tables 7 to 11
python -m exp.exp6                        # latency and midquote returns, Tables 13 to 15
python -m exp.training_rows               # effect of the training sample size on the forecasts
python -m exp.forest_leaf                 # effect of the leaf size on the random forest
python -m exp.calendar_variables          # effect of the calendar variables on the forecasts
python -m exp.days_per_month              # effect of the sampled days per month on the sorts
python -m exp.universe_size               # effect of the number of stocks on sorts, regressions, forecasts
```

`./reproduce.sh` runs the tests and all experiments in this order. Every experiment downloads or
estimates what is missing, so the order matters only for the running time.

The options `--full` of `data.data_loader` and of `exp.exp1` to `exp.exp6`, and
`./reproduce.sh --full`, select the paper's configuration: every eligible stock and trading day,
monthly re-estimation with a parameter search for every horizon, ten network seeds, 300 trees and
all six horizons. It needs a compute cluster; see the estimate in `results/RESULTS.md`.

## Layout

| Path | Content |
|---|---|
| `data/data_loader.py` | trades, quotes, universe, shares, factors, published measures, monthly panels |
| `src/config.py` | all parameters with their source |
| `src/ticks.py` | cleaning, trade signing and per-interval statistics of one stock-day |
| `src/characteristics.py` | the 174 characteristics, the calendar variables and the ranked panel |
| `src/portfolio.py`, `src/regressions.py`, `src/inference.py` | sorts, sign strategy, Fama-MacBeth slopes, Newey-West and Diebold-Mariano tests, alphas |
| `src/models.py`, `src/forecasting.py`, `src/evaluation.py` | thirteen models and ensembles, rolling estimation and TreeSHAP, accuracy and returns |
| `src/paper_values.py` | values reported in the paper and the verdict rule |
| `exp/` | one script per experiment and the shared options in `exp/common.py` |
| `tests/` | unit tests on synthetic data and tests on a small market slice |
| `results/` | tables, figures and `RESULTS.md` |

Downloads, panels and forecasts are cached under `CACHE_DIR` of `src/config.py`.
