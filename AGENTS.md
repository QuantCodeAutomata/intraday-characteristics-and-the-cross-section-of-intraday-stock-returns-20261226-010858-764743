# Repository guide

Replication of Fred Liu and Lars Stentoft, "Intraday Characteristics and the Cross-Section of
Intraday Stock Returns": 174 tick-based characteristics and 13 calendar variables, portfolio sorts,
Fama-MacBeth regressions, thirteen forecasting models with three median ensembles, a sign strategy
net of effective spreads, TreeSHAP importance, conditional sorts, and latency and midquote checks.

## Layout

- `data/data_loader.py`: the only code that requests data. Trades, NBBO quotes, reference data and
  unadjusted daily summaries come from Massive; factors from the Kenneth French library; share
  counts and earnings releases from SEC EDGAR; published stock-day measures from their authors.
- `src/`: flat library modules. `config.py` holds every parameter, `ticks.py` and
  `characteristics.py` build the panel, `portfolio.py`, `regressions.py`, `inference.py` and
  `evaluation.py` hold the statistics, `models.py` and `forecasting.py` the models and the rolling
  scheme, `paper_values.py` the paper's numbers and the verdict rule.
- `exp/`: `exp1.py` to `exp6.py` are the experiments, `training_rows.py`,
  `forest_leaf.py`, `calendar_variables.py`, `days_per_month.py` and `universe_size.py` the scale and
  sensitivity checks, `common.py` the shared options, panels, forecasts and output helpers.
- `tests/`: all pytest files. `results/`: aggregate tables, static figures and `RESULTS.md`.

## Commands

```bash
pip install -r requirements.txt
python -m pytest                          # full suite
python -m pytest -m "not market_data"     # no network and no API key
python -m data.data_loader                # download the tick panel
python -m exp.exp1                        # likewise exp2 to exp6 and the scale checks
python -m exp.exp1 --full                 # the paper's configuration, for exp1 to exp6
./reproduce.sh                            # tests, download and all experiments
./reproduce.sh --full                     # the same in the paper's configuration
```

## Panel layout

`data_loader.load_panel(month, size, days)` returns a dictionary of arrays with one row per stock
and forecast time, sorted by cross-section. `x` holds the ranked characteristics in the order of
`characteristics.SIGNALS` (NaN if missing), `calendar` the calendar variables, `ret` and `mid` the
log returns over one to six intervals, `late` the return entered one second later, `cost` the
effective spread, `bar`, `day` and `stock` the positions, and `groups` the first row of each
cross-section with the row count appended.

## Conventions

- Parameters live only in `src/config.py`, as commented upper-case variables. A reduced parameter
  has a `_PAPER` and a `_RUN` value; `--full` selects the first.
- Data are requested only in `data/`. Downloads, panels and forecasts are cached under `CACHE_DIR`,
  outside the repository; `results/` holds aggregate tables without dates and static figures.
- API keys are read from the environment or from an uncommitted `.env`.
- Unit tests use synthetic data from `tests/conftest.py`. Tests marked `market_data` load a small
  slice through `data/data_loader.py` and are skipped without `MASSIVE_API_KEY`.
- Signals, sorts and costs use only information up to the forecast time; keep the tests for this.
- Keep a single process below 4 GiB. Model windows run in `MODEL_PROCESSES` parallel processes of
  about 1.3 GiB each.
- The experiment commands overwrite the tables and figures in `results/`. The numbers and verdicts in
  `results/RESULTS.md` must then be checked against the new files and updated by hand.
