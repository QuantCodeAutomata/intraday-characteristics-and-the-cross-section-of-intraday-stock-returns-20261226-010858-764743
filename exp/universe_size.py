"""Effect of the universe size on the characteristic sorts and on the forecasts.

The sorts and regressions are repeated for the 50 to 1,000 stocks with the largest dollar volume in
months spread over the sample, and the sorts also within terciles of the effective spread for the
1,000 largest.  Sorts and
forecasts are repeated for the 25 to 200 largest on one estimation window.
Run from the repository root: ``python -m exp.universe_size``.
"""

import argparse
import functools
from pathlib import Path

import numpy as np
import pandas as pd

from data import data_loader
from exp import common
from exp.exp1 import daily_quintiles, sort_table
from exp.exp2 import coefficient_table, count_table, monthly_slopes
from src import config as cfg
from src import forecasting, portfolio
from src.characteristics import SIGNALS

HEADLINE = ("lagRet1", "lagCumRet2", "DepthImb_Sh_Total", "OrdImb_BVC", "Sec_BowleySkew",
            "Turnover_Total")  # signals the paper highlights in Section 4.1
REGRESSORS = ("lagRet1", "DepthImb_Sh_Total", "OrdImb_Sh_Total", "OrdImb_BVC",
              "Sec_MaxRetTop5")  # coefficients the paper highlights in Section 4.3
SPREAD_RELATED = ("EffectiveSpread", "Impact_HL", "Lambda_Buy", "Size")  # tied to liquidity


def comparison_rows(daily: list[np.ndarray], dates: list, days: list[int],
                    active: list[float]) -> list[tuple[str, float, float]]:
    """Statistic, replication and paper value of the sorts on all characteristics.

    Args:
        daily: Daily log returns (day, signal, quintile) of every month.
        dates: Dates of all days.
        days: Number of days of every month.
        active: Mean number of stocks per interval of every month.
    """
    table = sort_table(np.concatenate(daily), common.month_of_day(days),
                       data_loader.daily_factors(dates), True)
    paper, own = table["paper_ls_pct"].to_numpy(), table["ls_pct"].to_numpy()
    returns = table.set_index("signal")
    strong = table["paper_t"].abs().to_numpy() > cfg.BONFERRONI_T
    return [("stocks per interval", float(np.mean(active)), np.nan),
            ("mean |return| over signals", np.abs(own).mean(), np.abs(paper).mean()),
            ("slope of returns on the paper's returns", float(paper @ own / (paper @ paper)), 1.0),
            ("correlation with the paper's returns", float(np.corrcoef(own, paper)[0, 1]), 1.0),
            ("signals with the paper's sign (%), paper's |t| beyond Bonferroni",
             100 * float((np.sign(own) == np.sign(paper))[strong].mean()), 100.0),
            *((f"long-short return {s}", returns.loc[s, "ls_pct"], returns.loc[s, "paper_ls_pct"])
              for s in HEADLINE + SPREAD_RELATED)]


def sort_rows(size: int, load: forecasting.Loader, months: list[str]) -> list[dict]:
    """Characteristic sorts of one universe and their size relative to the paper's."""
    daily, dates, days, active = [], [], [], []
    for month in months:
        panel = load(month)
        daily.append(daily_quintiles(panel))
        dates += list(panel["dates"])
        days.append(panel["dates"].size)
        active.append(np.diff(panel["groups"]).mean())
    rows = comparison_rows(daily, dates, days, active)
    return [{"stocks": size, "statistic": k, "replication": float(v), "paper": p} for k, v, p in rows]


def regression_rows(size: int, load: forecasting.Loader, months: list[str]) -> list[dict]:
    """Fama-MacBeth counts, fit and highlighted coefficients of one universe."""
    parts, bars = [], []
    for month in months:
        panel = load(month)
        parts.append(monthly_slopes(panel))
        bars.append(panel["bar"][panel["groups"][:-1]])
    table = coefficient_table(parts, np.concatenate(bars))
    counts = count_table(table)
    rows = list(zip(counts["statistic"], counts["replication"], counts["paper"]))
    signals = table.set_index("signal")
    rows += [(f"{name} coefficient {s}", signals.loc[s, f"{name}_coef"], signals.loc[s, f"paper_{name}"])
             for name in ("raw", "raw_controls") for s in REGRESSORS]
    return [{"stocks": size, "statistic": k, "replication": float(v), "paper": p} for k, v, p in rows]


def spread_tercile_table(load: forecasting.Loader, months: list[str]) -> pd.DataFrame:
    """Characteristic sorts within terciles of the effective spread at the forecast time."""
    column = SIGNALS.index("EffectiveSpread")
    daily: list[list[np.ndarray]] = [[] for _ in range(cfg.TERCILES)]
    active: list[list[float]] = [[] for _ in range(cfg.TERCILES)]
    dates, days = [], []
    for month in months:
        panel = load(month)
        dates += list(panel["dates"])
        days.append(panel["dates"].size)
        tercile = portfolio.assign_buckets(panel["x"][:, column].astype(np.float64), panel["groups"],
                                           cfg.TERCILES, cfg.SEED)
        for k in range(cfg.TERCILES):
            x = panel["x"].copy()
            x[tercile != k] = np.nan
            daily[k].append(daily_quintiles({**panel, "x": x}))
            active[k].append(float((tercile == k).sum() / (panel["groups"].size - 1)))
    rows = [comparison_rows(daily[k], dates, days, active[k]) for k in range(cfg.TERCILES)]
    return pd.DataFrame([{"statistic": group[0][0], **{f"T{k + 1}": group[k][1]
                                                       for k in range(cfg.TERCILES)},
                          "paper": group[0][2]} for group in zip(*rows)])


def forecast_rows(size: int, load: forecasting.Loader, months: list[str], folder: Path) -> list[dict]:
    """Out-of-sample accuracy and returns of the forecasts of one universe."""
    train, valid = months[: cfg.TRAIN_MONTHS], months[cfg.TRAIN_MONTHS]
    test = months[cfg.TRAIN_MONTHS + 1:]
    target = forecasting.TUNING_TARGET
    print(forecasting.run_window((train, valid, test), target, load, folder, cfg.NN_SEEDS_RUN,
                                 cfg.RF_TREES_RUN, 0, False,
                                 cfg.UNIVERSE_CHECK_MODELS), flush=True)
    forecasts = forecasting.load_forecasts(folder, target, test)
    panels = [load(month) for month in test]
    return [{"stocks": size, **row} for row in common.forecast_statistics(panels, forecasts, target)]


def by_size(rows: list[dict]) -> pd.DataFrame:
    """Statistics in rows and universe sizes in columns, next to the paper's values."""
    table = pd.DataFrame(rows)
    wide = table.pivot(index="statistic", columns="stocks", values="replication")
    wide = wide.loc[table["statistic"].unique()].rename(columns=lambda n: f"top{n}").reset_index()
    paper = table.drop_duplicates("statistic").set_index("statistic")["paper"]
    return wide.assign(paper=wide["statistic"].map(paper))


def panel_of_size(size: int, sizes: tuple[int, ...]) -> forecasting.Loader:
    """Loader of the ``size`` largest stocks, cut from the largest universe of ``sizes``."""
    return functools.lru_cache(maxsize=None)(functools.partial(
        data_loader.load_largest, size=size, stored=max(sizes), days=cfg.DAYS_PER_MONTH_RUN))


def main() -> None:
    """Evaluate every universe and save the sorts and the forecasts with a column per size."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    broad, regressions = [], []
    for size in cfg.UNIVERSE_BROAD_SIZES:
        load = panel_of_size(size, cfg.UNIVERSE_BROAD_SIZES)
        broad += sort_rows(size, load, list(cfg.UNIVERSE_BROAD_MONTHS))
        regressions += regression_rows(size, load, list(cfg.UNIVERSE_BROAD_MONTHS))
    common.print_table(common.save_table(by_size(regressions), "universe_size_regressions"),
                       "Fama-MacBeth regressions, " + ", ".join(cfg.UNIVERSE_BROAD_MONTHS))
    common.print_table(common.save_table(by_size(broad), "universe_size_sorts"),
                       "Characteristic sorts, " + ", ".join(cfg.UNIVERSE_BROAD_MONTHS))
    largest = panel_of_size(max(cfg.UNIVERSE_BROAD_SIZES), cfg.UNIVERSE_BROAD_SIZES)
    common.print_table(common.save_table(spread_tercile_table(largest, list(cfg.UNIVERSE_BROAD_MONTHS)),
                                         "universe_size_spread_terciles"),
                       "Characteristic sorts within terciles of the effective spread")
    months = data_loader.sample_months()
    start, end = (months.index(m) for m in cfg.UNIVERSE_CHECK_MONTHS)
    months = months[start: end + 1]
    assert len(months) > cfg.TRAIN_MONTHS + 1
    rows = []
    for size in cfg.UNIVERSE_SIZES:
        load = panel_of_size(size, cfg.UNIVERSE_SIZES)
        folder = Path(cfg.CACHE_DIR) / "forecasts" / f"universe{size}"
        folder.mkdir(parents=True, exist_ok=True)
        rows += sort_rows(size, load, months) + forecast_rows(size, load, months, folder)
    common.print_table(common.save_table(by_size(rows), "universe_size_forecasts"),
                       "Sorts and forecasts, {} to {}".format(*cfg.UNIVERSE_CHECK_MONTHS))


if __name__ == "__main__":
    main()
