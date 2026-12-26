"""Effect of the universe size on sorts and forecasts, on one estimation window.

The same months are evaluated for the 25, 50, 100 and 200 stocks with the largest dollar volume.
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
from src import config as cfg
from src import evaluation, forecasting, portfolio
from src.paper_values import model_values

HEADLINE = ("lagRet1", "lagCumRet2", "DepthImb_Sh_Total", "OrdImb_BVC", "Sec_BowleySkew",
            "Turnover_Total")  # signals the paper highlights in Section 4.1


def sort_rows(size: int, load: forecasting.Loader, months: list[str]) -> list[dict]:
    """Characteristic sorts of one universe and their size relative to the paper's."""
    daily, dates, days, active = [], [], [], []
    for month in months:
        panel = load(month)
        daily.append(daily_quintiles(panel))
        dates += list(panel["dates"])
        days.append(panel["dates"].size)
        active.append(np.diff(panel["groups"]).mean())
    table = sort_table(np.concatenate(daily), common.month_of_day(days),
                       data_loader.daily_factors(dates), True)
    paper, own = table["paper_ls_pct"].to_numpy(), table["ls_pct"].to_numpy()
    returns = table.set_index("signal")
    rows = [("stocks per interval", float(np.mean(active)), np.nan),
            ("mean |return| over signals", np.abs(own).mean(), np.abs(paper).mean()),
            ("slope of returns on the paper's returns", float(paper @ own / (paper @ paper)), 1.0),
            ("correlation with the paper's returns", float(np.corrcoef(own, paper)[0, 1]), 1.0),
            *((f"long-short return {s}", returns.loc[s, "ls_pct"], returns.loc[s, "paper_ls_pct"])
              for s in HEADLINE)]
    return [{"stocks": size, "statistic": k, "replication": float(v), "paper": p} for k, v, p in rows]


def forecast_rows(size: int, load: forecasting.Loader, months: list[str], folder: Path) -> list[dict]:
    """Out-of-sample accuracy and returns of the forecasts of one universe."""
    train, valid = months[: cfg.TRAIN_MONTHS], months[cfg.TRAIN_MONTHS]
    test = months[cfg.TRAIN_MONTHS + 1:]
    target = forecasting.TUNING_TARGET
    print(forecasting.run_window((train, valid, test), target, load, folder, cfg.NN_SEEDS_RUN,
                                 cfg.RF_TREES_RUN, cfg.SHAP_STRIDE_RUN, False,
                                 cfg.UNIVERSE_CHECK_MODELS), flush=True)
    forecasts = forecasting.load_forecasts(folder, target, test)
    panels = [load(month) for month in test]
    first = np.cumsum([0] + [p["bar"].size for p in panels])
    month = common.month_of_day([p["dates"].size for p in panels])
    paper = model_values()
    rows = []
    for name, forecast in forecasts.items():
        track = evaluation.join_tracks([
            evaluation.forecast_track(p, forecast[a:b], target)
            for p, a, b in zip(panels, first[:-1], first[1:])])
        quintiles = portfolio.monthly_returns(track["quintiles"], month, True)
        legs = evaluation.monthly_legs(track, month, True)[0][:, 0, 2]
        values = {"R2": evaluation.r2_by_group(track)[0],
                  "HL": 100 * float((quintiles[:, -1] - quintiles[:, 0]).mean()),
                  "LS": 100 * float(legs.mean())}
        rows += [{"stocks": size, "statistic": f"{name} {metric}", "replication": value,
                  "paper": paper[("trade_1", metric)][name]} for metric, value in values.items()]
    return rows


def main() -> None:
    """Evaluate every universe and save one table with a column per size."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    months = data_loader.sample_months()
    start, end = (months.index(m) for m in cfg.UNIVERSE_CHECK_MONTHS)
    months = months[start: end + 1]
    assert len(months) > cfg.TRAIN_MONTHS + 1
    rows = []
    for size in cfg.UNIVERSE_SIZES:
        load = functools.lru_cache(maxsize=None)(functools.partial(
            data_loader.load_largest, size=size, stored=max(cfg.UNIVERSE_SIZES),
            days=cfg.DAYS_PER_MONTH_RUN))
        folder = Path(cfg.CACHE_DIR) / "forecasts" / f"universe{size}"
        folder.mkdir(parents=True, exist_ok=True)
        rows += sort_rows(size, load, months) + forecast_rows(size, load, months, folder)
        load.cache_clear()
    table = pd.DataFrame(rows)
    wide = table.pivot(index="statistic", columns="stocks", values="replication")
    wide = wide.loc[table["statistic"].unique()].rename(columns=lambda n: f"top{n}").reset_index()
    wide["paper"] = wide["statistic"].map(table.drop_duplicates("statistic")
                                          .set_index("statistic")["paper"])
    common.print_table(common.save_table(wide, "universe_size"), "Universe size, 2008-12 to 2010-12")


if __name__ == "__main__":
    main()
