"""Quintile long-short portfolios sorted on each of the 174 characteristics (Tables 1 and IA3).

Run from the repository root: ``python -m exp.exp1 [--full]``.
"""

import numpy as np
import pandas as pd

from data import data_loader
from exp import common
from src import config as cfg
from src import evaluation, inference, portfolio, regressions
from src.characteristics import CATEGORIES, SIGNAL_CATEGORY, SIGNALS
from src.paper_values import signal_values

PAPER_COUNTS = {"significant at 5%": 154, "beyond Bonferroni": 138, "|t| > 10": 52,
                "alphas beyond Bonferroni": 141, "largest |alpha - mean| (pp)": 0.80}  # Section 4.1


def daily_quintiles(panel: dict[str, np.ndarray]) -> np.ndarray:
    """Daily log returns (day, signal, quintile) of the sorts on every characteristic."""
    ret = panel["ret"][:, 0].astype(np.float64)
    bar = panel["bar"]
    interval_day = evaluation.interval_days(panel)
    out = np.zeros((panel["dates"].size, len(SIGNALS), cfg.QUINTILES))
    for j, name in enumerate(SIGNALS):
        first, last = regressions.active_bars(name)
        signal = np.where((bar >= first) & (bar <= last), panel["x"][:, j], np.nan).astype(np.float64)
        bucket = portfolio.assign_buckets(signal, panel["groups"], cfg.QUINTILES, cfg.SEED)
        returns = portfolio.sorted_returns(bucket, ret, panel["groups"], cfg.QUINTILES, 1)
        out[:, j] = portfolio.daily_log_returns(returns, interval_day, panel["dates"].size)
    return out


def sort_table(daily: np.ndarray, month: np.ndarray, factors: np.ndarray, sampled: bool) -> pd.DataFrame:
    """Long-short return, t-statistic, alpha and Sharpe ratios of every observed signal.

    Args:
        daily: Daily log returns (day, signal, quintile).
        month: Position of the month of every day.
        factors: Daily factor returns of the same days.
        sampled: See ``portfolio.monthly_returns``.
    """
    monthly = portfolio.monthly_returns(daily, month, sampled)
    monthly_factors = portfolio.monthly_returns(np.log1p(factors), month, sampled)
    paper = signal_values()
    rows = []
    for j, name in enumerate(SIGNALS):
        spread = monthly[:, j, -1] - monthly[:, j, 0]
        observed = (daily[:, j] != 0).any(axis=1)
        if not observed.any():
            continue
        start = month[observed].min()  # off-exchange and odd-lot signals start later
        days = month >= start
        arithmetic = np.expm1(daily[days, j, -1]) - np.expm1(daily[days, j, 0])
        summary = inference.return_summary(spread[start:], arithmetic)
        alpha = inference.factor_alpha(spread[start:], monthly_factors[start:], cfg.FACTORS)
        rows.append({"category": SIGNAL_CATEGORY[name], "signal": name, "ls_pct": summary["mean_pct"],
                     "t": summary["t"], "alpha_pct": alpha["alpha_pct"], "alpha_t": alpha["alpha_t"],
                     "sharpe": summary["sharpe"], "sharpe_daily": summary["sharpe_daily"],
                     "months": spread.size - start, "paper_ls_pct": paper[name]["sort_pct"],
                     "paper_t": paper[name]["sort_t"]})
    return common.add_verdicts(pd.DataFrame(rows), {"ls_pct": "paper_ls_pct"})


def sample_table(days: list[int], sizes: list[int], names: list[int]) -> pd.DataFrame:
    """Size of the prediction sample next to the paper's (Section 3.1).

    Args:
        days: Trading days in every month.
        sizes: Stocks in every cross-section.
        names: Stocks with a forecast on every day.
    """
    values = {"months": (len(days), 252), "trading days": (sum(days), 5238),
              "stocks per day": (np.mean(names), 2099), "cross-sections": (len(sizes), np.nan),
              "stocks per cross-section": (np.mean(sizes), np.nan),
              "stock-intervals": (sum(sizes), np.nan)}
    return pd.DataFrame([{"statistic": k, "replication": float(v), "paper": p}
                         for k, (v, p) in values.items()])


def count_table(table: pd.DataFrame) -> pd.DataFrame:
    """Numbers of significant signals next to the paper's."""
    paper = signal_values()
    sorts = np.array([paper[s]["sort_pct"] for s in table["signal"]])
    values = {"significant at 5%": (table["t"].abs() > cfg.SIGNIFICANT_T).sum(),
              "beyond Bonferroni": (table["t"].abs() > cfg.BONFERRONI_T).sum(),
              "|t| > 10": (table["t"].abs() > 10).sum(),
              "alphas beyond Bonferroni": (table["alpha_t"].abs() > cfg.BONFERRONI_T).sum(),
              "largest |alpha - mean| (pp)": (table["alpha_pct"] - table["ls_pct"]).abs().max()}
    rows = [{"statistic": k, "replication": float(v), "paper": PAPER_COUNTS[k]} for k, v in values.items()]
    strong = np.abs(table["paper_t"]) > cfg.BONFERRONI_T
    rows += [{"statistic": "correlation of returns across signals",
              "replication": float(np.corrcoef(table["ls_pct"], sorts)[0, 1]), "paper": np.nan},
             {"statistic": "share of same signs, paper signals beyond Bonferroni",
              "replication": float((np.sign(table["ls_pct"]) == np.sign(sorts))[strong].mean()),
              "paper": np.nan},
             {"statistic": "signals tested", "replication": float(len(table)), "paper": 174}]
    return common.add_verdicts(pd.DataFrame(rows), {"replication": "paper"})


def plot_signals(table: pd.DataFrame, value: str, title: str, label: str, name: str) -> None:
    """Values (top) and t-statistics (bottom) of all signals by category, as in Figures 2 to 4."""
    figure, axes = common.plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    position = 0
    ticks = []
    for i, category in enumerate(CATEGORIES):
        group = table[table["category"] == category].sort_values(value)
        x = np.arange(position, position + len(group))
        for axis, column in zip(axes, (value, "t")):
            axis.bar(x, group[column], width=0.9, color=f"C{i}")
        ticks.append(x.mean())
        position += len(group) + 3
    for threshold in (-cfg.BONFERRONI_T, cfg.BONFERRONI_T):
        axes[1].axhline(threshold, color="black", linestyle="--", linewidth=0.8,
                        label="Bonferroni 5%" if threshold > 0 else None)
    axes[0].set(title=title, ylabel=label)
    axes[1].set(ylabel="t-statistic", xlabel="Signal category")
    axes[1].set_xticks(ticks, [c.replace(" and ", "\nand ") for c in CATEGORIES], fontsize=8)
    axes[1].legend()
    common.save_figure(figure, name)


def main() -> None:
    """Run the sorts and save the tables and the figure."""
    scale = common.parse_scale(__doc__)
    load = common.panel_loader(scale)
    daily, dates, days, sizes, names = [], [], [], [], []
    for month in common.prediction_months():
        panel = load(month)
        sizes += list(np.diff(panel["groups"]))
        names += [np.unique(panel["stock"][panel["day"] == d]).size
                  for d in range(panel["dates"].size)]
        daily.append(daily_quintiles(panel))
        dates += list(panel["dates"])
        days.append(panel["dates"].size)
    factors = data_loader.daily_factors(dates)
    print(f"{len(dates)} days from {dates[0]} to {dates[-1]}")
    common.print_table(common.save_table(sample_table(days, sizes, names), "sample"), "Sample")
    gaps = data_loader.universe_gaps(data_loader.sample_months(), scale.size, scale.days)
    common.save_table(gaps, "universe_gaps")
    table = sort_table(np.concatenate(daily), common.month_of_day(days), factors, scale.sampled)
    common.save_table(table, "exp1_all_signals")
    top = table.loc[table["ls_pct"].abs().sort_values(ascending=False).index]
    top = top.groupby("category", sort=False).head(5)
    top = top.assign(order=top["category"].map(list(CATEGORIES).index)).sort_values(
        "order", kind="stable").drop(columns="order")
    common.print_table(common.save_table(top, "exp1_table1_top5"), "Five largest returns by category")
    common.print_table(common.save_table(count_table(table), "exp1_counts"), "Counts")
    plot_signals(table, "ls_pct", "Long-short quintile returns of intraday characteristics",
                 "Return (% per month)", "exp1_figure2")


if __name__ == "__main__":
    main()
