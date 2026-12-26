"""GBT signal importance and performance by time of day (Figures 6 to 11).

Run from the repository root: ``python -m exp.exp4 [--full]``.
"""

import numpy as np
import pandas as pd

from data import data_loader
from exp import common
from src import config as cfg
from src import evaluation, forecasting, inference
from src.characteristics import CATEGORIES, PREDICTORS, SIGNAL_CATEGORY

SESSIONS = tuple(forecasting.SESSIONS)
LAST_CATEGORY = tuple(CATEGORIES)[-1]  # the calendar variables belong to the seasonality group
# Figure 8, Figure 10 and Section 6.1
PAPER_CATEGORY = {"Past Returns": 24.3, "Quoted Depth": 21.0, "Order Flow": 14.1,
                  "Seasonality and Calendar": 11.3, "Liquidity": 6.3, "Intraday Risk": 5.8,
                  "Off-Exchange and Odd Lots": 5.5, "Realized and Systematic": 4.3,
                  "Spreads": 4.2, "Trading Activity": 3.7}
PAPER_HALF_HOURS = {"r2": (0.95, 1.08, 1.11, 1.36, 1.42, 1.46, 1.53, 1.48, 1.31, 1.49, 1.16, 1.04),
                    "ls": (2.63, 2.03, 1.50, 1.72, 1.32, 1.48, 1.39, 1.52, 1.47, 1.81, 1.74, 2.56),
                    "sharpe": (2.86, 2.85, 2.92, 3.58, 2.75, 3.06, 3.08, 3.36, 3.37, 4.06, 4.36, 4.40)}
PAPER_TOP = {10: 35.0, 50: 70.0}  # cumulative shares in percent, Section 6.1


def shap_sums(scale: common.Scale) -> tuple[np.ndarray, list[str]]:
    """Observation-weighted absolute SHAP sums (month, day or session, predictor) and the months."""
    load = common.panel_loader(scale)
    sums, months = [], []
    for _, _, test_months in forecasting.windows(data_loader.sample_months(), scale.retrain):
        path = common.forecast_folder(scale) / f"{forecasting.TUNING_TARGET}_{test_months[0]}.npz"
        with np.load(path) as stored:
            values, rows = stored["shap"], stored["shap_rows"]
        for k, month in enumerate(test_months):
            bar = load(month)["bar"]
            observed = [bar.size] + [((bar >= lo) & (bar <= hi)).sum()
                                     for lo, hi in forecasting.SESSIONS.values()]
            sums.append(values[k] / rows[k][:, None] * np.array(observed)[:, None])
            months.append(month)
    return np.stack(sums), months


def category_of(name: str) -> str:
    """Signal category of a predictor."""
    return SIGNAL_CATEGORY.get(name, LAST_CATEGORY)


def importance_table(sums: np.ndarray) -> pd.DataFrame:
    """Shares in percent of every predictor over the day and in each session, and its ranks."""
    total = sums.sum(axis=0)
    shares = 100 * total / total.sum(axis=1, keepdims=True)
    table = pd.DataFrame({"category": [category_of(p) for p in PREDICTORS], "signal": PREDICTORS,
                          "share": shares[0]})
    for k, session in enumerate(SESSIONS, start=1):
        table[f"share_{session}"] = shares[k]
        table[f"rank_{session}"] = pd.Series(-shares[k]).rank(method="first").astype(int)
    table = table.sort_values("share", ascending=False, ignore_index=True)
    table.insert(2, "rank", np.arange(1, len(table) + 1))
    table["rank_in_category"] = table.groupby("category").cumcount() + 1
    table["cumulative"] = table["share"].cumsum()
    return table


def yearly_categories(sums: np.ndarray, months: list[str]) -> pd.DataFrame:
    """Category shares in percent within each calendar year, one column per year (Figure 9)."""
    years = np.array([m[:4] for m in months])
    columns = {}
    for year in np.unique(years):
        total = sums[years == year, 0].sum(axis=0)
        columns[year] = 100 * pd.Series(total / total.sum()).groupby(
            [category_of(p) for p in PREDICTORS]).sum()
    return pd.DataFrame(columns).reindex(list(CATEGORIES))


def half_hour_table(scale: common.Scale) -> pd.DataFrame:
    """R2, net return and Sharpe ratio of the GBT sign strategy by half hour (Figure 10)."""
    count = len(cfg.HALF_HOURS)
    tracks, days = [], []
    for _, panel, forecasts in common.monthly_forecasts(forecasting.TUNING_TARGET, scale):
        # a forecast made at interval t earns the return of interval t + 1
        half_hour = np.floor_divide(panel["bar"] - cfg.FIRST_HALF_HOUR_BAR, 6)
        tracks.append(evaluation.forecast_track(panel, forecasts["GBT"], forecasting.TUNING_TARGET,
                                                np.maximum(half_hour, -1), count))
        days.append(panel["dates"].size)
    track, month = evaluation.join_tracks(tracks), common.month_of_day(days)
    r2 = evaluation.r2_by_group(track)
    monthly, daily = evaluation.monthly_legs(track, month, scale.sampled)
    rows = []
    for k, label in enumerate(cfg.HALF_HOURS):
        summary = inference.return_summary(monthly[:, k, 2], daily[:, k, 2])
        rows.append({"half_hour_ending": label, "r2": r2[k], "ls": summary["mean_pct"],
                     "ls_t": summary["t"], "sharpe": summary["sharpe"],
                     "sharpe_daily": summary["sharpe_daily"],
                     **{f"paper_{c}": v[k] for c, v in PAPER_HALF_HOURS.items()}})
    return common.add_verdicts(pd.DataFrame(rows), {c: f"paper_{c}" for c in PAPER_HALF_HOURS})


def summary_table(table: pd.DataFrame, yearly: pd.DataFrame) -> pd.DataFrame:
    """Concentration, category shares and session overlap next to the paper's values."""
    rows = [{"statistic": f"cumulative share of the top {n} (%)",
             "replication": table["share"].head(n).sum(), "paper": PAPER_TOP.get(n, np.nan)}
            for n in (1, 5, 10, 25, 50)]
    shares = table.groupby("category")["share"].sum()
    rows += [{"statistic": f"category share, {c} (%)", "replication": shares[c], "paper": p}
             for c, p in PAPER_CATEGORY.items()]
    rows += [{"statistic": f"rank of {name}", "replication":
              float(table.loc[table["signal"] == name, "rank"].iloc[0]), "paper": rank}
             for name, rank in (("lagRet1", 1.0), ("BarOfDay", 2.0))]
    top = [set(table.loc[table[f"rank_{s}"] <= cfg.SESSION_SHOWN, "signal"]) for s in SESSIONS]
    rows.append({"statistic": "signals in the top 15 of all three sessions",
                 "replication": float(len(set.intersection(*top))), "paper": 15.0})
    depth = yearly.loc["Quoted Depth"]
    rows += [{"statistic": "largest yearly share of Quoted Depth (%)", "replication": depth.max(),
              "paper": 38.0},
             {"statistic": "year of the largest share of Quoted Depth",
              "replication": float(depth.idxmax()), "paper": 2007.0}]
    assert np.isclose(shares.sum(), 100)
    out = common.add_verdicts(pd.DataFrame(rows), {"replication": "paper"})
    for k in out.index[out["statistic"].str.contains("rank of|year of|signals in")]:
        # ranks, years and counts are exact statements, not magnitudes
        same = out.loc[k, "replication"] == out.loc[k, "paper"]
        out.loc[k, "verdict_replication"] = "reproduced" if same else "not reproduced"
    return out


def plot_importance(table: pd.DataFrame) -> None:
    """Fifty most important signals (Figure 6) and all signals within categories (Figure 7)."""
    colours = {c: f"C{i}" for i, c in enumerate(CATEGORIES)}
    top = table.head(cfg.SHAP_SHOWN)[::-1]
    figure, axis = common.plt.subplots(figsize=(8, 12))
    axis.barh(top["signal"], top["share"], color=[colours[c] for c in top["category"]])
    handles = [common.plt.Rectangle((0, 0), 1, 1, color=colours[c]) for c in CATEGORIES]
    axis.legend(handles, list(CATEGORIES), fontsize=8, loc="lower right")
    axis.set(title="GBT signal importance, 50 largest", xlabel="Share of mean absolute SHAP (%)",
             ylabel="Signal")
    axis.tick_params(axis="y", labelsize=7)
    common.save_figure(figure, "exp4_figure6")
    figure, axes = common.plt.subplots(2, 5, figsize=(22, 13))
    for axis, category in zip(axes.flat, CATEGORIES):
        group = table[(table["category"] == category) & (table["share"] > 0)][::-1]
        axis.barh(group["signal"], group["share"], color=colours[category])
        axis.set(title=category, xscale="log", xlabel="Share (%, log scale)")
        axis.tick_params(axis="y", labelsize=6)
    figure.tight_layout()
    common.save_figure(figure, "exp4_figure7")


def plot_categories(summary: pd.DataFrame, yearly: pd.DataFrame) -> None:
    """Category shares over the sample (Figure 8) and by calendar year (Figure 9)."""
    values = summary.set_index("statistic")
    replication = [values.loc[f"category share, {c} (%)", "replication"] for c in PAPER_CATEGORY]
    position = np.arange(len(PAPER_CATEGORY))
    figure, axis = common.plt.subplots(figsize=(10, 5))
    axis.bar(position - 0.2, replication, 0.4, label="Replication")
    axis.bar(position + 0.2, list(PAPER_CATEGORY.values()), 0.4, label="Paper")
    axis.set_xticks(position, [c.replace(" and ", "\nand ") for c in PAPER_CATEGORY], fontsize=7)
    axis.set(title="Category importance", xlabel="Category", ylabel="Share of mean absolute SHAP (%)")
    axis.legend()
    common.save_figure(figure, "exp4_figure8")
    figure, axis = common.plt.subplots(figsize=(13, 5))
    image = axis.imshow(yearly.to_numpy(), aspect="auto", cmap="Blues")
    for (i, j), value in np.ndenumerate(yearly.to_numpy()):
        axis.text(j, i, f"{value:.0f}" if value > 0 else "", ha="center", va="center", fontsize=8)
    axis.set_xticks(range(yearly.shape[1]), yearly.columns)
    axis.set_yticks(range(yearly.shape[0]), yearly.index)
    axis.set(title="Category importance by year (%)", xlabel="Year", ylabel="Category")
    figure.colorbar(image, label="Share (%)")
    common.save_figure(figure, "exp4_figure9")


def plot_time_of_day(half_hours: pd.DataFrame, table: pd.DataFrame) -> None:
    """Performance by half hour (Figure 10) and the main signals by session (Figure 11)."""
    figure, axes = common.plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    labels = (("r2", "R2 (%)"), ("ls", "Net L+S (% per month)"), ("sharpe", "Sharpe ratio"))
    for axis, (column, label) in zip(axes, labels):
        axis.plot(half_hours["half_hour_ending"], half_hours[column], marker="o", label="Replication")
        axis.plot(half_hours["half_hour_ending"], half_hours[f"paper_{column}"], marker="s",
                  linestyle="--", label="Paper")
        axis.set(ylabel=label)
    axes[0].set(title="GBT sign strategy by time of day")
    axes[0].legend()
    axes[-1].set(xlabel="Half hour ending")
    common.save_figure(figure, "exp4_figure10")
    figure, axes = common.plt.subplots(1, 3, figsize=(16, 5))
    for axis, session in zip(axes, SESSIONS):
        top = table.nlargest(cfg.SESSION_SHOWN, f"share_{session}")[::-1]
        axis.barh(top["signal"], top[f"share_{session}"])
        axis.set(title=session.capitalize(), xlabel="Share of mean absolute SHAP (%)")
        axis.tick_params(axis="y", labelsize=8)
    figure.tight_layout()
    common.save_figure(figure, "exp4_figure11")


def main() -> None:
    """Compute importance and time-of-day tables and save them with the figures."""
    scale = common.parse_scale(__doc__)
    common.compute_forecasts((forecasting.TUNING_TARGET,), scale)
    sums, months = shap_sums(scale)
    table = importance_table(sums)
    yearly = yearly_categories(sums, months)
    summary, half_hours = summary_table(table, yearly), half_hour_table(scale)
    common.save_table(table, "exp4_signal_importance")
    common.print_table(table.head(15), "Most important signals")
    common.print_table(common.save_table(summary, "exp4_summary"), "Importance summary")
    common.print_table(common.save_table(half_hours, "exp4_half_hours"), "Time of day")
    plot_importance(table)
    plot_categories(summary, yearly)
    plot_time_of_day(half_hours, table)


if __name__ == "__main__":
    main()
