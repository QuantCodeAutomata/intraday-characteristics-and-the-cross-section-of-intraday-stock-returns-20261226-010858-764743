"""Machine learning forecasts at 5 to 30 minutes (Tables 4, 5, 6 and 12 and Figure 5).

Run from the repository root: ``python -m exp.exp3 [--full]``.
"""

import numpy as np
import pandas as pd

from data import data_loader
from exp import common
from src import config as cfg
from src import evaluation, inference, portfolio
from src.models import ALL_FORECASTS
from src.paper_values import model_values

TARGETS = tuple(f"trade{h}" for h in cfg.HORIZONS)


def performance_row(track: evaluation.Track, benchmark: evaluation.Track, month: np.ndarray,
                    sampled: bool) -> dict[str, float]:
    """Accuracy, gross quintile returns and net sign-strategy returns of one model.

    Args:
        track: Track of the model.
        benchmark: Track of the linear median ensemble for the Diebold-Mariano test.
        month: Position of the month of every day.
        sampled: See ``portfolio.monthly_returns``.
    """
    row = {"r2": evaluation.r2_by_group(track)[0],
           "dm_t": inference.diebold_mariano(benchmark["sse"][:, 0], track["sse"][:, 0])}
    monthly = portfolio.monthly_returns(track["quintiles"], month, sampled)
    daily = np.expm1(track["quintiles"])
    for q in range(cfg.QUINTILES):
        row[f"q{q + 1}"] = 100 * float(monthly[:, q].mean())
    spread = inference.return_summary(monthly[:, -1] - monthly[:, 0], daily[:, -1] - daily[:, 0])
    row.update({"hl": spread["mean_pct"], "hl_t": spread["t"], "hl_sharpe": spread["sharpe"],
                "hl_sharpe_daily": spread["sharpe_daily"]})
    monthly_legs, daily_legs = evaluation.monthly_legs(track, month, sampled)
    for k, leg in enumerate(("short", "long", "ls")):
        summary = inference.return_summary(monthly_legs[:, 0, k], daily_legs[:, 0, k])
        row.update({leg: summary["mean_pct"], f"{leg}_t": summary["t"],
                    f"{leg}_sharpe": summary["sharpe"], f"{leg}_sharpe_daily": summary["sharpe_daily"]})
    return row


def performance_table(target: str, paper_name: str, tracks: dict[str, evaluation.Track],
                      month: np.ndarray, sampled: bool) -> pd.DataFrame:
    """Performance of all forecasts of one target next to the paper's values.

    Args:
        target: Key of ``forecasting.TARGETS``.
        paper_name: Row label of the target in ``paper_values.MODEL_TABLE``.
        tracks: Output of ``common.model_tracks``.
        month: Position of the month of every day.
        sampled: See ``portfolio.monthly_returns``.
    """
    paper = model_values()
    rows = []
    for model in ALL_FORECASTS:
        row = {"target": target, "model": model,
               **performance_row(tracks[model], tracks["LMED"], month, sampled)}
        for column, metric in (("r2", "R2"), ("hl", "HL"), ("ls", "LS")):
            row[f"paper_{column}"] = paper[(paper_name, metric)][model]
        rows.append(row)
    return common.add_verdicts(pd.DataFrame(rows), {c: f"paper_{c}" for c in ("r2", "hl", "ls")})


def alpha_table(target: str, tracks: dict[str, evaluation.Track], month: np.ndarray,
                factors: np.ndarray, sampled: bool) -> pd.DataFrame:
    """Six-factor regressions of the monthly net returns of the sign strategy."""
    monthly_factors = portfolio.monthly_returns(np.log1p(factors), month, sampled)
    rows = []
    for model in ALL_FORECASTS:
        returns = evaluation.monthly_legs(tracks[model], month, sampled)[0][:, 0, 2]
        rows.append({"target": target, "model": model, "ls": 100 * returns.mean(),
                     **inference.factor_alpha(returns, monthly_factors, cfg.FACTORS)})
    return pd.DataFrame(rows)


def plot_cumulative(tracks: dict[str, evaluation.Track], month: np.ndarray, sampled: bool) -> None:
    """Cumulative log net return of every model with recessions shaded, as in Figure 5."""
    labels = pd.PeriodIndex(common.prediction_months(), freq="M").to_timestamp()
    figure, axis = common.plt.subplots(figsize=(11, 6))
    colours = common.plt.get_cmap("tab20").colors
    for colour, model in zip(colours, ALL_FORECASTS):
        returns = evaluation.monthly_legs(tracks[model], month, sampled)[0][:, 0, 2]
        axis.plot(labels, np.cumsum(np.log1p(returns)), color=colour, label=model,
                  linewidth=2.2 if model.endswith("MED") else 1.1)
    for first, last in cfg.RECESSIONS:
        axis.axvspan(pd.Timestamp(first), pd.Period(last, "M").end_time, color="grey", alpha=0.3)
    axis.set(title="Sign strategy net of effective spreads, five-minute horizon",
             xlabel="Month", ylabel="Cumulative log return")
    axis.legend(ncol=4, fontsize=8)
    common.save_figure(figure, "exp3_figure5")


def plot_horizons(table: pd.DataFrame, name: str, title: str) -> None:
    """R2 and net return by horizon for selected models."""
    figure, axes = common.plt.subplots(1, 3, figsize=(14, 4))
    minutes = 5 * np.array(cfg.HORIZONS)
    for model in ("AR1", "LMED", "RF", "GBT", "NLMED", "MED"):
        rows = table[table["model"] == model]
        for axis, column in zip(axes, ("r2", "hl", "ls")):
            axis.plot(minutes[: len(rows)], rows[column], marker="o", label=model)
    for axis, label in zip(axes, ("Out-of-sample R2 (%)", "Gross H-L (% per month)",
                                  "Net L+S (% per month)")):
        axis.axhline(0, color="black", linewidth=0.7)
        axis.set(title=label, xlabel="Horizon (minutes)", ylabel=label)
    axes[0].legend(fontsize=8)
    figure.suptitle(title)
    common.save_figure(figure, name)


def main() -> None:
    """Forecast every horizon and save the tables and figures."""
    scale = common.parse_scale(__doc__)
    common.compute_forecasts(TARGETS, scale)
    tables, alphas = [], []
    for target in TARGETS:
        tracks, month, dates = common.model_tracks(target, scale)
        tables.append(performance_table(target, f"trade_{target[5:]}", tracks, month, scale.sampled))
        alphas.append(alpha_table(target, tracks, month, data_loader.daily_factors(dates),
                                  scale.sampled))
        if target == TARGETS[0]:
            plot_cumulative(tracks, month, scale.sampled)
    table, alpha = pd.concat(tables, ignore_index=True), pd.concat(alphas, ignore_index=True)
    paper = model_values()[("trade_1", "alpha")]
    alpha["paper_alpha"] = [paper[m] if t == TARGETS[0] else np.nan
                            for m, t in zip(alpha["model"], alpha["target"])]
    alpha = common.add_verdicts(alpha, {"alpha_pct": "paper_alpha"})
    common.print_table(common.save_table(table, "exp3_performance"), "Tables 4 to 6")
    common.print_table(common.save_table(alpha, "exp3_alphas"), "Table 12")
    plot_horizons(table, "exp3_horizons", "Transaction-price returns")


if __name__ == "__main__":
    main()
