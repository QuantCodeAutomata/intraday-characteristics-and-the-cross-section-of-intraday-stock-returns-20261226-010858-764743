"""Sign strategy of GBT within terciles of conditioning variables (Tables 7 to 11).

Run from the repository root: ``python -m exp.exp5 [--full]``.
"""

import numpy as np
import pandas as pd

from data import data_loader
from exp import common
from src import config as cfg
from src import evaluation, inference, portfolio
from src.characteristics import SIGNALS
from src.paper_values import conditional_values

RELEASE_GROUPS = 3  # no release, day before, release day
LEG_VARIABLES = (*cfg.DIRECTION_SIGNALS, *cfg.RETAIL_SIGNALS)  # legs are reported separately
METRICS = ("R2", "short", "long", "LS")
Groups = dict[str, np.ndarray]


def channel_of() -> dict[str, str]:
    """Economic channel of every conditioning variable, in reporting order."""
    groups = (("Information", (*cfg.INFORMATION_SIGNALS, *cfg.INFORMATION_MEASURES)),
              ("Inventory", (*cfg.INVENTORY_SIGNALS, *cfg.INVENTORY_MEASURES)),
              ("Direction", cfg.DIRECTION_SIGNALS),
              ("Attention", (*cfg.ATTENTION_SIGNALS, "Release")),
              ("Arbitrage costs", cfg.ARBITRAGE_SIGNALS), ("Retail flow", cfg.RETAIL_SIGNALS))
    return {name: channel for channel, names in groups for name in names}


def conditioning_groups(panel: dict[str, np.ndarray], measures: dict[str, np.ndarray],
                        release: np.ndarray) -> Groups:
    """Group of every panel row for every conditioning variable, -1 if the value is missing.

    Terciles are formed in every cross-section on the value at the forecast time.

    Args:
        panel: Prediction panel of a month.
        measures: Published measures (stock, day) of the month, lagged by one day.
        release: Output of ``data_loader.release_groups``.
    """
    stock, day = panel["stock"].astype(int), panel["day"].astype(int)
    values = {name: panel["x"][:, SIGNALS.index(name)].astype(np.float64)
              for name in channel_of() if name in SIGNALS}
    values.update({name: measures[name][stock, day]
                   for name in (*cfg.INFORMATION_MEASURES, *cfg.INVENTORY_MEASURES)})
    groups = {name: portfolio.assign_buckets(v, panel["groups"], cfg.TERCILES, cfg.SEED)
              for name, v in values.items()}
    event = release[stock, day]
    groups["Release"] = np.where(event < RELEASE_GROUPS, event, -1).astype(np.int8)
    return groups


def conditional_tracks(target: str, scale: common.Scale) -> tuple[dict[str, evaluation.Track], np.ndarray]:
    """Tracks of the GBT forecasts within the groups of every conditioning variable.

    Returns:
        Joined tracks by variable and the position of the month of every day.
    """
    measures = data_loader.daily_measures(common.prediction_months(), scale.stocks, scale.days)
    parts: dict[str, list[evaluation.Track]] = {}
    days = []
    for month, panel, forecasts in common.monthly_forecasts(target, scale):
        release = data_loader.release_groups(month, scale.stocks, scale.days)
        for name, group in conditioning_groups(panel, measures[month], release).items():
            count = RELEASE_GROUPS if name == "Release" else cfg.TERCILES
            parts.setdefault(name, []).append(
                evaluation.forecast_track(panel, forecasts["GBT"], target, group, count))
        days.append(panel["dates"].size)
    return {k: evaluation.join_tracks(v) for k, v in parts.items()}, common.month_of_day(days)


def conditional_rows(name: str, track: evaluation.Track, month: np.ndarray, sampled: bool
                     ) -> list[dict[str, object]]:
    """R2 and net returns by group and the difference between the last and the first group.

    Months in which a group has no observation are left out: the published measures cover
    parts of the sample, and a sampled month may contain no earnings release.
    """
    r2_months = evaluation.monthly_r2(track, month)
    kept = np.isfinite(r2_months).all(axis=1)
    days = kept[month]
    if not kept.any():
        return []
    r2 = evaluation.r2_by_group({k: track[k][days] for k in ("sse", "sst")})
    difference_t = inference.newey_west_mean((r2_months[:, -1] - r2_months[:, 0])[kept],
                                             cfg.MONTHLY_NW_LAGS)[1]
    base = {"variable": name, "months": int(kept.sum())}
    rows = [{**base, "metric": "R2", **{f"T{g + 1}": r2[g] for g in range(len(r2))},
             "T3-T1": r2[-1] - r2[0], "T3-T1_t": difference_t}]
    monthly, _ = evaluation.monthly_legs(track, month, sampled)
    for k, leg in enumerate(METRICS[1:]):
        if leg != "LS" and name not in LEG_VARIABLES:
            continue
        returns = monthly[kept][:, :, k]
        mean, t = inference.newey_west_mean(returns[:, -1] - returns[:, 0], cfg.MONTHLY_NW_LAGS)
        rows.append({**base, "metric": leg, **{f"T{g + 1}": 100 * returns[:, g].mean()
                                               for g in range(returns.shape[1])},
                     "T3-T1": 100 * mean, "T3-T1_t": t})
    return rows


def conditional_table(target: str, scale: common.Scale) -> pd.DataFrame:
    """Conditional results of all variables for one target."""
    tracks, month = conditional_tracks(target, scale)
    channels = channel_of()
    rows = [{"target": target, "channel": channels[name], **row} for name in channels
            for row in conditional_rows(name, tracks[name], month, scale.sampled)]
    return pd.DataFrame(rows)


def paper_variable(name: str) -> str:
    """Label of a conditioning variable in ``paper_values``."""
    return name.replace("(", "_").replace(")", "")


def with_paper(table: pd.DataFrame) -> pd.DataFrame:
    """Add the paper's values (terciles only at five minutes) and the verdicts."""
    paper = conditional_values()
    out = table.copy()
    keys = [(paper_variable(v), m) for v, m in zip(out["variable"], out["metric"])]
    horizon = [int(t[-1]) for t in out["target"]]
    for group in ("T1", "T2", "T3"):
        out[f"paper_{group}"] = [paper[k][group] if h == 1 else np.nan for k, h in zip(keys, horizon)]
    out["paper_T3-T1"] = [paper[k][f"d{h}"] for k, h in zip(keys, horizon)]
    return common.add_verdicts(out, {"T3-T1": "paper_T3-T1"})


def plot_differentials(table: pd.DataFrame, name: str, title: str) -> None:
    """Differences between the extreme groups in net return next to the paper's."""
    shown = table[table["metric"] == "LS"]
    position = np.arange(len(shown))
    figure, axis = common.plt.subplots(figsize=(12, 5))
    axis.bar(position - 0.2, shown["T3-T1"], 0.4, label="Replication")
    axis.bar(position + 0.2, shown["paper_T3-T1"], 0.4, label="Paper")
    axis.axhline(0, color="black", linewidth=0.7)
    axis.set_xticks(position, shown["variable"], rotation=75, ha="right", fontsize=8)
    axis.set(title=title, xlabel="Conditioning variable", ylabel="T3 - T1, net L+S (% per month)")
    axis.legend()
    common.save_figure(figure, name)


def main() -> None:
    """Run the conditional sorts at every horizon and save the tables and the figure."""
    scale = common.parse_scale(__doc__)
    targets = tuple(f"trade{h}" for h in scale.horizons)
    common.compute_forecasts(targets, scale)
    table = with_paper(pd.concat([conditional_table(t, scale) for t in targets], ignore_index=True))
    five_minutes = table[table["target"] == targets[0]]
    common.save_table(table, "exp5_conditional")
    common.print_table(five_minutes, "Tables 7 to 11, five minutes")
    plot_differentials(five_minutes, "exp5_differentials",
                       "Conditional sorts of the GBT sign strategy, five minutes")


if __name__ == "__main__":
    main()
