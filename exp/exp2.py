"""Fama-MacBeth regressions of raw and cost-adjusted returns (Tables 2, 3 and IA4).

Run from the repository root: ``python -m exp.exp2 [--full]``.
"""

import numpy as np
import pandas as pd

from exp import common
from exp.exp1 import plot_signals
from src import config as cfg
from src import regressions
from src.characteristics import CATEGORIES, SIGNAL_CATEGORY, SIGNALS
from src.paper_values import signal_values

SPECIFICATIONS = ("raw", "raw_controls", "net", "net_controls")
# Sections 4.2 and 4.3
PAPER_COUNTS = {"raw beyond Bonferroni": 127, "raw_controls beyond Bonferroni": 136,
                "raw_controls |t| > 10": 88, "raw mean adjusted R2 (%)": 0.46,
                "raw_controls mean adjusted R2 (%)": 3.12, "significant sign flips with controls": 19,
                "net_controls beyond Bonferroni": 137, "beyond Bonferroni raw and net": 125,
                "median compression ratio": 0.71, "compression ratio, first quartile": 0.48,
                "compression ratio, third quartile": 0.81}


def monthly_slopes(panel: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Slopes and adjusted R2 (interval, signal) of one month in the four specifications."""
    ret, cost = panel["ret"][:, 0].astype(np.float64), panel["cost"].astype(np.float64)
    use = np.isfinite(ret) & np.isfinite(cost)
    interval = np.repeat(np.arange(panel["groups"].size - 1), np.diff(panel["groups"]))[use]
    groups = np.append(0, np.cumsum(np.bincount(interval, minlength=panel["groups"].size - 1)))
    x = np.nan_to_num(panel["x"][use], nan=0.5)  # missing characteristics have rank 0.5
    y = np.column_stack([ret[use], regressions.cost_adjusted_return(ret[use], cost[use])])
    controls = np.array([SIGNALS.index(c) for c in cfg.CONTROLS], np.int64)
    out = {}
    for suffix, columns in (("", controls[:0]), ("_controls", controls)):
        slope, fit = regressions.cross_sectional_slopes(x, y, groups, columns)
        for e, name in enumerate(("raw", "net")):
            out[name + suffix] = slope[:, :, e], fit[:, :, e]
    return out


def coefficient_table(parts: list[dict], bar: np.ndarray) -> pd.DataFrame:
    """Coefficients, t-statistics and R2 of every signal in the four specifications."""
    paper = signal_values()
    rows = [{"category": SIGNAL_CATEGORY[s], "signal": s} for s in SIGNALS]
    for name in SPECIFICATIONS:
        slope, fit = (np.concatenate([p[name][i] for p in parts]) for i in range(2))
        for row, summary in zip(rows, regressions.summarize_slopes(slope, fit, bar)):
            row.update({f"{name}_coef": summary["coef_pct"], f"{name}_t": summary["t"],
                        f"{name}_r2": summary["adj_r2_pct"], f"{name}_intervals": summary["intervals"],
                        f"paper_{name}": paper[row["signal"]][name]})
    for row in rows:
        # a signal that nearly duplicates a control has a slope in a few intervals only
        row["identified_share"] = row["raw_controls_intervals"] / max(row["raw_intervals"], 1)
        for name in ("raw_controls", "net_controls"):
            row[f"{name}_coef_all"] = row[f"{name}_coef"]
            if row["identified_share"] < cfg.MIN_IDENTIFIED_SHARE:
                row.update({f"{name}_{part}": np.nan for part in ("coef", "t", "r2")})
        for suffix in ("", "_controls"):
            row[f"compression{suffix}"] = regressions.compression_ratio(
                row[f"net{suffix}_coef"], row[f"raw{suffix}_coef"], row[f"raw{suffix}_t"])
    return common.add_verdicts(pd.DataFrame(rows), {f"{s}_coef": f"paper_{s}" for s in SPECIFICATIONS})


def count_table(table: pd.DataFrame) -> pd.DataFrame:
    """Aggregate findings next to the paper's."""
    beyond = {s: table[f"{s}_t"].abs() > cfg.BONFERRONI_T for s in SPECIFICATIONS}
    flips = (beyond["raw"] & beyond["raw_controls"]
             & (np.sign(table["raw_coef"]) != np.sign(table["raw_controls_coef"])))
    ratio = table["compression_controls"].dropna()
    values = (beyond["raw"].sum(), beyond["raw_controls"].sum(),
              (table["raw_controls_t"].abs() > 10).sum(), table["raw_r2"].mean(),
              table["raw_controls_r2"].mean(), flips.sum(), beyond["net_controls"].sum(),
              (beyond["raw_controls"] & beyond["net_controls"]).sum(), ratio.median(),
              ratio.quantile(0.25), ratio.quantile(0.75))
    rows = [{"statistic": k, "replication": float(v), "paper": p}
            for (k, p), v in zip(PAPER_COUNTS.items(), values, strict=True)]
    for name in SPECIFICATIONS:
        pair = table[[f"{name}_coef", f"paper_{name}"]].dropna()
        rows.append({"statistic": f"correlation of {name} coefficients with the paper's",
                     "replication": float(np.corrcoef(pair.to_numpy().T)[0, 1]), "paper": np.nan})
    for name in ("raw_controls", "net_controls"):
        pair = table[[f"{name}_coef_all", f"paper_{name}"]].dropna()
        rows.append({"statistic": f"the same for {name}, unidentified coefficients included",
                     "replication": float(np.corrcoef(pair.to_numpy().T)[0, 1]), "paper": np.nan})
    rows.append({"statistic": "signals not identified with controls",
                 "replication": float(table["raw_controls_coef"].isna().sum()), "paper": np.nan})
    return common.add_verdicts(pd.DataFrame(rows), {"replication": "paper"})


def top_table(table: pd.DataFrame, name: str) -> pd.DataFrame:
    """Five signals per category with the largest absolute coefficient with controls."""
    column = f"{name}_controls_coef"
    order = table.loc[table[column].abs().sort_values(ascending=False).index]
    top = order.groupby("category", sort=False).head(5)
    rank = top["category"].map(list(CATEGORIES).index)
    columns = ["category", "signal", f"{name}_coef", f"{name}_t", f"{name}_r2", column,
               f"{name}_controls_t", f"{name}_controls_r2", f"paper_{name}", f"paper_{name}_controls",
               f"verdict_{name}_coef", f"verdict_{column}"]
    if name == "net":
        columns += ["compression", "compression_controls"]
    return top.assign(rank=rank).sort_values("rank", kind="stable")[columns]


def main() -> None:
    """Run the regressions and save the tables and figures."""
    scale = common.parse_scale(__doc__)
    load = common.panel_loader(scale)
    parts, bars = [], []
    for month in common.prediction_months():
        panel = load(month)
        parts.append(monthly_slopes(panel))
        bars.append(panel["bar"][panel["groups"][:-1]])
    table = coefficient_table(parts, np.concatenate(bars))
    common.save_table(table, "exp2_all_signals")
    common.print_table(common.save_table(top_table(table, "raw"), "exp2_table2_top5"), "Raw returns")
    common.print_table(common.save_table(top_table(table, "net"), "exp2_table3_top5"),
                       "Cost-adjusted returns")
    common.print_table(common.save_table(count_table(table), "exp2_counts"), "Counts")
    for name, text in (("raw", "raw returns"), ("net", "cost-adjusted returns")):
        for suffix, detail in (("", "without controls"), ("_controls", "with controls")):
            shown = table.rename(columns={f"{name}{suffix}_t": "t"})
            plot_signals(shown, f"{name}{suffix}_coef", f"Fama-MacBeth coefficients, {text}, {detail}",
                         "Coefficient (% per month)", f"exp2_coefficients_{name}{suffix}")


if __name__ == "__main__":
    main()
