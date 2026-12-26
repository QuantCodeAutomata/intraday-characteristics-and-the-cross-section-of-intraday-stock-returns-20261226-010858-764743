"""One-second execution latency and midquote returns (Tables 13, 14 and 15).

Run from the repository root: ``python -m exp.exp6 [--full]``.
"""

import numpy as np
import pandas as pd

from exp import common
from exp.exp3 import performance_table, plot_horizons
from exp.exp5 import conditional_table, paper_variable, plot_differentials
from src.paper_values import midquote_conditional_values, model_values

BASELINE = "trade1"
LATENCY = "late1"
COMPARED = ("r2", "hl", "ls")  # accuracy, gross and net return


def latency_table(baseline: pd.DataFrame, delayed: pd.DataFrame) -> pd.DataFrame:
    """Changes in accuracy and returns caused by entering one second after the forecast."""
    paper = model_values()
    left, right = baseline.set_index("model"), delayed.set_index("model")
    rows = []
    for model in left.index:
        row = {"model": model}
        for column, metric in zip(COMPARED, ("R2", "HL", "LS")):
            row[f"{column}_immediate"] = left.loc[model, column]
            row[f"{column}_delayed"] = right.loc[model, column]
            row[f"{column}_change"] = right.loc[model, column] - left.loc[model, column]
            row[f"paper_{column}_change"] = (paper[("latency_1", metric)][model]
                                             - paper[("trade_1", metric)][model])
        rows.append(row)
    return pd.DataFrame(rows)


def midquote_conditional(targets: tuple[str, ...], scale: common.Scale) -> pd.DataFrame:
    """Conditional sorts on midquote returns; the paper's values cover five minutes."""
    table = pd.concat([conditional_table(t, scale) for t in targets], ignore_index=True)
    paper = midquote_conditional_values()
    table["paper_T3-T1"] = [
        paper[(paper_variable(v), m)] if t == targets[0] else np.nan
        for v, m, t in zip(table["variable"], table["metric"], table["target"])]
    return common.add_verdicts(table, {"T3-T1": "paper_T3-T1"})


def main() -> None:
    """Re-estimate the models on both return definitions and save the tables and figures."""
    scale = common.parse_scale(__doc__)
    targets = tuple(f"mid{h}" for h in scale.horizons)
    common.compute_forecasts((BASELINE, LATENCY, *targets), scale)
    tables = {}
    for target, label in ((BASELINE, "trade_1"), (LATENCY, "latency_1"),
                          *((t, f"mid_{t[3:]}") for t in targets)):
        tracks, month, _ = common.model_tracks(target, scale)
        tables[target] = performance_table(target, label, tracks, month, scale.sampled)
    latency = latency_table(tables[BASELINE], tables[LATENCY])
    midquote = pd.concat([tables[t] for t in targets], ignore_index=True)
    conditional = midquote_conditional(targets, scale)
    five_minutes = conditional[conditional["target"] == targets[0]]
    common.print_table(common.save_table(tables[LATENCY], "exp6_latency_performance"), "Table 13")
    common.print_table(common.save_table(latency, "exp6_latency_change"), "Effect of the delay")
    common.print_table(common.save_table(midquote, "exp6_midquote_performance"), "Table 14")
    common.save_table(conditional, "exp6_midquote_conditional")
    common.print_table(five_minutes, "Table 15")
    plot_horizons(midquote, "exp6_horizons", "Midquote returns")
    plot_differentials(five_minutes, "exp6_differentials",
                       "Conditional sorts on midquote returns, five minutes")


if __name__ == "__main__":
    main()
