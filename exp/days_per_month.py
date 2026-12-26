"""Effect of the number of sampled days per month on the significance of the sorts.

The sorts on all characteristics are repeated with the first one, two and three sampled days of
every month; returns are scaled to a month of 21 days in each case.
Run from the repository root: ``python -m exp.days_per_month``.
"""

import argparse

import numpy as np
import pandas as pd

from data import data_loader
from exp import common
from exp.exp1 import count_table, daily_quintiles, sort_table
from src import config as cfg


def main() -> None:
    """Count significant characteristics for every number of days and save the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    blocks, dates = [], []
    for month in common.prediction_months():
        panel = data_loader.load_panel(month, cfg.UNIVERSE_SIZE_RUN, cfg.DAYS_PER_MONTH_RUN)
        blocks.append(daily_quintiles(panel))
        dates.append(list(panel["dates"]))
    columns = {}
    for length in range(1, cfg.DAYS_PER_MONTH_RUN + 1):
        kept = [d[:length] for d in dates]
        table = sort_table(np.concatenate([b[:length] for b in blocks]),
                           common.month_of_day([len(d) for d in kept]),
                           data_loader.daily_factors([day for d in kept for day in d]), True)
        counts = count_table(table).set_index("statistic")
        columns[f"days{length}"] = counts["replication"]
        columns[f"days{length}"].loc["median |t|"] = table["t"].abs().median()
        paper = counts["paper"]
        paper.loc["median |t|"] = table["paper_t"].abs().median()
    result = pd.DataFrame(columns).assign(paper=paper).reset_index()
    common.print_table(common.save_table(result, "days_per_month"), "Days per month")


if __name__ == "__main__":
    main()
