"""Sensitivity of the random forest to the minimum number of rows per leaf.

The paper fixes the number of trees, the depths and the candidate features, but no leaf size.
Forests are estimated on the 12 months before the validation month and evaluated on the test years
of ``exp.training_rows``. Run from the repository root: ``python -m exp.forest_leaf``.
"""

import argparse

import numpy as np
import pandas as pd

from data import data_loader
from exp import common
from src import config as cfg
from src import forecasting, models


def rows_of_year(year: int, months: list[str], load: forecasting.Loader) -> list[dict[str, object]]:
    """Accuracy and returns of one test year for every leaf size, at the smaller tree depth."""
    target = forecasting.TUNING_TARGET
    first = months.index(f"{year}-01")
    train = [load(m) for m in months[first - 1 - cfg.TRAIN_MONTHS: first - 1]]
    test = [load(m) for m in months[first: first + 12]]
    x, x_new = (np.concatenate([forecasting.predictor_matrix(p) for p in part])
                for part in (train, test))
    observed = np.all([np.isfinite(forecasting.predictor_matrix(p)).any(axis=0) for p in train], axis=0)
    x, x_new = (np.nan_to_num(part[:, observed], nan=0.5) for part in (x, x_new))
    y = np.concatenate([forecasting.target_return(p, target) for p in train]).astype(float)
    known = np.isfinite(y)
    rows = []
    for leaf in cfg.RF_LEAF_CHECK:
        forecast = models.forest_forecast(x[known], y[known], x_new, min(cfg.RF_DEPTH),
                                          cfg.RF_TREES_RUN, leaf)
        print(year, leaf, flush=True)
        rows += [{"year": year, "min_leaf": leaf, **row}
                 for row in common.forecast_statistics(test, {"RF": forecast}, target)]
    return rows


def main() -> None:
    """Average the statistics over the test years and save one row per leaf size."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    months, load = data_loader.sample_months(), common.panel_loader(common.RUN)
    table = pd.DataFrame([row for year in cfg.TRAINING_CHECK_YEARS
                          for row in rows_of_year(year, months, load)])
    mean = table.groupby(["statistic", "min_leaf"], sort=False).agg(
        replication=("replication", "mean"), paper=("paper", "first")).reset_index()
    common.print_table(common.save_table(mean, "forest_leaf"), "Rows per leaf")


if __name__ == "__main__":
    main()
