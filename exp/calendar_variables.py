"""Effect of the 13 calendar variables on the five-minute forecasts.

With few sampled days per month, weekday and month-end indicators can identify single training
days. The models are estimated without the calendar variables on the 12 training months before
several test years, with the settings that ``exp.exp3`` chose, and compared with its forecasts.
Run from the repository root: ``python -m exp.calendar_variables``.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from data import data_loader
from exp import common
from exp.training_rows import rows_of_year
from src import config as cfg
from src import forecasting
from src.forecasting import Loader


def without_calendar(load: Loader) -> Loader:
    """Loader whose calendar variables are missing, which keeps them out of every model."""
    def masked(month: str) -> dict[str, np.ndarray]:
        panel = load(month)
        return {**panel, "calendar": np.full_like(panel["calendar"], np.nan)}
    return masked


def main() -> None:
    """Compare both predictor sets over all test years and save the averages."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    months, load = data_loader.sample_months(), common.panel_loader(common.RUN)
    target = forecasting.TUNING_TARGET
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for year in cfg.TRAINING_CHECK_YEARS:
            reduced = rows_of_year(year, cfg.TRAIN_MONTHS, months, without_calendar(load), Path(folder))
            first = months.index(f"{year}-01")
            test = months[first: first + 12]
            stored = forecasting.load_forecasts(common.forecast_folder(common.RUN), target, test)
            baseline = common.forecast_statistics(
                [load(m) for m in test], {n: stored[n] for n in cfg.UNIVERSE_CHECK_MODELS}, target)
            rows += [{**row, "predictors": "without_calendar"} for row in reduced]
            rows += [{**row, "year": year, "predictors": "with_calendar"} for row in baseline]
    table = pd.DataFrame(rows)
    wide = table.pivot_table(index="statistic", columns="predictors", values="replication", sort=False)
    wide["years_improved"] = (table.pivot_table(index=["statistic", "year"], columns="predictors",
                                                values="replication")
                              .diff(axis=1)["without_calendar"].gt(0).groupby("statistic").sum())
    wide["paper"] = table.groupby("statistic")["paper"].first()
    common.print_table(common.save_table(wide.reset_index(), "calendar_variables"),
                       "With and without calendar variables")


if __name__ == "__main__":
    main()
