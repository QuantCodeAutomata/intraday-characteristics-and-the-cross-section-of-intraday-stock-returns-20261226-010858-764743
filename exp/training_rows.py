"""Effect of the number of training rows on the five-minute forecasts.

Models are estimated on 6, 12 and 24 training months before the same test years, with the
settings that ``exp.exp3`` chose for the same test years. Run from the repository root: ``python -m exp.training_rows``.
"""

import argparse
import tempfile
from pathlib import Path

import pandas as pd

from data import data_loader
from exp import common
from src import config as cfg
from src import forecasting


def rows_of_year(year: int, length: int, months: list[str], load: forecasting.Loader,
                 folder: Path) -> list[dict[str, object]]:
    """Accuracy and returns of one test year after estimation on ``length`` training months."""
    target = forecasting.TUNING_TARGET
    first = months.index(f"{year}-01")
    train, valid, test = months[first - 1 - length: first - 1], months[first - 1], months[first: first + 12]
    print(length, forecasting.run_window(
        (train, valid, test), target, load, folder, cfg.NN_SEEDS_RUN, cfg.RF_TREES_RUN,
        0, True, cfg.UNIVERSE_CHECK_MODELS, common.forecast_folder(common.RUN)), flush=True)
    training_rows = sum(load(m)["bar"].size for m in train)
    forecasts = forecasting.load_forecasts(folder, target, test)
    return [{"year": year, "training_months": length, "training_rows": training_rows, **row}
            for row in common.forecast_statistics([load(m) for m in test], forecasts, target)]


def main() -> None:
    """Compare the training lengths over all test years and save the averages."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    months, load = data_loader.sample_months(), common.panel_loader(common.RUN)
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for length in cfg.TRAINING_LENGTHS:
            for year in cfg.TRAINING_CHECK_YEARS:
                rows += rows_of_year(year, length, months, load, Path(folder) / str(length))
    table = pd.DataFrame(rows)
    mean = table.groupby(["statistic", "training_months"], sort=False).agg(
        training_rows=("training_rows", "mean"), replication=("replication", "mean"),
        paper=("paper", "first")).reset_index()
    common.save_table(table, "training_rows_by_year")
    common.print_table(common.save_table(mean, "training_rows"), "Training months")


if __name__ == "__main__":
    main()
