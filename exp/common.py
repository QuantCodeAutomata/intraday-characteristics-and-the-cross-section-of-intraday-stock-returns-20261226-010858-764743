"""Command-line options, panels and forecasts shared by all experiments."""

import argparse
import functools
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import data_loader
from src import config as cfg
from src import evaluation, forecasting, portfolio
from src.paper_values import model_values, verdict

RESULTS = Path(__file__).resolve().parent.parent / "results"


class Scale(NamedTuple):
    """Executed size of the experiments; the method itself never depends on it."""

    stocks: int  # stocks per month, 0 for every eligible stock
    days: int  # trading days per month, 0 for every full day
    retrain: int  # months between model re-estimations
    seeds: int  # networks averaged per architecture
    trees: int  # trees of the random forest
    stride: int  # every stride-th cross-section enters the SHAP averages
    horizons: tuple[int, ...]  # forecast horizons in five-minute intervals
    reuse: bool  # settings chosen on the five-minute return are reused for other targets

    @property
    def sampled(self) -> bool:
        """True if months are represented by a sample of their trading days."""
        return self.days > 0


RUN = Scale(cfg.UNIVERSE_SIZE_RUN, cfg.DAYS_PER_MONTH_RUN, cfg.RETRAIN_MONTHS_RUN, cfg.NN_SEEDS_RUN,
            cfg.RF_TREES_RUN, cfg.SHAP_STRIDE_RUN, cfg.HORIZONS_RUN, not cfg.TUNE_EACH_TARGET_RUN)
PAPER = Scale(cfg.UNIVERSE_SIZE_PAPER, cfg.DAYS_PER_MONTH_PAPER, cfg.RETRAIN_MONTHS_PAPER,
              cfg.NN_SEEDS_PAPER, cfg.RF_TREES_PAPER, cfg.SHAP_STRIDE_PAPER,
              cfg.HORIZONS, not cfg.TUNE_EACH_TARGET_PAPER)


def parse_scale(description: str) -> Scale:
    """Executed configuration, or the paper's with ``--full``."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--full", action="store_true", help="run the paper's full configuration")
    return PAPER if parser.parse_args().full else RUN


def panel_loader(scale: Scale) -> forecasting.Loader:
    """Function that returns the prediction panel of a month."""
    return functools.partial(data_loader.load_panel, size=scale.stocks, days=scale.days)


def prediction_months() -> list[str]:
    """Months of the prediction sample, January 2005 to December 2025."""
    months = data_loader.sample_months()
    return months[months.index(cfg.FIRST_TEST_MONTH):]


def forecast_folder(scale: Scale) -> Path:
    """Cache folder of the forecasts of one configuration, outside the repository."""
    name = f"n{scale.stocks}_d{scale.days}_e{scale.retrain}_s{scale.seeds}_t{scale.trees}"
    return Path(cfg.CACHE_DIR) / "forecasts" / name


def compute_forecasts(targets: tuple[str, ...], scale: Scale) -> None:
    """Estimate the models of ``targets`` for every window whose forecasts are not cached."""
    forecasting.run_targets(targets, data_loader.sample_months(), panel_loader(scale),
                            forecast_folder(scale), scale.retrain, scale.seeds, scale.trees,
                            scale.stride, scale.reuse, cfg.MODEL_PROCESSES)


def monthly_forecasts(target: str, scale: Scale):
    """Yield (month, panel, forecasts by model) over the prediction sample."""
    load = panel_loader(scale)
    for _, _, test_months in forecasting.windows(data_loader.sample_months(), scale.retrain):
        forecasts = forecasting.load_forecasts(forecast_folder(scale), target, test_months)
        first = 0
        for month in test_months:
            panel = load(month)
            rows = panel["bar"].size
            yield month, panel, {name: f[first: first + rows] for name, f in forecasts.items()}
            first += rows
        assert all(f.size == first for f in forecasts.values())


def model_tracks(target: str, scale: Scale) -> tuple[dict[str, evaluation.Track], np.ndarray, list[str]]:
    """Joined track of every model and ensemble over the prediction sample.

    Returns:
        Tracks by model, the position of the month of every day, and the dates of the days.
    """
    parts: dict[str, list[evaluation.Track]] = {}
    days, dates = [], []
    for _, panel, forecasts in monthly_forecasts(target, scale):
        for name, forecast in forecasts.items():
            parts.setdefault(name, []).append(evaluation.forecast_track(panel, forecast, target))
        days.append(panel["dates"].size)
        dates += list(panel["dates"])
    tracks = {name: evaluation.join_tracks(part) for name, part in parts.items()}
    return tracks, month_of_day(days), dates


def forecast_statistics(panels: list[dict[str, np.ndarray]], forecasts: dict[str, np.ndarray],
                        target: str) -> list[dict[str, object]]:
    """R2, gross H-L and net L+S of every model on consecutive sampled months.

    Args:
        panels: Test panels in the order of the forecast rows.
        forecasts: Forecasts by model over the concatenated panels.
        target: Key of ``forecasting.TARGETS``; the paper's values are those of five minutes.
    """
    first = np.cumsum([0] + [p["bar"].size for p in panels])
    month = month_of_day([p["dates"].size for p in panels])
    paper = model_values()
    rows = []
    for name, forecast in forecasts.items():
        track = evaluation.join_tracks([evaluation.forecast_track(p, forecast[a:b], target)
                                        for p, a, b in zip(panels, first[:-1], first[1:])])
        quintiles = portfolio.monthly_returns(track["quintiles"], month, True)
        legs = evaluation.monthly_legs(track, month, True)[0][:, 0, 2]
        values = {"R2": evaluation.r2_by_group(track)[0],
                  "HL": 100 * float((quintiles[:, -1] - quintiles[:, 0]).mean()),
                  "LS": 100 * float(legs.mean())}
        rows += [{"statistic": f"{name} {metric}", "replication": value,
                  "paper": paper[("trade_1", metric)][name]} for metric, value in values.items()]
    return rows


def add_verdicts(table: pd.DataFrame, pairs: dict[str, str]) -> pd.DataFrame:
    """Append a ``verdict_<column>`` for every replicated column and its paper column."""
    out = table.copy()
    for column, paper in pairs.items():
        out[f"verdict_{column}"] = ["" if pd.isna(p) else verdict(float(v), float(p))
                                    for v, p in zip(out[column], out[paper])]
    return out


def month_of_day(days: list[int]) -> np.ndarray:
    """Position of the month of every day from the number of days in each month."""
    return np.repeat(np.arange(len(days)), days)


def save_table(rows: list[dict] | pd.DataFrame, name: str) -> pd.DataFrame:
    """Write an aggregate table to ``results/<name>.csv`` and return it."""
    table = pd.DataFrame(rows)
    assert not {"date", "month", "timestamp"} & set(table.columns), "results hold no time series"
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.4f")
    return table


def save_figure(figure: plt.Figure, name: str) -> None:
    """Write a static figure to ``results/<name>.png``."""
    RESULTS.mkdir(exist_ok=True)
    figure.savefig(RESULTS / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close(figure)


def print_table(table: pd.DataFrame, title: str) -> None:
    """Print a table to the log."""
    print(f"\n{title}\n{table.to_string(index=False, float_format=lambda v: f'{v:.2f}')}", flush=True)
