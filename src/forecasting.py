"""Rolling out-of-sample forecasts of every model, target and horizon (Section 3.5.1)."""

import json
import multiprocessing
import os
import resource
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src import config as cfg
from src import models
from src.characteristics import PREDICTORS

Panel = dict[str, np.ndarray]
Loader = Callable[[str], Panel]
Window = tuple[list[str], str, list[str]]  # training months, validation month, test months

# target name -> (panel column, horizon): transaction-price returns, transaction-price returns
# entered one second after the forecast (Section 7.2), and midquote returns (Section 7.3)
TARGETS: dict[str, tuple[str, int]] = {
    **{f"trade{h}": ("ret", h) for h in cfg.HORIZONS}, "late1": ("late", 1),
    **{f"mid{h}": ("mid", h) for h in cfg.HORIZONS}}
TUNING_TARGET = "trade1"  # settings chosen on it are reused when targets are not tuned separately
SESSIONS = {"open": (6, 11), "midday": (12, 71), "close": (72, 77)}  # intervals ending 10:00-10:25, ...


def target_return(panel: Panel, target: str) -> np.ndarray:
    """Log return forecast under ``target``; NaN where it would end after 16:00."""
    column, horizon = TARGETS[target]
    values = panel[column]
    return values if values.ndim == 1 else values[:, horizon - 1]


def predictor_matrix(panel: Panel) -> np.ndarray:
    """Ranked characteristics followed by the calendar variables; missing stays NaN."""
    return np.concatenate([panel["x"], panel["calendar"]], axis=1)


def _stack(months: list[str], load: Loader, target: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predictors and targets of ``months`` and, per month, which predictors are observed."""
    xs, ys, observed = [], [], []
    for month in months:
        panel = load(month)
        x, y = predictor_matrix(panel), target_return(panel, target)
        observed.append(np.isfinite(x).any(axis=0))
        rows = np.isfinite(y)
        xs.append(x[rows])
        ys.append(y[rows])
    return np.concatenate(xs), np.concatenate(ys), np.array(observed)


def windows(months: list[str], step: int) -> list[Window]:
    """(training months, validation month, test months) for every estimation date.

    The first test month is ``FIRST_TEST_MONTH``; the models are re-estimated every ``step``
    months on the 12 months that precede the validation month.
    """
    first = months.index(cfg.FIRST_TEST_MONTH)
    assert first == cfg.TRAIN_MONTHS + 1
    return [(months[i - 1 - cfg.TRAIN_MONTHS: i - 1], months[i - 1], months[i: i + step])
            for i in range(first, len(months), step)]


def shap_by_session(booster: tuple, x: np.ndarray, bar: np.ndarray, columns: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Summed absolute SHAP values of all predictors and row counts, in total and by session.

    LightGBM computes exact TreeSHAP values with the path-dependent background.

    Returns:
        Sums (1 + sessions, predictor) with the whole day first, and counts (1 + sessions).
    """
    total = np.zeros((1 + len(SESSIONS), len(PREDICTORS)))
    count = np.zeros(1 + len(SESSIONS))
    for start in range(0, x.shape[0], cfg.SHAP_CHUNK):
        part = slice(start, start + cfg.SHAP_CHUNK)
        values = np.abs(booster[0].predict(x[part], pred_contrib=True,
                                           num_threads=cfg.MODEL_THREADS)[:, :-1]) * booster[1]
        masks = [np.ones(values.shape[0], bool)]
        masks += [(bar[part] >= lo) & (bar[part] <= hi) for lo, hi in SESSIONS.values()]
        for s, mask in enumerate(masks):
            total[s, columns] += values[mask].sum(axis=0)
            count[s] += mask.sum()
    return total, count


def run_window(window: Window, target: str, load: Loader, folder: Path, seeds: int, trees: int,
               stride: int, reuse: bool, names: tuple[str, ...] = models.MODELS,
               settings_folder: Path | None = None) -> str:
    """Estimate every model for one window and store the forecasts of its test months.

    Writes ``<target>_<first test month>.npz`` in ``folder`` with one array per model (rows of
    the concatenated test panels), the chosen settings, and for the GBT forecasts of
    ``TUNING_TARGET`` the SHAP sums (test month, session, predictor).  Finished files are kept.

    Args:
        window: Element of ``windows``.
        target: Key of ``TARGETS``.
        load: Returns the panel of a month.
        folder: Cache folder outside the repository.
        seeds: Network seeds to average.
        trees: Trees of the random forest.
        stride: TreeSHAP values are computed for every ``stride``-th cross-section, 0 for none.
        reuse: Take the settings chosen for ``TUNING_TARGET`` in the same test period.
        names: Models to run.
        settings_folder: Folder of the settings to reuse, also for ``TUNING_TARGET``.
    """
    train_months, valid_month, test_months = window
    path = folder / f"{target}_{test_months[0]}.npz"
    if path.exists():
        return f"{path.stem}: cached"
    start = time.time()
    selected = None
    if settings_folder or (reuse and target != TUNING_TARGET):
        with np.load((settings_folder or folder) / f"{TUNING_TARGET}_{test_months[0]}.npz") as tuned:
            selected = json.loads(str(tuned["settings"]))
    x, y, seen = _stack(train_months, load, target)
    xv, yv, seen_valid = _stack([valid_month], load, target)
    # a predictor enters only if it is observed throughout the estimation window
    columns = np.flatnonzero(seen.all(axis=0) & seen_valid.all(axis=0))

    def filled(values: np.ndarray) -> np.ndarray:
        return np.nan_to_num(values[:, columns], nan=0.5).astype(np.float32)  # missing rank 0.5

    x, xv = filled(x), filled(xv)
    panels, parts = [], []
    for month in test_months:
        panel = load(month)
        parts.append(filled(predictor_matrix(panel)))
        panels.append({key: panel[key] for key in ("bar", "groups")})
    x_test = np.concatenate(parts)
    del panel, parts
    lag = int(np.flatnonzero(columns == PREDICTORS.index("lagRet1"))[0])
    forecasts, settings, booster = models.forecast_window(
        (x, y), (xv, yv), x_test, lag, seeds, trees, names, selected)
    stored = {**forecasts, "settings": np.array(json.dumps(settings)),
              "months": np.array(test_months), "rows": np.array([p["bar"].size for p in panels])}
    if stride and target == TUNING_TARGET and booster is not None:
        edges = np.append(0, np.cumsum(stored["rows"]))
        parts = []
        for first, panel in zip(edges[:-1], panels):
            groups = panel["groups"]
            rows = np.concatenate([np.arange(groups[g], groups[g + 1])
                                   for g in range(0, groups.size - 1, stride)])
            parts.append(shap_by_session(booster, x_test[first + rows], panel["bar"][rows], columns))
        stored["shap"], stored["shap_rows"] = (np.stack([q[i] for q in parts]) for i in range(2))
    folder.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(partial, **stored)
    partial.rename(path)
    return (f"{path.stem}: {y.size} training rows, {columns.size} predictors, {x_test.shape[0]} "
            f"forecasts, {time.time() - start:.0f} s")


def _run_job(job: tuple) -> str:
    """Pool entry point: ``run_window`` with one linear-algebra thread, and its peak memory."""
    with threadpool_limits(cfg.MODEL_THREADS):
        line = run_window(*job)
    return f"{line}, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MiB"


def run_targets(targets: tuple[str, ...], months: list[str], load: Loader, folder: Path, step: int,
                seeds: int, trees: int, stride: int, reuse: bool, processes: int) -> None:
    """Compute all missing forecasts of ``targets``; the tuning target comes first.

    Args:
        targets: Keys of ``TARGETS``.
        months: Every month of the sample, starting with the first training month.
        load: Picklable function that returns the panel of a month.
        folder: Cache folder outside the repository.
        step: Months between re-estimations.
        seeds, trees, stride, reuse: See ``run_window``.
        processes: Windows estimated at the same time.
    """
    plan = windows(months, step)
    stages = [(TUNING_TARGET,)] if reuse or TUNING_TARGET in targets else []
    stages.append(tuple(t for t in targets if t != TUNING_TARGET))
    with multiprocessing.get_context("spawn").Pool(processes) as pool:
        for stage in stages:
            jobs = [(w, t, load, folder, seeds, trees, stride, reuse) for t in stage for w in plan
                    if not (folder / f"{t}_{w[2][0]}.npz").exists()]
            for line in pool.imap(_run_job, jobs, chunksize=1):
                print(line, flush=True)


def load_forecasts(folder: Path, target: str, test_months: list[str]) -> dict[str, np.ndarray]:
    """Forecasts of one estimation window with the median ensembles added."""
    with np.load(folder / f"{target}_{test_months[0]}.npz") as stored:
        assert list(stored["months"]) == test_months
        available = {m: stored[m] for m in models.MODELS if m in stored.files}
    return models.add_ensembles(available) if len(available) == len(models.MODELS) else available
