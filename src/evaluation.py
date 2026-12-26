"""Daily building blocks of the forecast tests and their summary (Sections 3.5, 5 and 6).

A *track* is a dictionary of arrays whose first axis is the trading day: ``sse`` and ``sst``
(squared forecast errors and squared returns by group), ``legs`` (log returns of the short and
the long leg of the sign strategy by group) and, for unconditional tests, ``quintiles`` (log
returns of the forecast-sorted portfolios).  Tracks of consecutive months are concatenated.
"""

from collections.abc import Sequence

import numpy as np

from src import config as cfg
from src import inference, portfolio
from src.forecasting import TARGETS, target_return

Track = dict[str, np.ndarray]


def interval_days(panel: dict[str, np.ndarray]) -> np.ndarray:
    """Position of the sampled day of every cross-section."""
    return panel["day"][panel["groups"][:-1]].astype(np.int64)


def _by_group(values: np.ndarray, day: np.ndarray, group: np.ndarray, days: int, groups: int
              ) -> np.ndarray:
    """Sums of ``values`` by day and group; rows with a negative group are left out."""
    use = group >= 0
    key = day[use].astype(np.int64) * groups + group[use]
    return np.bincount(key, values[use], minlength=days * groups).reshape(days, groups)


def forecast_track(panel: dict[str, np.ndarray], forecast: np.ndarray, target: str,
                   group: np.ndarray | None = None, groups: int = 1) -> Track:
    """Track of one model in one month.

    Args:
        panel: Prediction panel of the month.
        forecast: Forecast of every panel row.
        target: Key of ``TARGETS``.
        group: Conditioning group of every row (negative: not used); ``None`` for all stocks.
        groups: Number of conditioning groups.
    """
    ret = target_return(panel, target).astype(np.float64)
    assert forecast.shape == ret.shape
    horizon, days = TARGETS[target][1], panel["dates"].size
    use = np.isfinite(ret) & np.isfinite(panel["cost"])
    bucket = np.zeros(ret.size, np.int8) if group is None else group.astype(np.int8)
    bucket = np.where(use, bucket, -1).astype(np.int8)
    forecast = forecast.astype(np.float64)
    error = np.where(use, ret - forecast, 0.0) ** 2
    square = np.where(use, ret, 0.0) ** 2
    interval = interval_days(panel)
    legs = portfolio.sign_strategy(forecast, ret, panel["cost"].astype(np.float64), bucket,
                                   panel["groups"], groups, horizon)
    out = {"sse": _by_group(error, panel["day"], bucket, days, groups),
           "sst": _by_group(square, panel["day"], bucket, days, groups),
           "legs": portfolio.daily_log_returns(legs, interval, days)}
    if group is None:
        order = portfolio.assign_buckets(np.where(use, forecast, np.nan), panel["groups"],
                                         cfg.QUINTILES, cfg.SEED)
        returns = portfolio.sorted_returns(order, ret, panel["groups"], cfg.QUINTILES, horizon)
        out["quintiles"] = portfolio.daily_log_returns(returns, interval, days)
    return out


def join_tracks(tracks: Sequence[Track]) -> Track:
    """One track from the tracks of consecutive months."""
    return {key: np.concatenate([t[key] for t in tracks]) for key in tracks[0]}


def monthly_legs(track: Track, month: np.ndarray, sampled: bool) -> tuple[np.ndarray, np.ndarray]:
    """Monthly and daily arithmetic returns (period, group, (short, long, long plus short)).

    Args:
        track: Track of the whole sample.
        month: Position of the month of every day.
        sampled: See ``portfolio.monthly_returns``.
    """
    monthly = portfolio.monthly_returns(track["legs"], month, sampled)
    daily = np.expm1(track["legs"])
    return tuple(np.concatenate([v, v.sum(axis=-1, keepdims=True)], axis=-1) for v in (monthly, daily))


def r2_by_group(track: Track) -> list[float]:
    """Out-of-sample R2 in percent of every group, pooled over all observations."""
    return [inference.r2_out_of_sample(e, s) for e, s in zip(track["sse"].sum(0), track["sst"].sum(0))]


def monthly_r2(track: Track, month: np.ndarray) -> np.ndarray:
    """Out-of-sample R2 in percent by month and group; NaN without observations."""
    count = int(month.max()) + 1
    sums = []
    for key in ("sse", "sst"):
        total = np.zeros((count, track[key].shape[1]))
        np.add.at(total, month, track[key])
        sums.append(total)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sums[1] > 0, 100 * (1 - sums[0] / sums[1]), np.nan)
