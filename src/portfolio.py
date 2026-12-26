"""Portfolio sorts, the cost-aware sign strategy and their monthly returns.

Every function works on one or more months of the prediction panel, whose rows are sorted by
interval; ``groups`` holds the first row of each interval, with the row count appended.
"""

import numba as nb
import numpy as np

from src import config as cfg

SHORT, LONG = 0, 1  # positions of the legs in the sign-strategy arrays


@nb.njit(cache=True)
def assign_buckets(x: np.ndarray, groups: np.ndarray, buckets: int, seed: int) -> np.ndarray:
    """Equal-count bucket 0..buckets-1 of every row within its interval, -1 if missing.

    Tied values are ordered at random, so that no portfolio depends on the row order.
    """
    np.random.seed(seed)
    out = np.full(x.size, -1, np.int8)
    for g in range(groups.size - 1):
        lo, hi = groups[g], groups[g + 1]
        rows = np.random.permutation(hi - lo) + lo
        rows = rows[np.isfinite(x[rows])]
        n = rows.size
        if n < buckets:
            continue
        order = rows[np.argsort(x[rows], kind="mergesort")]
        for i in range(n):
            out[order[i]] = i * buckets // n
    return out


@nb.njit(cache=True)
def sorted_returns(bucket: np.ndarray, ret: np.ndarray, groups: np.ndarray, buckets: int,
                   horizon: int) -> np.ndarray:
    """Equal-weighted arithmetic return of each bucket, scaled by 1/horizon.

    Args:
        bucket: Output of ``assign_buckets``.
        ret: Log return over the ``horizon`` intervals after the forecast time.

    Returns:
        Array (interval, bucket); NaN where a bucket has no return.
    """
    out = np.full((groups.size - 1, buckets), np.nan)
    for g in range(groups.size - 1):
        total, count = np.zeros(buckets), np.zeros(buckets)
        for i in range(groups[g], groups[g + 1]):
            if bucket[i] >= 0 and np.isfinite(ret[i]):
                total[bucket[i]] += np.expm1(ret[i])
                count[bucket[i]] += 1
        for b in range(buckets):
            if count[b] > 0:
                out[g, b] = total[b] / count[b] / horizon
    return out


@nb.njit(cache=True)
def sign_strategy(forecast: np.ndarray, ret: np.ndarray, cost: np.ndarray, bucket: np.ndarray,
                  groups: np.ndarray, buckets: int, horizon: int) -> np.ndarray:
    """Net return of the two legs of the sign strategy in each bucket (Eq. 7).

    A stock is bought if its forecast exceeds the effective spread ``cost`` and sold short if
    it is below minus the spread.  The cost-adjusted log return r - c (long) or r + c (short)
    is converted to an arithmetic return and multiplied by the position sign.  Legs are
    equal-weighted, scaled by 1/horizon, and earn zero when empty.

    Returns:
        Array (interval, bucket, leg) with legs ordered (short, long).
    """
    out = np.zeros((groups.size - 1, buckets, 2))
    for g in range(groups.size - 1):
        total, count = np.zeros((buckets, 2)), np.zeros((buckets, 2))
        for i in range(groups[g], groups[g + 1]):
            if bucket[i] < 0 or not (np.isfinite(ret[i]) and np.isfinite(cost[i])):
                continue
            if forecast[i] > cost[i]:
                total[bucket[i], 1] += np.expm1(ret[i] - cost[i])
                count[bucket[i], 1] += 1
            elif forecast[i] < -cost[i]:
                total[bucket[i], 0] -= np.expm1(ret[i] + cost[i])
                count[bucket[i], 0] += 1
        for b in range(buckets):
            for leg in range(2):
                if count[b, leg] > 0:
                    out[g, b, leg] = total[b, leg] / count[b, leg] / horizon
    return out


def daily_log_returns(returns: np.ndarray, day: np.ndarray, days: int) -> np.ndarray:
    """Sum of log(1 + return) over the intervals of each day; missing intervals add zero.

    Args:
        returns: Arithmetic returns, first axis interval.
        day: Position of the day of every interval.
        days: Number of days.
    """
    assert returns.shape[0] == day.size
    out = np.zeros((days, *returns.shape[1:]))
    np.add.at(out, day, np.log1p(np.nan_to_num(returns)))
    return out


def monthly_returns(daily: np.ndarray, month: np.ndarray, sampled: bool) -> np.ndarray:
    """Arithmetic monthly returns compounded from daily log returns.

    Args:
        daily: Daily log returns, first axis day.
        month: Position 0..M-1 of the month of every day.
        sampled: True if the days are a sample of the month; the compounded log return is then
            scaled to a month of 21 trading days.
    """
    months = int(month.max()) + 1
    total = np.zeros((months, *daily.shape[1:]))
    np.add.at(total, month, daily)
    if sampled:
        count = np.bincount(month, minlength=months).reshape((-1,) + (1,) * (daily.ndim - 1))
        assert (count > 0).all()
        total *= cfg.TRADING_DAYS_PER_MONTH / count
    return np.expm1(total)
