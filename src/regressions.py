"""Fama-MacBeth cross-sectional regressions of five-minute returns (Section 3.4)."""

import numba as nb
import numpy as np

from src import config as cfg
from src.characteristics import SIGNALS
from src.inference import newey_west_mean

LATE_SIGNALS = ("MorningONRet", "SecondLastHalfHourRet", "RestofDay1530Ret", "EODReversal1500Ret")
LATE_START_BAR = 72  # interval ending 15:30
MORNING_START_BAR = 6  # interval ending 10:00


def active_bars(signal: str) -> tuple[int, int]:
    """First and last forecast interval at which a signal is used."""
    if signal in LATE_SIGNALS:
        return LATE_START_BAR, cfg.LAST_FORECAST_BAR
    if signal == "MorningRet":
        return MORNING_START_BAR, cfg.LAST_FORECAST_BAR
    return cfg.FIRST_FORECAST_BAR, cfg.LAST_FORECAST_BAR


def cost_adjusted_return(ret: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """z = sign(r) max(|r| - c, 0), the return left after the effective spread (Eq. 5)."""
    return np.sign(ret) * np.maximum(np.abs(ret) - cost, 0.0)


@nb.njit(cache=True)
def _basis(w: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the constant and the columns of ``w``; redundant columns drop out."""
    n = w.shape[0]
    q = np.zeros((n, w.shape[1] + 1))
    q[:, 0] = 1 / np.sqrt(n)
    k = 1
    for j in range(w.shape[1]):
        v = w[:, j].copy()
        size = np.sqrt((v * v).sum())
        for _ in range(2):
            for c in range(k):
                v -= (q[:, c] * v).sum() * q[:, c]
        left = np.sqrt((v * v).sum())
        if left > 1e-6 * max(size, 1e-300):
            q[:, k] = v / left
            k += 1
    return q[:, :k]


@nb.njit(cache=True, parallel=True)
def cross_sectional_slopes(x: np.ndarray, y: np.ndarray, groups: np.ndarray, controls: np.ndarray
                           ) -> tuple[np.ndarray, np.ndarray]:
    """Slope of each signal and adjusted R2 of y = a + b x_j + g'w + e in every interval.

    Args:
        x: Characteristics in [0, 1] without missing values (row, signal).
        y: Dependent variables (row, variable).
        controls: Columns of ``x`` used as controls; the focal signal is left out of them.

    Returns:
        Slopes and adjusted R2, both (interval, signal, variable).  A signal that is constant
        in an interval, or keeps less than ``cfg.MIN_UNEXPLAINED_SHARE`` of its variance after
        the controls, gives NaN because its slope is not identified.
    """
    m, p, d = groups.size - 1, x.shape[1], y.shape[1]
    slope, fit = np.full((m, p, d), np.nan), np.full((m, p, d), np.nan)
    for g in nb.prange(m):
        lo, hi = groups[g], groups[g + 1]
        n = hi - lo
        if n < cfg.MIN_CROSS_SECTION:
            continue
        xg = x[lo:hi].astype(np.float64)
        yg = y[lo:hi].astype(np.float64)
        shared = _basis(xg[:, controls])
        for j in range(p):
            basis = shared
            if (controls == j).any():
                basis = _basis(xg[:, controls[controls != j]])
            v = xg[:, j].copy()
            size = ((v - v.mean()) ** 2).sum()
            for _ in range(2):
                for c in range(basis.shape[1]):
                    v -= (basis[:, c] * v).sum() * basis[:, c]
            left = (v * v).sum()
            freedom = n - basis.shape[1] - 1
            if left <= cfg.MIN_UNEXPLAINED_SHARE * size + 1e-12 or freedom < 1:
                continue
            for e in range(d):
                r = yg[:, e] - yg[:, e].mean()
                total = (r * r).sum()
                if not total > 0:
                    continue
                for c in range(1, basis.shape[1]):
                    r -= (basis[:, c] * r).sum() * basis[:, c]
                b = (v * r).sum() / left
                residual = (r * r).sum() - b * b * left
                slope[g, j, e] = b
                fit[g, j, e] = 1 - (residual / freedom) / (total / (n - 1))
    return slope, fit


def summarize_slopes(slope: np.ndarray, fit: np.ndarray, bar: np.ndarray) -> list[dict[str, float]]:
    """Monthly coefficient, Newey-West(76) t-statistic and mean adjusted R2 of every signal.

    The average slope is multiplied by the number of daily intervals at which the signal is
    active and by 21 days, and expressed in percent per month.

    Args:
        slope: Slopes (interval, signal) of one dependent variable, in time order.
        fit: Adjusted R2 of the same regressions.
        bar: 1-based interval at which each forecast is made.
    """
    rows = []
    for j, name in enumerate(SIGNALS):
        first, last = active_bars(name)
        use = (bar >= first) & (bar <= last) & np.isfinite(slope[:, j])
        mean, t = newey_west_mean(slope[use, j], cfg.INTERVAL_NW_LAGS)
        scale = 100 * (last - first + 1) * cfg.TRADING_DAYS_PER_MONTH
        rows.append({"signal": name, "coef_pct": mean * scale, "t": t,
                     "adj_r2_pct": 100 * float(np.mean(fit[use, j])) if use.any() else np.nan,
                     "intervals": int(use.sum())})
    return rows


def compression_ratio(net: float, raw: float, raw_t: float) -> float:
    """Cost-adjusted over raw coefficient, defined for raw coefficients with |t| >= 1.96."""
    return net / raw if abs(raw_t) >= cfg.SIGNIFICANT_T else np.nan
