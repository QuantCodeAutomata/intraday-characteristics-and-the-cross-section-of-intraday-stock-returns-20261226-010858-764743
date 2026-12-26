"""The 174 intraday characteristics and 13 calendar variables of Table IA1.

``month_panel`` turns the interval building blocks of one month into the prediction panel:
cross-sectionally ranked characteristics, calendar variables, targets and trading costs.
"""

from __future__ import annotations

from typing import Any

import numba as nb
import numpy as np
import pandas as pd
from scipy import stats

from src import config as cfg
from src import ticks

_BANDS = ("5p", "10p", "20p", "30p", "50p")
_DEPTHS = ("20k", "50k", "100k", "all")
_SIDES = ("Num", "Sh")
_OFF_FLOWS = ("OFF", "Odd", "RetailSubpenny", "RetailQMid", "Odd_RetailSubpenny", "Odd_RetailQMid")

CATEGORIES: dict[str, tuple[str, ...]] = {
    "Past Returns": (*(f"lagRet{j}" for j in range(1, 7)), *(f"lagCumRet{j}" for j in range(2, 7)),
                     "IntradayCumRet", "MorningRet", "MorningONRet", "SecondLastHalfHourRet",
                     "RestofDay1530Ret", "EODReversal1500Ret"),
    "Order Flow": (*(f"OrdImb_{s}_Total" for s in _SIDES), *(f"OrdImbDiff_{s}_Total" for s in _SIDES),
                   *(f"OrdImb_{s}_{v}" for s in _SIDES for v in ("NYSE", "NASD", "REGION")),
                   *(f"OrdImb_{s}_Large{d}" for s in _SIDES for d in ("20k", "50k", "100k")),
                   "ShImb_Total", "OrdImb_BVC"),
    "Off-Exchange and Odd Lots": ("MidLiq_Sh_OFF", "OneShare_Num", "OneShare_FreqOff",
                                  *(f"OrdImb_{s}_{v}" for v in _OFF_FLOWS for s in _SIDES),
                                  *(f"OrdImbAbs_{s}_RetailSubpenny" for s in _SIDES)),
    "Spreads": ("EffectiveSpread", "RealizedSpreadLag", *(f"RelSpreadSum_{d}" for d in _DEPTHS),
                *(f"RelSpreadImb_{d}" for d in _DEPTHS), "Spread_Buy", "Spread_Sell", "Spread_CHL",
                "Spread_HL", "Spread_FHT", "Spread_Roll"),
    "Liquidity": ("FracZeroRet", "FracZeroRet_PosVol", "Illiq_Amihud", "Impact_CHL", "Impact_FHT",
                  "Impact_HL", "Impact_Roll", "Lambda", "Lambda_Buy", "Lambda_Sell",
                  "MidLiq_Sh_Total", *(f"OrdImbAbs_{s}_Total" for s in _SIDES),
                  *(f"OrdImbAbsDiff_{s}_Total" for s in _SIDES), "PSLiquidity", "Price",
                  "PriceImpactLag", "SD_EffSpread", "SD_OrdImb_Num", "SD_OrdImb_Sh", "SD_ShImb",
                  "Size", "VPIN"),
    "Quoted Depth": (*(f"BBO_Num_{g}" for g in ("Total", "NYSE", "NASD", "REGION")),
                     *(f"DepthImb_{s}_{b}" for s in _SIDES for b in _BANDS),
                     *(f"DepthImb_Sh_{g}" for g in ("Total", "NYSE", "NASD", "REGION")),
                     "Depth_Sh_Total"),
    "Intraday Risk": tuple(f"Sec_{s}" for s in (
        "RV", "AbsRet", "Skew", "Kurt", "JarqueBera", "IQR", "BowleySkew", "MaxRet", "MaxRetTop5",
        "VaR1", "VaR5", "ExShortfall1", "ExShortfall5", "TailRisk")),
    "Realized and Systematic": (*(f"Realized_{s}" for s in (
        "Var", "BPV", "Jump", "SemiVarUp", "SemiVarDown", "SignedJump", "Skew", "Kurt",
        "Quarticity", "Q5", "Q95", "TailRisk", "Beta", "SemiBeta_Positive", "SemiBeta_Negative",
        "SemiBeta_MarketPlus", "SemiBeta_MarketMinus")), "Beta_Sq", "Coskew", "Dimson_LagBeta",
        "IdioVol"),
    "Trading Activity": ("Trade_Num_Total", "Trade_Sh_Total", "Turnover_Total", "SD_Num", "SD_Sh",
                         "SD_Turnover", "Abs_NumDiff", "Abs_ShDiff", "AlgoTrade_Num",
                         "QuotetoTradeRatio_Num", "QuotetoTradeRatio_Sh", "AR1Ret", "AR1OrdImbSign",
                         "VR_5_1", "VR_15_1", "VR_15_5", "InfoDiscrete", "PriceDelay1",
                         "PriceDelay2"),
    "Seasonality and Calendar": ("yday_Ret", "yday_Sec_AbsRet", "yday_OrdImb_Sh_Total",
                                 "yday_Trade_Sh_Total", "yday_EffectiveSpread_SW",
                                 "yday_IntradayRet", "yday_OvernightRet", "yday_LastHalfHourRet",
                                 "yday_RestofDayRet"),
}
SIGNALS: tuple[str, ...] = tuple(s for group in CATEGORIES.values() for s in group)
CALENDAR: tuple[str, ...] = ("BarOfDay", "DoW_Mon", "DoW_Tue", "DoW_Wed", "DoW_Thu", "DoW_Fri",
                             "EOM_Sell", "EOM_ReversalUp", "EOM_Buy", "EOM_ReversalDown",
                             "Hour_Open", "Hour_Middle", "Hour_Close")
PREDICTORS: tuple[str, ...] = SIGNALS + CALENDAR
SIGNAL_CATEGORY: dict[str, str] = {
    **{s: name for name, group in CATEGORIES.items() for s in group},
    **{s: "Seasonality and Calendar" for s in CALENDAR}}
# first active interval (1-based end time) of the return signals of Section 3.2
FIRST_ACTIVE_BAR: dict[str, int] = {"MorningRet": 6, "MorningONRet": 72, "SecondLastHalfHourRet": 72,
                                    "RestofDay1530Ret": 72, "EODReversal1500Ret": 72}
assert len(SIGNALS) == 174 and len(set(PREDICTORS)) == 187

_PASS_THROUGH = tuple(s for s in SIGNALS if s in ticks.RAW_COLUMNS)
_TRAILING = CATEGORIES["Realized and Systematic"] + ("PSLiquidity", "PriceDelay1", "PriceDelay2")
_BAR_10, _BAR_15, _BAR_1530 = 5, 65, 71  # 0-based intervals ending 10:00, 15:00 and 15:30


@nb.njit(nogil=True, cache=True)
def _least_squares(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS with an intercept: coefficients and residuals."""
    n, k = x.shape
    z = np.ones((n, k + 1))
    z[:, 1:] = x
    beta = ticks.solve(z.T @ z, z.T @ y)
    return beta, y - z @ beta


@nb.njit(nogil=True, cache=True)
def _trailing_window(r: np.ndarray, m: np.ndarray, lags: np.ndarray, r1: np.ndarray,
                     flow1: np.ndarray, out: np.ndarray) -> None:
    """Statistics of one trailing window, in the order of ``_TRAILING``.

    Args:
        r: Five-minute returns of the stock.
        m: Five-minute returns of the market.
        lags: Market returns lagged by one to ``DELAY_LAGS`` intervals, one column per lag.
        r1: Stock returns lagged by one interval.
        flow1: Dollar volume signed by the excess return, lagged by one interval.
        out: Row that receives the statistics.
    """
    ok = ~np.isnan(r)
    x = r[ok]
    n = x.size
    if n < 30:
        return
    rv = np.sum(x * x)
    if rv <= 0:
        return
    bpv = np.pi / 2 * n / (n - 1) * np.sum(np.abs(x[1:]) * np.abs(x[:-1]))
    up, down = np.sum(x[x > 0] ** 2), np.sum(x[x < 0] ** 2)
    s = np.sort(x)
    out[:12] = np.array([
        rv, bpv, rv - bpv, up, down, up - down, np.sqrt(n) * np.sum(x**3) / rv**1.5,
        n * np.sum(x**4) / rv**2, n / 3 * np.sum(x**4), ticks.quantile(s, 0.05),
        ticks.quantile(s, 0.95), ticks.tail_statistics(s, 0.05)[2]])
    both = ok & ~np.isnan(m)
    x, y = m[both], r[both]
    if x.size < 30:
        return
    smm = np.sum(x * x)
    out[12] = np.sum(x * y) / smm
    out[13] = np.sum((x * y)[(x > 0) & (y > 0)]) / smm
    out[14] = np.sum((x * y)[(x < 0) & (y < 0)]) / smm
    out[15] = -np.sum((x * y)[(x > 0) & (y < 0)]) / smm
    out[16] = -np.sum((x * y)[(x < 0) & (y > 0)]) / smm
    out[17] = out[12] ** 2
    _, e = _least_squares(y, x.reshape(-1, 1))
    d = x - x.mean()
    out[18] = np.mean(e * d * d) / (np.sqrt(np.mean(e * e)) * np.mean(d * d))
    out[20] = np.sqrt(np.sum(e * e) / (x.size - 2))
    full = both.copy()
    for i in range(r.size):
        for j in range(lags.shape[1]):
            if np.isnan(lags[i, j]):
                full[i] = False
    y = r[full]
    if y.size >= 30:
        k = lags.shape[1]
        z = np.empty((y.size, k + 1))
        z[:, 0] = m[full]
        for j in range(k):
            z[:, j + 1] = lags[:, j][full]
        beta, e1 = _least_squares(y, z)
        _, e0 = _least_squares(y, z[:, :1].copy())
        total = np.sum((y - y.mean()) ** 2)
        lagged = beta[2:]
        out[19] = np.sum(beta[1:])
        unrestricted = 1 - np.sum(e1 * e1) / total
        if unrestricted > 0:
            out[22] = 1 - (1 - np.sum(e0 * e0) / total) / unrestricted
        out[23] = np.sum(lagged * np.arange(1, k + 1)) / out[19]
    ps = both & ~np.isnan(r1) & ~np.isnan(flow1)
    if np.sum(ps) >= 30:
        z = np.empty((np.sum(ps), 2))
        z[:, 0], z[:, 1] = r1[ps], flow1[ps]
        out[21] = _least_squares(r[ps] - m[ps], z)[0][2]


@nb.njit(nogil=True, cache=True)
def trailing_statistics(r: np.ndarray, m: np.ndarray, dollars: np.ndarray, first: int,
                        window: int, n_lags: int) -> np.ndarray:
    """``_TRAILING`` for every interval from ``first`` on, over ``window`` intervals.

    Inputs are continuous-trading series ordered in time (Section 3.1).
    """
    n = r.size
    out = np.full((n, 24), np.nan)
    lags = np.full((n, n_lags), np.nan)
    for j in range(n_lags):
        lags[j + 1:, j] = m[:n - j - 1]
    r1, flow1 = np.full(n, np.nan), np.full(n, np.nan)
    r1[1:] = r[:-1]
    flow1[1:] = np.sign(r[:-1] - m[:-1]) * dollars[:-1] / 1e6
    for t in range(first, n):
        a = max(t - window + 1, 0)
        _trailing_window(r[a:t + 1], m[a:t + 1], lags[a:t + 1], r1[a:t + 1], flow1[a:t + 1], out[t])
    return out


def _carry_forward(p: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Last known price within each day; ``start`` holds the opening price."""
    joined = np.concatenate([start[..., None], p], axis=-1)
    position = np.where(np.isnan(joined), 0, np.arange(joined.shape[-1]))
    np.maximum.accumulate(position, axis=-1, out=position)
    return np.take_along_axis(joined, position, axis=-1)


def _shift(x: np.ndarray, lag: int) -> np.ndarray:
    """Series lagged by ``lag`` intervals of continuous trading along the last axis."""
    out = np.full_like(x, np.nan)
    out[..., lag:] = x[..., :x.shape[-1] - lag]
    return out


def raw_characteristics(month: dict[str, Any]) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Unranked characteristics of one month.

    Args:
        month: Output of ``data_loader.load_month``.

    Returns:
        ``(signals, prices, first)``: arrays (stock, day, interval) by signal name, with the
        warm-up session as day 0; log closing prices of the intervals, carried forward over
        intervals without a trade; and log opening prices (stock, day).
    """
    raw = np.asarray(month["raw"], np.float64)
    column = {name: raw[..., j] for j, name in enumerate(ticks.RAW_COLUMNS)}
    shape = raw.shape[:3]
    stocks, days, bars = shape
    flat = (stocks, days * bars)
    first = np.nanmax(np.where(np.isnan(column["p_open"]), -np.inf, column["p_open"]), axis=2)
    first[~np.isfinite(first)] = np.nan
    price = _carry_forward(column["p_end"], first)
    ret = np.diff(price, axis=-1).reshape(flat)
    p = price[..., 1:]
    market = np.diff(_carry_forward(month["market"], month["market_open"]), axis=-1).ravel()
    shares = month["shares"][:, :, None]
    previous_close = month["previous_close"]

    out = {name: column[name].copy() for name in _PASS_THROUGH}

    def lagged(x: np.ndarray, lag: int = 1) -> np.ndarray:
        return _shift(x.reshape(flat), lag).reshape(shape)

    total = np.zeros(flat)
    for j in range(1, 7):
        step = _shift(ret, j - 1)
        total = total + step
        out[f"lagRet{j}"] = step.reshape(shape)
        if j > 1:
            out[f"lagCumRet{j}"] = total.reshape(shape).copy()
    out["IntradayCumRet"] = p - first[:, :, None]
    daily = {"MorningRet": p[..., _BAR_10] - first, "MorningONRet": p[..., _BAR_10] - previous_close,
             "SecondLastHalfHourRet": p[..., _BAR_1530] - p[..., _BAR_15],
             "RestofDay1530Ret": p[..., _BAR_1530] - previous_close,
             "EODReversal1500Ret": p[..., _BAR_15] - previous_close}
    for name, value in daily.items():
        out[name] = np.where(np.arange(1, bars + 1) >= FIRST_ACTIVE_BAR[name], value[:, :, None], np.nan)

    for side in _SIDES:
        imbalance = column[f"OrdImb_{side}_Total"]
        out[f"OrdImbDiff_{side}_Total"] = imbalance - lagged(imbalance)
        out[f"OrdImbAbs_{side}_Total"] = np.abs(imbalance)
        out[f"OrdImbAbsDiff_{side}_Total"] = np.abs(imbalance) - np.abs(lagged(imbalance))
        out[f"OrdImbAbs_{side}_RetailSubpenny"] = np.abs(column[f"OrdImb_{side}_RetailSubpenny"])
    out["ShImb_Total"] = column["net_volume"] / shares
    out["MidLiq_Sh_OFF"] = column["mid_volume_off"]
    out["OneShare_Num"] = column["one_share"]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["OneShare_FreqOff"] = column["one_share"] / column["off_trades"]
        out["AlgoTrade_Num"] = ((column["BBO_Num_Total"] + column["trades"])
                                / (column["dollars"] / 100))
        out["QuotetoTradeRatio_Num"] = column["BBO_Num_Total"] / column["trades"]
        out["QuotetoTradeRatio_Sh"] = column["quoted_volume"] / column["volume"]
        mean_dollars = column["dollars"] / cfg.BAR_SECONDS
        zero_share = 1 - column["nonzero"] / cfg.BAR_SECONDS
        # Fong, Holden and Trzcinka (2017): 2 sigma Phi^-1((1 + Z) / 2)
        fht = 2 * column["sd_return_all"] * stats.norm.ppf((1 + zero_share) / 2)
        out["Spread_FHT"] = np.where(np.isfinite(fht), fht, np.nan)
        for name in ("CHL", "HL", "FHT", "Roll"):
            out[f"Impact_{name}"] = out[f"Spread_{name}"] / mean_dollars
    out["EffectiveSpread"] = column["eff_spread"]
    out["RealizedSpreadLag"] = lagged(column["realized_spread"])
    out["PriceImpactLag"] = lagged(column["price_impact"])
    out["FracZeroRet"] = zero_share
    out["FracZeroRet_PosVol"] = (column["traded_seconds"] - column["nonzero"]) / cfg.BAR_SECONDS
    out["MidLiq_Sh_Total"] = column["mid_volume"]
    out["Price"] = np.exp(p)
    out["Size"] = np.log(shares) + p
    out["SD_ShImb"] = column["sd_net_volume"] / shares
    out["Trade_Num_Total"] = np.log1p(column["trades"])
    out["Trade_Sh_Total"] = np.log1p(column["volume"])
    out["Turnover_Total"] = column["volume"] / shares
    out["SD_Turnover"] = column["SD_Sh"] / shares

    trailing = np.stack([
        trailing_statistics(ret[i], market, column["dollars"][i].ravel(), bars, cfg.TRAILING_BARS,
                            cfg.DELAY_LAGS) for i in range(stocks)])
    for j, name in enumerate(_TRAILING):
        out[name] = trailing[..., j].reshape(shape)

    # "same interval on the previous day" is the interval of the predicted return
    ret_day = ret.reshape(shape)

    def yesterday(x: np.ndarray) -> np.ndarray:
        value = np.full(shape, np.nan)
        value[:, 1:, :-1] = x[:, :-1, 1:]
        return value

    out["yday_Ret"] = yesterday(ret_day)
    out["yday_Sec_AbsRet"] = np.abs(out["yday_Ret"])
    out["yday_OrdImb_Sh_Total"] = yesterday(column["OrdImb_Sh_Total"])
    out["yday_Trade_Sh_Total"] = yesterday(out["Trade_Sh_Total"])
    out["yday_EffectiveSpread_SW"] = yesterday(column["eff_spread"])
    close = p[..., -1]
    before = {"yday_IntradayRet": close - first, "yday_LastHalfHourRet": close - p[..., _BAR_1530],
              "yday_RestofDayRet": p[..., _BAR_1530] - first}
    for name, value in before.items():
        out[name] = np.full(shape, np.nan)
        out[name][:, 1:] = value[:, :-1, None]
    out["yday_OvernightRet"] = np.broadcast_to((first - previous_close)[:, :, None], shape).copy()

    label = month["dates"][-1][:7]
    if label < cfg.OFF_EXCHANGE_START:
        for name in CATEGORIES["Off-Exchange and Odd Lots"]:
            out[name][:] = np.nan
    if label < cfg.ODD_LOT_START:
        for name in CATEGORIES["Off-Exchange and Odd Lots"]:
            if "Odd" in name or name.startswith("OneShare"):
                out[name][:] = np.nan
    assert set(out) >= set(SIGNALS), set(SIGNALS) - set(out)
    return out, price, first


@nb.njit(cache=True)
def cross_sectional_rank(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Average ranks scaled to [0, 1] within consecutive ``groups``; NaN stays NaN.

    Args:
        x: Values (row, column).
        groups: Start position of every group, with the row count appended.
    """
    out = np.full(x.shape, np.nan, np.float32)
    for g in range(groups.size - 1):
        lo, hi = groups[g], groups[g + 1]
        for j in range(x.shape[1]):
            v = x[lo:hi, j]
            valid = np.flatnonzero(np.isfinite(v))
            n = valid.size
            if n < 2:
                continue
            order = valid[np.argsort(v[valid], kind="mergesort")]
            i = 0
            while i < n:
                e = i
                while e + 1 < n and v[order[e + 1]] == v[order[i]]:
                    e += 1
                for u in range(i, e + 1):
                    out[lo + order[u], j] = (i + e) / 2 / (n - 1)
                i = e + 1
    return out


def calendar_variables(dates: list[str], sessions: list[str], bar: np.ndarray, day: np.ndarray
                       ) -> np.ndarray:
    """The 13 calendar variables of Table IA1.

    Args:
        dates: Sampled dates; ``day`` indexes this list.
        sessions: All trading days from one month before to one month after ``dates``.
        bar: 1-based interval of each row.
        day: Position of the date of each row.
    """
    index = pd.DatetimeIndex(sessions)
    last = pd.Series(np.arange(len(index)), index=index).groupby(index.to_period("M")).max().to_numpy()
    out = np.zeros((bar.size, len(CALENDAR)), np.float32)
    out[:, 0] = bar - cfg.FIRST_FORECAST_BAR + 1
    windows = ((-8, -4), (-3, -1), (0, 3), (4, 8))  # trading days relative to T, the month end
    for d, date in enumerate(dates):
        rows = day == d
        out[rows, 1 + pd.Timestamp(date).dayofweek] = 1
        offset = sessions.index(date) - last
        for w, (lo, hi) in enumerate(windows):
            out[rows, 6 + w] = float(((offset >= lo) & (offset <= hi)).any())
    out[:, 10] = bar < 6
    out[:, 11] = (bar >= 6) & (bar < 72)
    out[:, 12] = bar >= 72
    return out


def month_panel(month: dict[str, Any], sessions: list[str]) -> dict[str, np.ndarray]:
    """Prediction panel of one month, sorted by day, interval and stock.

    Returns arrays with one row per stock-interval: ``x`` (characteristics ranked within
    the interval, NaN where missing), ``calendar``, ``day`` (position in ``dates``), ``bar``
    (1-based interval ending at t), ``stock`` (position in the universe), ``ret`` and ``mid``
    (transaction-price and midquote returns over the next one to six intervals), ``late``
    (next-interval return entered one second after t), ``cost`` (effective spread of the last
    traded second), plus ``dates`` and ``groups`` (start of each cross-section).
    """
    signals, price, _ = raw_characteristics(month)
    raw = month["raw"]
    names = ticks.RAW_COLUMNS
    nonzero = np.asarray(raw[..., names.index("nonzero")])
    previous_close = month["previous_close"]
    bars = np.arange(cfg.FIRST_FORECAST_BAR, cfg.LAST_FORECAST_BAR + 1)
    keep = np.zeros(nonzero.shape, bool)
    keep[:, 1:, bars - 1] = nonzero[:, 1:, bars - 1] >= cfg.MIN_NONZERO_RETURNS
    keep &= (previous_close >= np.log(cfg.MIN_PRICE))[:, :, None]
    keep &= np.isfinite(price[..., 1:])
    day, bar, stock = np.nonzero(keep.transpose(1, 2, 0))
    at = (stock, day, bar)
    values = np.stack([signals[name][at] for name in SIGNALS], axis=1)
    key = day * cfg.BARS_PER_DAY + bar
    groups = np.append(np.flatnonzero(np.diff(key, prepend=-1)), key.size)

    p = price[..., 1:]
    mid = np.asarray(raw[..., names.index("mid_end")], np.float64)
    entry = np.asarray(raw[..., names.index("p_latency")], np.float64)
    horizons = cfg.HORIZONS
    ret, mid_ret = (np.full((day.size, len(horizons)), np.nan, np.float32) for _ in range(2))
    for j, h in enumerate(horizons):
        inside = bar + h < cfg.BARS_PER_DAY
        a, b = tuple(v[inside] for v in at), (stock[inside], day[inside], bar[inside] + h)
        ret[inside, j] = p[b] - p[a]
        mid_ret[inside, j] = mid[b] - mid[a]
    late = p[stock, day, bar + 1] - entry[at]
    cost = np.asarray(raw[..., names.index("cost")])[at]
    dates = month["dates"][1:]
    return {"x": cross_sectional_rank(values, groups),
            "calendar": calendar_variables(dates, sessions, bar + 1, day - 1),
            "day": (day - 1).astype(np.int16), "bar": (bar + 1).astype(np.int16),
            "stock": stock.astype(np.int16), "ret": ret, "mid": mid_ret,
            "late": late.astype(np.float32), "cost": cost.astype(np.float32),
            "dates": np.array(dates), "groups": groups.astype(np.int64)}
