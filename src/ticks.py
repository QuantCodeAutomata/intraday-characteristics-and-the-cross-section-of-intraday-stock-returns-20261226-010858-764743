"""Five-minute building blocks of one stock-day from cleaned trades and NBBO quotes.

Trades are matched to the NBBO in force one timestamp unit earlier (Holden and Jacobsen
2014), signed with Lee and Ready (1991), and aggregated to seconds and then to the 78
five-minute intervals, which are indexed by their end time (Section 3.1).
"""

from __future__ import annotations

import numba as nb
import numpy as np
from scipy import stats

from src import config as cfg

# Custom implementation (paper Table IA1): no library builds these tick aggregates.
FLOW_NAMES = ("Total", "NYSE", "NASD", "REGION", "Large20k", "Large50k", "Large100k", "OFF",
              "Odd", "RetailSubpenny", "RetailQMid", "Odd_RetailSubpenny", "Odd_RetailQMid")
_BANDS = ("5p", "10p", "20p", "30p", "50p")
_DEPTHS = ("20k", "50k", "100k", "all")
TRADE_COLUMNS: tuple[str, ...] = (
    *(f"OrdImb_Num_{n}" for n in FLOW_NAMES), *(f"OrdImb_Sh_{n}" for n in FLOW_NAMES),
    "trades", "volume", "dollars", "net_volume", "mid_volume", "mid_volume_off", "one_share",
    "off_trades", "eff_spread", "realized_spread", "price_impact")
SECOND_COLUMNS: tuple[str, ...] = (
    "p_open", "p_end", "p_latency", "cost", "traded_seconds", "nonzero", "Sec_RV", "Sec_AbsRet",
    "Sec_Skew", "Sec_Kurt", "Sec_JarqueBera", "Sec_IQR", "Sec_BowleySkew", "Sec_MaxRet",
    "Sec_MaxRetTop5", "Sec_VaR1", "Sec_VaR5", "Sec_ExShortfall1", "Sec_ExShortfall5",
    "Sec_TailRisk", "AR1Ret", "InfoDiscrete", "Spread_Roll", "Illiq_Amihud", "Lambda",
    "Lambda_Buy", "Lambda_Sell", "Spread_Buy", "Spread_Sell", "SD_EffSpread", "SD_OrdImb_Num",
    "SD_OrdImb_Sh", "AR1OrdImbSign", "OrdImb_BVC", "VPIN", "sd_net_volume", "SD_Num", "SD_Sh",
    "Abs_NumDiff", "Abs_ShDiff", "VR_5_1", "VR_15_1", "VR_15_5", "sd_return_all", "Spread_CHL",
    "Spread_HL")
QUOTE_COLUMNS: tuple[str, ...] = (
    "BBO_Num_Total", "BBO_Num_NYSE", "BBO_Num_NASD", "BBO_Num_REGION", "quoted_volume",
    *(f"DepthImb_Num_{b}" for b in _BANDS), *(f"DepthImb_Sh_{b}" for b in _BANDS),
    "DepthImb_Sh_Total", "DepthImb_Sh_NYSE", "DepthImb_Sh_NASD", "DepthImb_Sh_REGION",
    "Depth_Sh_Total", *(f"RelSpreadSum_{b}" for b in _DEPTHS),
    *(f"RelSpreadImb_{b}" for b in _DEPTHS), "mid_end")
RAW_COLUMNS = TRADE_COLUMNS + SECOND_COLUMNS + QUOTE_COLUMNS

N_EXCHANGE = 64
_GRID_LIMIT, _GRID_SIZE = 14.0, 5601
# scipy Student t distribution, tabulated on an asinh grid for the compiled kernel
_T_CDF = stats.t.cdf(np.sinh(np.linspace(-_GRID_LIMIT, _GRID_LIMIT, _GRID_SIZE)),
                     cfg.BVC_DEGREES_OF_FREEDOM)


def _venue_groups() -> np.ndarray:
    """Exchange id to venue group: 0 NYSE, 1 Nasdaq, 2 regional, 3 off-exchange."""
    group = np.full(N_EXCHANGE, 2, np.int64)
    group[list(cfg.NYSE_GROUP)] = 0
    group[list(cfg.NASDAQ_GROUP)] = 1
    group[cfg.OFF_EXCHANGE_ID] = 3
    return group


VENUE_GROUP = _venue_groups()


def clean_trades(ts: np.ndarray, num: np.ndarray, ids: np.ndarray, cond: np.ndarray,
                 odd_lots: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time, (price, size) and exchange of regular trades (Section 3.1, footnote 9).

    Keeps uncorrected trades whose sale conditions are blank or only @, E, F, and I when
    ``odd_lots`` is set.  Bits of ``cond`` are condition ids; ids 41 and 57 to 60 are
    trade-through and short-sale flags, not sale conditions.
    """
    allowed = (1 << 0) | (1 << 3) | (1 << 14) | (1 << 41) | (0b1111 << 57)
    if odd_lots:
        allowed |= 1 << 37
    keep = (cond & ~np.uint64(allowed)) == 0
    keep &= (ids[:, 1] == 0) & (num[:, 0] > 0) & (num[:, 1] > 0)
    return ts[keep], num[keep], ids[keep, 0].astype(np.int64)


def clean_quotes(ts: np.ndarray, num: np.ndarray, ids: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-sided, uncrossed NBBO records with a spread below ``MAX_RELATIVE_SPREAD``."""
    bid, ask = num[:, 0], num[:, 1]
    keep = (bid > 0) & (ask >= bid) & (num[:, 2] > 0) & (num[:, 3] > 0)
    keep &= (ask - bid) <= cfg.MAX_RELATIVE_SPREAD * (ask + bid) / 2
    return ts[keep], num[keep], ids[keep].astype(np.int64)


# ------------------------------------------------------------------ small statistics

@nb.njit(nogil=True, cache=True)
def _imbalance(buy: float, sell: float) -> float:
    return np.log1p(buy) - np.log1p(sell)


@nb.njit(nogil=True, cache=True)
def _std(x: np.ndarray) -> float:
    n = x.size
    if n < 2:
        return np.nan
    return np.sqrt(np.sum((x - x.mean()) ** 2) / (n - 1))


@nb.njit(nogil=True, cache=True)
def _autocorr(x: np.ndarray) -> float:
    if x.size < 3:
        return np.nan
    d = x - x.mean()
    v = np.sum(d * d)
    return np.sum(d[1:] * d[:-1]) / v if v > 0 else np.nan


@nb.njit(nogil=True, cache=True)
def quantile(s: np.ndarray, q: float) -> float:
    """Linear-interpolation quantile of a sorted array."""
    h = q * (s.size - 1)
    j = int(h)
    if j + 1 >= s.size:
        return s[-1]
    return s[j] + (h - j) * (s[j + 1] - s[j])


@nb.njit(nogil=True, cache=True)
def tail_statistics(s: np.ndarray, q: float) -> tuple[float, float, float]:
    """Quantile, mean below it, and Hill estimator of the left tail of sorted ``s``."""
    u = quantile(s, q)
    total, logs, count = 0.0, 0.0, 0
    for x in s:
        if x > u:
            break
        total += x
        if u < 0:
            logs += np.log(x / u)
        count += 1
    return u, total / count, (logs / count if u < 0 else np.nan)


@nb.njit(nogil=True, cache=True)
def solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Gaussian elimination with partial pivoting; NaN when the system is singular."""
    n = b.size
    a, b = a.copy(), b.copy()
    scale = np.empty(n)
    for i in range(n):
        scale[i] = a[i, i]
        if not scale[i] > 0:
            return np.full(n, np.nan)
    for c in range(n):
        p = c
        for r in range(c + 1, n):
            if abs(a[r, c]) > abs(a[p, c]):
                p = r
        if abs(a[p, c]) <= 1e-11 * scale[c]:
            return np.full(n, np.nan)
        if p != c:
            for j in range(n):
                a[c, j], a[p, j] = a[p, j], a[c, j]
            b[c], b[p] = b[p], b[c]
        for r in range(c + 1, n):
            f = a[r, c] / a[c, c]
            for j in range(c, n):
                a[r, j] -= f * a[c, j]
            b[r] -= f * b[c]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - np.sum(a[i, i + 1:] * x[i + 1:])) / a[i, i]
    return x


@nb.njit(nogil=True, cache=True)
def variance_ratio(p: np.ndarray, long: int, short: int) -> float:
    """Lo-MacKinlay ratio of per-period variances with overlap and small-sample corrections."""
    n = p.size - 1
    mu = (p[-1] - p[0]) / n
    out = np.empty(2)
    for j in range(2):
        q = long if j == 0 else short
        total = 0.0
        for i in range(q, n + 1):
            total += (p[i] - p[i - q] - q * mu) ** 2
        out[j] = total / (q * (n - q + 1) * (1 - q / n))
    return out[0] / out[1] if out[1] > 0 else np.nan


@nb.njit(nogil=True, cache=True)
def _t_cdf(x: float, table: np.ndarray) -> float:
    h = (np.arcsinh(x) + _GRID_LIMIT) / (2 * _GRID_LIMIT) * (table.size - 1)
    if h <= 0:
        return table[0]
    j = int(h)
    if j + 1 >= table.size:
        return table[-1]
    return table[j] + (h - j) * (table[j + 1] - table[j])


# ------------------------------------------------------------------ trades

@nb.njit(nogil=True, cache=True)
def _trades(ts: np.ndarray, num: np.ndarray, ex: np.ndarray, qts: np.ndarray, mid: np.ndarray,
            bid: np.ndarray, ask: np.ndarray, group: np.ndarray, large: np.ndarray,
            max_deviation: float, bar_s: int, n_bar: int) -> tuple[np.ndarray, np.ndarray]:
    """Interval trade aggregates and the per-second trade table.

    Second columns: volume, dollars, buys, sells, buy volume, sell volume, buy dollars,
    sell dollars, share-weighted effective spread sum, matched volume, trades.
    """
    second = np.zeros((bar_s * n_bar, 11))
    flow = np.zeros((n_bar, 13, 4))
    acc = np.zeros((n_bar, 15))
    q, q5, nq = -1, -1, qts.size
    last_price, last_sign = 0.0, 1
    for i in range(ts.size):
        price, size = num[i, 0], num[i, 1]
        while q + 1 < nq and qts[q + 1] < ts[i]:  # NBBO one timestamp unit earlier
            q += 1
        m = mid[q] if q >= 0 else np.nan
        if q >= 0 and abs(np.log(price / m)) > max_deviation:
            continue
        if price > last_price and last_price > 0:
            last_sign = 1
        elif price < last_price:
            last_sign = -1
        last_price = price
        sign = last_sign  # tick test for midpoint trades and trades before the first quote
        at_mid = q >= 0 and abs(price - m) < 1e-7 * m
        if q >= 0 and not at_mid:
            sign = 1 if price > m else -1
        s = min(ts[i] // 1_000_000_000, second.shape[0] - 1)
        k = s // bar_s
        side = 0 if sign > 0 else 1
        dollars = price * size
        second[s, 0] += size
        second[s, 1] += dollars
        second[s, 2 + side] += 1
        second[s, 4 + side] += size
        second[s, 6 + side] += dollars
        second[s, 10] += 1
        off = group[ex[i]] == 3
        odd = size < 100
        flags = np.zeros(13, np.bool_)
        flags[0] = True
        if off:
            flags[7] = True
        else:
            flags[1 + group[ex[i]]] = True
        for j in range(3):
            flags[4 + j] = dollars >= large[j]
        flags[8] = odd
        for c in range(9):
            if flags[c]:
                flow[k, c, side] += 1
                flow[k, c, 2 + side] += size
        if off:
            acc[k, 7] += 1
            if size <= 1:
                acc[k, 6] += 1
            # Boehmer et al. (2021): sub-penny part of the price in cents
            z = price * 100 - np.floor(price * 100 + 1e-6)
            if z > 1e-4:
                if z < 0.4 or z > 0.6:
                    r = 0 if z > 0.6 else 1
                    flow[k, 9, r] += 1
                    flow[k, 9, 2 + r] += size
                    if odd:
                        flow[k, 11, r] += 1
                        flow[k, 11, 2 + r] += size
                # Barber et al. (2024): sign at the quote midpoint, drop 40-60% of the NBBO
                if q >= 0 and ask[q] > bid[q]:
                    pos = (price - bid[q]) / (ask[q] - bid[q])
                    if pos < 0.4 or pos > 0.6:
                        r = 0 if pos > 0.6 else 1
                        flow[k, 10, r] += 1
                        flow[k, 10, 2 + r] += size
                        if odd:
                            flow[k, 12, r] += 1
                            flow[k, 12, 2 + r] += size
        acc[k, 0] += 1
        acc[k, 1] += size
        acc[k, 2] += dollars
        acc[k, 3] += sign * size
        if at_mid:
            acc[k, 4] += size
            if off:
                acc[k, 5] += size
        if q >= 0:
            ahead = ts[i] + bar_s * 1_000_000_000
            while q5 + 1 < nq and qts[q5 + 1] <= ahead:
                q5 += 1
            lp, lm, lm5 = np.log(price), np.log(m), np.log(mid[q5])
            spread = 2 * abs(lp - lm)
            acc[k, 8] += size * spread
            acc[k, 9] += size * 2 * sign * (lp - lm5)
            acc[k, 10] += size * 2 * sign * (lm5 - lm)
            acc[k, 11] += size
            second[s, 8] += size * spread
            second[s, 9] += size
    out = np.empty((n_bar, 37))
    for k in range(n_bar):
        for c in range(13):
            out[k, c] = _imbalance(flow[k, c, 0], flow[k, c, 1])
            out[k, 13 + c] = _imbalance(flow[k, c, 2], flow[k, c, 3])
        for j in range(8):
            out[k, 26 + j] = acc[k, j]
        for j in range(3):
            out[k, 34 + j] = acc[k, 8 + j] / acc[k, 11] if acc[k, 11] > 0 else np.nan
    return out, second


# ------------------------------------------------------------------ seconds

@nb.njit(nogil=True, cache=True)
def _lambda_buy_sell(r: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Brennan et al. (2012): r = a + l_buy x 1(x>0) + l_sell x 1(x<0) + psi (D - D_1) + e."""
    a, b = np.zeros((4, 4)), np.zeros(4)
    previous = 0.0
    z = np.empty(4)
    for i in range(r.size):
        direction = np.sign(x[i])
        z[0] = 1.0
        z[1] = max(x[i], 0.0)
        z[2] = min(x[i], 0.0)
        z[3] = direction - previous
        previous = direction
        if i == 0:
            continue
        for u in range(4):
            b[u] += z[u] * r[i]
            for v in range(4):
                a[u, v] += z[u] * z[v]
    beta = solve(a, b)
    return beta[1], beta[2]


@nb.njit(nogil=True, cache=True)
def _high_low_spreads(p: np.ndarray, traded: np.ndarray, bucket: int) -> tuple[float, float]:
    """Abdi-Ranaldo (2017) and Corwin-Schultz (2012) spreads from consecutive buckets of
    one-second log prices; pairwise negative values are set to zero."""
    n = p.size // bucket
    high, low, close = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i in range(p.size):
        if traded[i]:
            j = i // bucket
            high[j] = p[i] if np.isnan(high[j]) else max(high[j], p[i])
            low[j] = p[i] if np.isnan(low[j]) else min(low[j], p[i])
            close[j] = p[i]
    chl, hl, count = 0.0, 0.0, 0
    c = 3 - 2 * np.sqrt(2.0)
    for j in range(n - 1):
        if np.isnan(close[j]) or np.isnan(close[j + 1]):
            continue
        eta0, eta1 = (high[j] + low[j]) / 2, (high[j + 1] + low[j + 1]) / 2
        chl += np.sqrt(max(4 * (close[j] - eta0) * (close[j] - eta1), 0.0))
        beta = (high[j] - low[j]) ** 2 + (high[j + 1] - low[j + 1]) ** 2
        gamma = (max(high[j], high[j + 1]) - min(low[j], low[j + 1])) ** 2
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / c - np.sqrt(gamma / c)
        hl += max(2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha)), 0.0)
        count += 1
    return (chl / count, hl / count) if count else (np.nan, np.nan)


@nb.njit(nogil=True, cache=True)
def _return_statistics(r: np.ndarray, out: np.ndarray) -> None:
    """Fourteen intraday-risk statistics, return autocorrelation, information discreteness
    and the Roll spread of the one-second returns ``r``."""
    n = r.size
    s = np.sort(r)
    d = r - r.mean()
    m2 = np.mean(d * d)
    out[0] = np.sqrt(np.sum(r * r))
    out[1] = np.mean(np.abs(r))
    if m2 > 0:
        skew, kurt = np.mean(d**3) / m2**1.5, np.mean(d**4) / m2**2
        out[2], out[3] = skew, kurt
        out[4] = n / 6 * (skew**2 + (kurt - 3) ** 2 / 4)
    q25, q50, q75 = quantile(s, 0.25), quantile(s, 0.5), quantile(s, 0.75)
    out[5] = q75 - q25
    if q75 > q25:
        out[6] = (q75 + q25 - 2 * q50) / (q75 - q25)
    out[7] = s[-1]
    out[8] = s[-min(5, n):].mean()
    var1, es1, _ = tail_statistics(s, 0.01)
    var5, es5, hill = tail_statistics(s, 0.05)
    out[9], out[10], out[11], out[12], out[13] = -var1, -var5, -es1, -es5, hill
    out[14] = _autocorr(r)
    out[15] = np.sign(np.sum(r)) * (np.mean(r < 0) - np.mean(r > 0))
    if n > 2:
        a, b = r[1:], r[:-1]
        cov = np.sum((a - a.mean()) * (b - b.mean())) / (n - 2)
        out[16] = 2 * np.sqrt(max(-cov, 0.0))


@nb.njit(nogil=True, cache=True)
def _seconds(second: np.ndarray, t_table: np.ndarray, bar_s: int, n_bar: int) -> np.ndarray:
    """Statistics of the one-second series, in the order of ``SECOND_COLUMNS``."""
    out = np.full((n_bar, 46), np.nan)
    n_sec = second.shape[0]
    traded = second[:, 0] > 0
    logp = np.full(n_sec, np.nan)  # last one-second log VWAP, carried forward
    ret = np.zeros(n_sec)
    buy_share = np.zeros(n_sec)
    has_ret = np.zeros(n_sec, np.bool_)
    previous, first = np.nan, np.nan
    w, mean, dev = 0.0, 0.0, 0.0  # expanding volume-weighted moments of price changes
    for s in range(n_sec):
        if traded[s]:
            p = np.log(second[s, 1] / second[s, 0])
            if np.isnan(previous):
                first = p
            else:
                ret[s] = p - previous
                has_ret[s] = True
                change, v = np.exp(p) - np.exp(previous), second[s, 0]
                w += v
                old = mean
                mean += v / w * (change - mean)
                dev += v * (change - old) * (change - mean)
                sigma = np.sqrt(dev / w)
                buy_share[s] = _t_cdf(change / sigma, t_table) if sigma > 0 else 0.5
            previous = p
        logp[s] = previous
    for k in range(n_bar):
        lo, hi = k * bar_s, (k + 1) * bar_s
        out[k, 0] = first
        idx = lo + np.flatnonzero(traded[lo:hi])
        out[k, 4] = idx.size
        out[k, 5] = 0
        if idx.size == 0:
            continue
        end = idx[-1]
        out[k, 1] = logp[end]
        out[k, 2] = logp[hi] if hi < n_sec and traded[hi] else logp[end]
        if second[end, 9] > 0:
            out[k, 3] = second[end, 8] / second[end, 9]
        sub = idx[has_ret[idx]]
        r = ret[sub]
        out[k, 5] = np.sum(r != 0)
        if r.size >= 2:
            _return_statistics(r, out[k, 6:23])
            net = second[sub, 6] - second[sub, 7]
            x = np.sign(net) * np.sqrt(np.abs(net))
            out[k, 23] = np.mean(np.abs(r) / second[sub, 1])
            sxx = np.sum(x * x)
            if sxx > 0:
                out[k, 24] = np.sum(x * r) / sxx
            out[k, 25], out[k, 26] = _lambda_buy_sell(r, net)
        vwap = logp[idx]
        gap_b, n_b, gap_s, n_s = 0.0, 0, 0.0, 0
        num, sh, eff, n_e = np.empty(idx.size), np.empty(idx.size), np.empty(idx.size), 0
        bvc, vol = 0.0, 0.0
        buckets = np.zeros(10)
        for j in range(idx.size):
            row = second[idx[j]]
            if row[4] > 0:
                gap_b += np.log(row[6] / row[4]) - vwap[j]
                n_b += 1
            if row[5] > 0:
                gap_s += vwap[j] - np.log(row[7] / row[5])
                n_s += 1
            num[j], sh[j] = _imbalance(row[2], row[3]), _imbalance(row[4], row[5])
            if row[9] > 0:
                eff[n_e] = row[8] / row[9]
                n_e += 1
            if has_ret[idx[j]]:
                net_v = row[0] * (2 * buy_share[idx[j]] - 1)
                bvc += net_v
                vol += row[0]
                buckets[(idx[j] - lo) * 10 // bar_s] += net_v
        if n_b:
            out[k, 27] = gap_b / n_b
        if n_s:
            out[k, 28] = gap_s / n_s
        out[k, 29], out[k, 30], out[k, 31] = _std(eff[:n_e]), _std(num), _std(sh)
        out[k, 32] = _autocorr(np.sign(sh))
        if vol > 0:
            out[k, 33], out[k, 34] = bvc / vol, np.sum(np.abs(buckets)) / vol
        block = second[lo:hi]
        out[k, 35] = _std(block[:, 4] - block[:, 5])
        out[k, 36], out[k, 37] = _std(block[:, 10]), _std(block[:, 0])
        out[k, 38] = np.mean(np.abs(np.diff(np.log1p(block[:, 10]))))
        out[k, 39] = np.mean(np.abs(np.diff(np.log1p(block[:, 0]))))
        grid = logp[max(lo - 1, 0):hi]
        grid = grid[~np.isnan(grid)]
        if grid.size > 30:
            out[k, 40] = variance_ratio(grid, 5, 1)
            out[k, 41] = variance_ratio(grid, 15, 1)
            out[k, 42] = variance_ratio(grid, 15, 5)
        out[k, 43] = _std(ret[lo:hi])
        out[k, 44], out[k, 45] = _high_low_spreads(logp[lo:hi], traded[lo:hi], 60)
    return out


# ------------------------------------------------------------------ quotes

@nb.njit(nogil=True, cache=True)
def _walk(price: np.ndarray, size: np.ndarray, mid: float, target: float, sign: int) -> float:
    """Dollar-volume-weighted relative half-spread up to ``target`` dollars of depth."""
    order = np.argsort(sign * price)
    dollars, weighted = 0.0, 0.0
    for i in order:
        take = min(price[i] * size[i], target - dollars)
        weighted += take * sign * (price[i] - mid) / mid
        dollars += take
        if dollars >= target:
            break
    return weighted / dollars


@nb.njit(nogil=True, cache=True)
def _quotes(ts: np.ndarray, num: np.ndarray, ex: np.ndarray, mid: np.ndarray, group: np.ndarray,
            bands: np.ndarray, targets: np.ndarray, bar_s: int, n_bar: int) -> np.ndarray:
    """Quote counts, depth snapshot in the last second with an update, and last-second midpoint."""
    out = np.full((n_bar, 29), np.nan)
    second = 1_000_000_000
    for k in range(n_bar):
        lo = np.searchsorted(ts, k * bar_s * second)
        end_ns = (k + 1) * bar_s * second
        hi = np.searchsorted(ts, end_ns)
        out[k, :5] = 0
        for i in range(lo, hi):
            out[k, 0] += 1
            gb, ga = group[ex[i, 0]], group[ex[i, 1]]
            if gb < 3:
                out[k, 1 + gb] += 1
            if ga < 3 and ga != gb:
                out[k, 1 + ga] += 1
            out[k, 4] += num[i, 2] + num[i, 3]
        # time-weighted midpoint over the last second of the interval
        start = end_ns - second
        j = np.searchsorted(ts, start, side="right") - 1
        area, weight, t = 0.0, 0.0, start
        while j < hi:
            stop = ts[j + 1] if j + 1 < hi else end_ns
            if j >= 0:
                area += mid[j] * (stop - t)
                weight += stop - t
            t = stop
            j += 1
        if weight > 0:
            out[k, 28] = np.log(area / weight)
        if hi == lo:
            continue
        last = ts[hi - 1] // second
        price, size = np.zeros((2, 64)), np.zeros((2, 64))
        i = hi - 1
        while i >= lo and ts[i] // second == last:  # latest quote of each exchange and side
            for side in range(2):
                e = ex[i, side]
                if size[side, e] == 0:
                    price[side, e], size[side, e] = num[i, side], num[i, 2 + side]
            i -= 1
        m = mid[hi - 1]
        for b in range(bands.size):
            counts, shares = np.zeros(2), np.zeros(2)
            for side in range(2):
                for e in range(64):
                    if size[side, e] > 0 and abs(price[side, e] / m - 1) <= bands[b]:
                        counts[side] += 1
                        shares[side] += size[side, e]
            out[k, 5 + b] = _imbalance(counts[0], counts[1])
            out[k, 10 + b] = _imbalance(shares[0], shares[1])
        depth = np.zeros((4, 2))
        for side in range(2):
            for e in range(64):
                depth[3, side] += size[side, e]
                if group[e] < 3:
                    depth[group[e], side] += size[side, e]
        out[k, 15] = _imbalance(depth[3, 0], depth[3, 1])
        for g in range(3):
            out[k, 16 + g] = _imbalance(depth[g, 0], depth[g, 1])
        out[k, 19] = np.log1p(depth[3, 0] + depth[3, 1])
        for b in range(targets.size):
            half = np.empty(2)
            for side in range(2):
                has = np.flatnonzero(size[side] > 0)
                half[side] = _walk(price[side][has], size[side][has], m, targets[b],
                                   -1 if side == 0 else 1)
            out[k, 20 + b] = half[0] + half[1]
            if half[0] > 0 and half[1] > 0:
                out[k, 24 + b] = np.log(half[0] / half[1])
    return out


def stock_day(trades: tuple[np.ndarray, np.ndarray, np.ndarray],
              quotes: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """The 78 x ``len(RAW_COLUMNS)`` table of one stock-day.

    Args:
        trades: Output of ``clean_trades``, times in nanoseconds since 9:30.
        quotes: Output of ``clean_quotes`` on the same clock.
    """
    ts, num, ex = trades
    qts, qnum, qex = quotes
    mid = (qnum[:, 0] + qnum[:, 1]) / 2
    by_trade, second = _trades(ts, num, ex, qts, mid, qnum[:, 0], qnum[:, 1], VENUE_GROUP,
                               np.array(cfg.LARGE_TRADE_DOLLARS), cfg.MAX_QUOTE_DEVIATION,
                               cfg.BAR_SECONDS, cfg.BARS_PER_DAY)
    by_second = _seconds(second, _T_CDF, cfg.BAR_SECONDS, cfg.BARS_PER_DAY)
    by_quote = _quotes(qts, qnum, qex, mid, VENUE_GROUP, np.array(cfg.DEPTH_BANDS),
                       np.array([*cfg.LARGE_TRADE_DOLLARS, np.inf]), cfg.BAR_SECONDS,
                       cfg.BARS_PER_DAY)
    table = np.hstack([by_trade, by_second, by_quote])
    assert table.shape == (cfg.BARS_PER_DAY, len(RAW_COLUMNS))
    return table


@nb.njit(nogil=True, cache=True)
def _closing(ts: np.ndarray, num: np.ndarray, bar_s: int, n_bar: int) -> np.ndarray:
    out = np.full(n_bar, np.nan)
    volume, dollars, current = 0.0, 0.0, np.int64(-1)
    for i in range(ts.size):
        s = ts[i] // 1_000_000_000
        if s != current:
            volume, dollars, current = 0.0, 0.0, s
        volume += num[i, 1]
        dollars += num[i, 0] * num[i, 1]
        out[min(s // bar_s, n_bar - 1)] = np.log(dollars / volume)
    return out


def closing_prices(ts: np.ndarray, num: np.ndarray) -> np.ndarray:
    """Log share-weighted price in the last traded second of each five-minute interval."""
    return _closing(ts, num, cfg.BAR_SECONDS, cfg.BARS_PER_DAY)
