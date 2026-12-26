"""Market-data access: ticks, reference data, factors and event data.

Trades, NBBO quotes, reference data, unadjusted daily dollar volume and splits come from the
Massive REST API, share counts and earnings releases from SEC EDGAR, factor returns from Kenneth
French's library, and stock-day measures from the files of their authors.  Everything downloaded
is cached outside the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing
import os
import re
import resource
import threading
import time
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numba as nb
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import requests
import urllib3
from dotenv import load_dotenv
from isal import igzip

from src import config as cfg
from src import characteristics, ticks

NEW_YORK = ZoneInfo("America/New_York")
RETRY_STATUSES = {429, 500, 502, 503, 504}
PAGE_LIMIT = 50_000  # rows, documented maximum of the trades and quotes endpoints
_LOCAL = threading.local()
_US_STATES = frozenset(
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH "
    "NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split())
_NOT_COMMON = re.compile(
    r"\bADR|DEPOSITARY|DEPOSITORY|HLDR|HOLDRS?\b|ISHARES|POWERSHARES|\bETF|\bFUND\b"
    r"|NASDAQ-100|\bUNITS?\b|\bPFD\b|PREFERRED|WARRANT|\bRIGHTS?\b|\bSPDR|PROSHARES", re.I)


class MarketDataError(RuntimeError):
    """A failed or malformed market-data request."""


def _session() -> requests.Session:
    """One authenticated HTTP session per thread."""
    if not hasattr(_LOCAL, "session"):
        load_dotenv()
        key = os.environ.get("MASSIVE_API_KEY")
        if not key:
            raise MarketDataError("MASSIVE_API_KEY is not set")
        session = requests.Session()
        session.headers.update({"Authorization": f"Bearer {key}", "Accept-Encoding": "gzip"})
        _LOCAL.session = session
    return _LOCAL.session


def massive_get_raw(url: str) -> bytes:
    """Decompressed body of one Massive GET request, with bounded retries.

    Args:
        url: Full URL or a path below the API root.
    """
    if url.startswith("/"):
        url = cfg.MASSIVE_API_ROOT + url
    if not url.startswith(cfg.MASSIVE_API_ROOT + "/"):
        raise MarketDataError("refusing to send the API key to another host")
    name, error = url.split("?")[0], ""
    for attempt in range(cfg.HTTP_ATTEMPTS):
        try:
            response = _session().get(url, timeout=120, stream=True)
            raw = response.raw.read(decode_content=False)
            if raw[:2] == b"\x1f\x8b":
                raw = igzip.decompress(raw)
        except (requests.RequestException, urllib3.exceptions.HTTPError, OSError, EOFError) as exc:
            error = type(exc).__name__
        else:
            if response.status_code == 200 and raw[:1] == b"{":
                return raw
            if response.status_code != 200 and response.status_code not in RETRY_STATUSES:
                raise MarketDataError(f"HTTP {response.status_code} for {name}: {raw[:200]!r}")
            error = f"HTTP {response.status_code}, {len(raw)} bytes"
        time.sleep(0.5 * 2**attempt)
    raise MarketDataError(f"{name}: {error} after {cfg.HTTP_ATTEMPTS} attempts")


def massive_get_all(path: str) -> list[dict[str, Any]]:
    """All rows of a paginated Massive endpoint."""
    rows: list[dict[str, Any]] = []
    url: str | None = path
    seen: set[str] = set()
    while url:
        if url in seen:
            raise MarketDataError("repeated pagination URL")
        seen.add(url)
        answer = json.loads(massive_get_raw(url))
        rows.extend(answer.get("results") or [])
        url = answer.get("next_url")
    return rows


# --------------------------------------------------------------------------- tick parsing

@nb.njit(nogil=True, cache=True)
def _number(buf: np.ndarray, i: int) -> tuple[int, int, int]:
    """Parse a JSON number at ``i``: integer mantissa, decimal exponent, end position."""
    mantissa, exponent, negative, fraction = 0, 0, False, False
    while True:
        c = buf[i]
        if 48 <= c <= 57:
            mantissa = mantissa * 10 + (np.int64(c) - 48)
            if fraction:
                exponent -= 1
        elif c == 46:
            fraction = True
        elif c == 45:
            negative = True
        elif c == 101 or c == 69:  # e or E
            i += 1
            sign, value = 1, 0
            while True:
                c = buf[i]
                if c == 45:
                    sign = -1
                elif 48 <= c <= 57:
                    value = value * 10 + (np.int64(c) - 48)
                elif c != 43:
                    break
                i += 1
            exponent += sign * value
            break
        else:
            break
        i += 1
    return (-mantissa if negative else mantissa), exponent, i


@nb.njit(nogil=True, cache=True)
def _scale(mantissa: int, exponent: int) -> float:
    """Correctly rounded value of a short decimal."""
    if exponent < 0:
        return mantissa / 10.0 ** (-exponent)
    return mantissa * 10.0**exponent


@nb.njit(nogil=True, cache=True)
def _parse(buf: np.ndarray, quotes: bool, ts: np.ndarray, num: np.ndarray, ids: np.ndarray,
           cond: np.ndarray) -> tuple[int, int]:
    """Parse the ``results`` array of a trades or quotes page into preallocated columns.

    ``num`` holds (price, size) or (bid, ask, bid size, ask size); ``ids`` holds
    (exchange, correction) or (bid exchange, ask exchange); ``cond`` is a bit mask of
    condition codes, with bit 63 for codes of 63 and above.  Returns the number of
    rows and the position where the array ends.
    """
    n_buf = buf.size
    i = 0
    while i + 10 < n_buf and not (buf[i] == 34 and buf[i + 1] == 114 and buf[i + 4] == 117
                                  and buf[i + 7] == 115 and buf[i + 8] == 34):  # "results"
        i += 1
    if i + 10 >= n_buf:
        return 0, 0
    i += 10
    if buf[i] != 91:
        return 0, i
    i += 1
    row = 0
    while True:
        c = buf[i]
        if c == 93:
            return row, i
        if c != 123:
            i += 1
            continue
        i += 1
        ids[row, 0] = 0
        ids[row, 1] = 0
        cond[row] = 0
        while buf[i] != 125:
            if buf[i] != 34:
                i += 1
                continue
            start = i + 1
            i = start
            while buf[i] != 34:
                i += 1
            length = i - start
            c0, c1 = buf[start], buf[start + 1]
            i += 2  # closing quote and colon
            v = buf[i]
            if v == 34:
                i += 1
                while buf[i] != 34:
                    i += 1
                i += 1
            elif v == 91:
                is_cond = length == 10 and c0 == 99
                i += 1
                while buf[i] != 93:
                    if buf[i] == 44:
                        i += 1
                        continue
                    value, _, i = _number(buf, i)
                    if is_cond:
                        cond[row] |= np.uint64(1) << np.uint64(min(max(value, 0), 63))
                i += 1
            elif v == 110 or v == 116 or v == 102:  # null, true, false
                while buf[i] != 44 and buf[i] != 125:
                    i += 1
            else:
                value, exponent, i = _number(buf, i)
                if length == 13 and c0 == 115:  # sip_timestamp
                    ts[row] = value
                elif quotes:
                    if c0 == 98 or c0 == 97:  # bid_*, ask_*
                        side = 0 if c0 == 98 else 1
                        if length == 12:
                            ids[row, side] = value
                        elif length == 9:
                            num[row, side] = _scale(value, exponent)
                        elif length == 8:
                            num[row, 2 + side] = _scale(value, exponent)
                elif length == 5 and c0 == 112:
                    num[row, 0] = _scale(value, exponent)
                elif length == 4 and c0 == 115:
                    num[row, 1] = _scale(value, exponent)
                elif length == 8 and c0 == 101:
                    ids[row, 0] = value
                elif length == 10 and c0 == 99 and c1 == 111:  # correction
                    ids[row, 1] = value
        row += 1
        i += 1


Ticks = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def parse_page(body: bytes, quotes: bool) -> tuple[Ticks, str | None]:
    """Columns of one trades or quotes page and the URL of the next page."""
    ts = np.empty(PAGE_LIMIT, np.int64)
    num = np.zeros((PAGE_LIMIT, 4 if quotes else 2), np.float64)
    ids = np.empty((PAGE_LIMIT, 2), np.int16)
    cond = np.empty(PAGE_LIMIT, np.uint64)
    rows, end = _parse(np.frombuffer(body, np.uint8), quotes, ts, num, ids, cond)
    match = re.search(rb'"next_url":"([^"]+)"', body[:300] + body[end:])
    columns = (ts[:rows].copy(), num[:rows].copy(), ids[:rows].copy(), cond[:rows].copy())
    return columns, match.group(1).decode() if match else None


def _slice(ticker: str, kind: str, start_ns: int, end_ns: int) -> list[Ticks]:
    """All pages of one time slice [start, end)."""
    url: str | None = (f"/v3/{kind}/{ticker}?timestamp.gte={start_ns}&timestamp.lt={end_ns}"
                       f"&limit={PAGE_LIMIT}&order=asc&sort=timestamp")
    pages = []
    while url:
        columns, url = parse_page(massive_get_raw(url), kind == "quotes")
        pages.append(columns)
    return pages


def session_open_ns(date: str) -> int:
    """UTC nanoseconds of 9:30 New York time on ``date``."""
    return int(pd.Timestamp(f"{date} 09:30", tz=NEW_YORK).value)


def load_ticks(ticker: str, date: str, kind: str, slices: int, pool: ThreadPoolExecutor) -> Ticks:
    """Regular-hours trades or NBBO quotes of one stock-day, sorted by SIP time.

    Args:
        ticker: Symbol in force on ``date``.
        date: Trading day, YYYY-MM-DD.
        kind: ``trades`` or ``quotes``.
        slices: Number of time slices requested in parallel.
        pool: Thread pool for the slices.

    Returns:
        ``(ts, num, ids, cond)`` as documented in ``_parse``; ``ts`` is in nanoseconds
        since 9:30 New York time.
    """
    if kind not in ("trades", "quotes"):
        raise ValueError(kind)
    open_ns = session_open_ns(date)
    edges = open_ns + np.linspace(0, cfg.SESSION_SECONDS, slices + 1).astype(np.int64) * 10**9
    parts = pool.map(lambda j: _slice(ticker, kind, int(edges[j]), int(edges[j + 1])),
                     range(slices))
    pages = [page for part in parts for page in part]
    ts, num, ids, cond = (np.concatenate([p[k] for p in pages]) for k in range(4))
    ts -= open_ns
    if ts.size and (np.diff(ts) < 0).any():
        order = np.argsort(ts, kind="stable")
        ts, num, ids, cond = ts[order], num[order], ids[order], cond[order]
    return ts, num, ids, cond


# --------------------------------------------------------------------------- reference data

def _cached(name: str, build: Callable[[], Any]) -> Any:
    """Load a pickled object from the cache, or build and store it."""
    path = Path(cfg.CACHE_DIR) / "ref" / f"{name}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    value = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    pd.to_pickle(value, temporary)
    temporary.replace(path)
    return value


def full_sessions(start: str, end: str) -> list[str]:
    """Full NYSE trading days in [start, end]; early-closing days are dropped."""
    schedule = mcal.get_calendar("NYSE").schedule(start, end)
    length = schedule["market_close"] - schedule["market_open"]
    return [f"{d:%Y-%m-%d}" for d in schedule.index[length == pd.Timedelta(hours=6.5)]]


def daily_summary(date: str) -> pd.DataFrame:
    """Unadjusted close, dollar volume and trade count of every stock on ``date``."""
    def build() -> pd.DataFrame:
        path = f"/v2/aggs/grouped/locale/us/market/stocks/{date}?adjusted=false"
        rows = [r for r in json.loads(massive_get_raw(path)).get("results", []) if r.get("vw")]
        if not rows:
            raise MarketDataError(f"no daily summary for {date}")
        table = pd.DataFrame(rows).drop_duplicates("T").set_index("T")
        return pd.DataFrame({"close": table["c"], "dollar_volume": table["v"] * table["vw"],
                             "trades": table["n"].fillna(0)})
    return _cached(f"daily_{date}", build)


def _reference(date: str) -> dict[str, dict[str, Any]]:
    """Securities listed on ``date``: type, name, CIK and primary exchange by ticker."""
    keep = ("type", "name", "cik", "primary_exchange")
    path = f"/v3/reference/tickers?market=stocks&date={date}&active=true&limit=1000"
    return _cached(f"tickers_{date}", lambda: {
        r["ticker"]: {k: r.get(k) for k in keep} for r in massive_get_all(path)})


def _details(ticker: str, date: str) -> dict[str, Any]:
    """Ticker details in force on ``date``; empty when the provider has no record."""
    def build() -> dict[str, Any]:
        try:
            answer = massive_get_raw(f"/v3/reference/tickers/{ticker}?date={date}")
        except MarketDataError as exc:
            if "HTTP 404" in str(exc):
                return {}
            raise
        return json.loads(answer).get("results") or {}
    return _cached(f"details_{ticker}_{date[:4]}", build)


def _sec_json(path: str) -> dict[str, Any]:
    """One SEC EDGAR document; empty when it does not exist."""
    for attempt in range(cfg.HTTP_ATTEMPTS):
        try:
            answer = requests.get(f"{cfg.SEC_ROOT}/{path}", timeout=60,
                                  headers={"User-Agent": cfg.SEC_USER_AGENT})
        except requests.RequestException:
            answer = None
        if answer is not None and answer.status_code == 200:
            return answer.json()
        if answer is not None and answer.status_code == 404:
            return {}
        time.sleep(0.5 * 2**attempt)
    raise MarketDataError(f"SEC EDGAR: no answer for {path}")


def issuer(cik: str) -> dict[str, Any]:
    """State of incorporation, industry code and reported share counts of an SEC registrant.

    ``shares`` holds (filing date, shares outstanding) in force at each filing.
    """
    def build() -> dict[str, Any]:
        profile = _sec_json(f"submissions/CIK{int(cik):010d}.json")
        shares: list[tuple[str, float]] = []
        for concept in ("dei/EntityCommonStockSharesOutstanding",
                        "us-gaap/CommonStockSharesOutstanding",
                        "us-gaap/WeightedAverageNumberOfSharesOutstandingBasic"):
            facts = _sec_json(f"api/xbrl/companyconcept/CIK{int(cik):010d}/{concept}.json")
            rows = facts.get("units", {}).get("shares", [])
            latest: dict[str, tuple[str, float]] = {}
            for row in rows:
                if row["val"] > 0 and row["end"] >= latest.get(row["filed"], ("", 0))[0]:
                    latest[row["filed"]] = (row["end"], float(row["val"]))
            candidate = sorted((filed, value) for filed, (_, value) in latest.items())
            if len(candidate) > len(shares):
                shares = candidate
            if len(shares) >= 8:
                break
        if shares:  # drop filings with a misplaced decimal
            typical = float(np.median([value for _, value in shares]))
            shares = [row for row in shares if 0.01 < row[1] / typical < 100]
        return {"name": profile.get("name"), "state": profile.get("stateOfIncorporation"),
                "sic": profile.get("sic"), "shares": shares}
    return _cached(f"sec_{int(cik)}", build)


def splits(ticker: str) -> list[tuple[str, float]]:
    """(execution date, new shares per old share) of every split of ``ticker``."""
    path = f"/v3/reference/splits?ticker={ticker}&limit=1000"
    return _cached(f"splits_{ticker}", lambda: sorted(
        (r["execution_date"], r["split_to"] / r["split_from"]) for r in massive_get_all(path)))


def split_factor(ticker: str, after: str, until: str) -> float:
    """New shares per old share accumulated over splits executed in (after, until]."""
    return float(np.prod([f for day, f in splits(ticker) if after < day <= until] or [1.0]))


def _reported_shares(ticker: str, cik: str, date: str) -> float:
    """Shares outstanding on ``date`` from the latest filing, adjusted for later splits.

    Before the first tagged filing (2009) the earliest reported count is used with the
    splits in between undone; without tagged filings the provider's own count is used.
    """
    reported = issuer(cik)["shares"]
    known = [row for row in reported if row[0] < date]
    if known:
        return known[-1][1] * split_factor(ticker, known[-1][0], date)
    if reported:
        return reported[0][1] / split_factor(ticker, date, reported[0][0])
    record = _details(ticker, date)
    return float(record.get("share_class_shares_outstanding")
                 or record.get("weighted_shares_outstanding") or np.nan)


def shares_outstanding(ticker: str, cik: str, date: str, dollar_volume: float,
                       price: float) -> float:
    """Shares outstanding, or NaN when the count implies a daily turnover above one half."""
    shares = _reported_shares(ticker, cik, date)
    return shares if dollar_volume <= 0.5 * shares * price else np.nan


def _listing(ticker: str, date: str) -> dict[str, Any]:
    """Reference record on ``date``, or one year later or earlier when it has a gap."""
    for shift in (0, 1, -1):
        day = f"{pd.Timestamp(date) + pd.DateOffset(years=shift):%Y-%m-%d}"
        record = _reference(day).get(ticker) if shift == 0 else None
        record = dict(record or _details(ticker, day))
        if record and not record.get("cik"):
            record["cik"] = _details(ticker, day).get("cik")
        if record.get("cik"):
            return record
    return {}


def common_stock_issuer(ticker: str, date: str) -> str | None:
    """CIK of a US-incorporated common stock, or ``None`` for any other security.

    Provider types other than common stock are rejected.  Listings without a type are
    accepted when the issuer is an operating company by its industry code and the name
    does not mark a depositary receipt, fund or unit.
    """
    record = _listing(ticker, date)
    if not record or record.get("type") not in (None, "CS"):
        return None
    if _NOT_COMMON.search(record.get("name") or ""):
        return None
    cik = str(record["cik"])
    profile = issuer(cik)
    if profile["state"] not in _US_STATES or not profile["sic"]:
        return None
    return None if profile["sic"] in ("6798", "6221", "6726", "6189") else cik


def month_days(month: str, days: int) -> tuple[list[str], list[str]]:
    """Sampled sessions of ``month`` and the ``RANKING_DAYS`` sessions before them.

    ``days`` consecutive full sessions are taken; the block's position rotates over the
    months so that all weekdays and month-end windows are covered.  0 keeps every session.
    """
    first = pd.Timestamp(month)
    sessions = full_sessions(f"{first:%Y-%m-%d}", f"{first + pd.offsets.MonthEnd(1):%Y-%m-%d}")
    before = full_sessions(f"{first - pd.Timedelta(days=30):%Y-%m-%d}",
                           f"{first - pd.Timedelta(days=1):%Y-%m-%d}")
    start = 0
    if days:
        index = (first.year - 2003) * 12 + first.month
        start = index * 5 % (len(sessions) - days + 1)
        sessions_kept = sessions[start:start + days]
    else:
        sessions_kept = sessions
    return sessions_kept, (before + sessions[:start])[-cfg.RANKING_DAYS:]


def monthly_universe(month: str, size: int, days: int) -> tuple[pd.DataFrame, list[str]]:
    """Common stocks of one month, ranked by dollar volume over the preceding sessions.

    Returns the table (ticker, cik, dollar_volume, trades, shares) and the tickers of the
    ranking that have no reference record.
    """
    _, before = month_days(month, days)
    date = before[-1]
    tables = [daily_summary(day) for day in before]
    ranking = pd.concat([t["dollar_volume"] for t in tables], axis=1).sum(axis=1)
    ranking = ranking[ranking.index.isin(tables[-1].index[tables[-1]["close"] >= cfg.MIN_PRICE])]
    ranking = ranking.sort_values(ascending=False) / len(before)
    rows, unknown = [], []
    for ticker, volume in ranking.items():
        if size and len(rows) == size:
            break
        if not _listing(ticker, date):
            unknown.append(ticker)
            continue
        cik = common_stock_issuer(ticker, date)
        if cik is not None:
            rows.append({"ticker": ticker, "cik": cik, "dollar_volume": volume,
                         "trades": tables[-1]["trades"][ticker],
                         "shares": shares_outstanding(ticker, cik, date, volume,
                                                      tables[-1]["close"][ticker])})
    return pd.DataFrame(rows), unknown


# --------------------------------------------------------------------------- factors, daily measures, events

def _download(url: str, path: Path) -> None:
    """Store a public file at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, stream=True, timeout=120) as answer:
        if answer.status_code != 200:
            raise MarketDataError(f"{url}: HTTP {answer.status_code}")
        with path.open("wb") as target:
            for block in answer.iter_content(1 << 20):
                target.write(block)


def _french_daily(name: str) -> pd.DataFrame:
    """One daily factor file of Kenneth French's library, in decimal returns."""
    def build() -> pd.DataFrame:
        answer = requests.get(f"{cfg.FRENCH_ROOT}/{name}_CSV.zip", timeout=60,
                              headers={"User-Agent": "Mozilla/5.0"})
        answer.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(answer.content)) as archive:
            lines = archive.read(archive.namelist()[0]).decode("latin-1").splitlines()
        rows = [line.split(",") for line in lines if re.match(r"\s*\d{8}\s*,", line)]
        header = next(line for line in lines if re.match(r"\s*,\s*\S", line))
        table = pd.DataFrame(rows, columns=["date", *(c.strip() for c in header.split(",")[1:])])
        table.index = pd.to_datetime(table.pop("date").str.strip()).dt.strftime("%Y-%m-%d")
        return table.astype(float) / 100
    return _cached(f"french_{name}", build)


def daily_factors(dates: list[str]) -> np.ndarray:
    """MKT-RF, SMB, HML, RMW, CMA and MOM on ``dates`` as an array (day, factor)."""
    five = _french_daily("F-F_Research_Data_5_Factors_2x3_daily")
    table = five.join(_french_daily("F-F_Momentum_Factor_daily"), how="inner")
    table = table.rename(columns={"Mom": "MOM", "Mkt-RF": "MKT"})
    return table.loc[dates, list(cfg.FACTORS)].to_numpy()


def previous_sessions(dates: list[str]) -> list[str]:
    """Trading day before each date, early-closing days included."""
    start = pd.Timestamp(min(dates)) - pd.Timedelta(days=15)
    sessions = mcal.get_calendar("NYSE").schedule(start, max(dates)).index.strftime("%Y-%m-%d")
    return [sessions[sessions.get_loc(date) - 1] for date in dates]


def _author_file(name: str, dates: list[str]) -> pd.DataFrame:
    """Rows of one public stock-day file on ``dates``; the full file is deleted after reading.

    Args:
        name: Key of the file: ``ITI``, ``HFOIV``, ``QIDRes``, ``MIA`` or ``CPIE``.
        dates: Trading days kept.
    """
    url, member, layout, date_column, columns = {
        "ITI": (cfg.ITI_URL, "ITIs_extended_1993_2024.csv", "%Y-%m-%d", "date",
                ["permno", "ITI(13D)", "ITI(impatient)", "ITI(short)"]),
        "HFOIV": (cfg.HFOIV_URL, "HFOIV.csv", "%Y-%m-%d", "date", ["permno", "HFOIV"]),
        "QIDRes": (cfg.QIDRES_URL, "QID_QIDRes_2010-2019.csv", "%Y%m%d", "date",
                   ["permno", "symbol", "qid10ms_res"]),
        "MIA": (cfg.MIA_URL, "", "%-m/%-d/%Y", "DATE", ["PERMNO", "MIA"]),
        "CPIE": (cfg.CPIE_URL, "cpie_daily.csv", "%Y%m%d", "date", ["permno", "cpie_pin", "cpie_dy"]),
    }[name]

    def build() -> pd.DataFrame:
        path = Path(cfg.CACHE_DIR) / "authors" / f"{name}.download"
        if not path.exists():
            partial = path.with_suffix(".partial")
            _download(url, partial)
            partial.replace(path)
        wanted = {f"{pd.Timestamp(date):{layout}}": date for date in dates}
        source = zipfile.ZipFile(path).open(_member(path, member)) if member else path
        parts = []
        for chunk in pd.read_csv(source, usecols=[date_column, *columns], chunksize=1_000_000,
                                 dtype={date_column: str}):
            chunk["date"] = chunk[date_column].map(wanted)
            parts.append(chunk.loc[chunk["date"].notna(), ["date", *columns]])
        table = pd.concat(parts, ignore_index=True).rename(columns={"PERMNO": "permno"})
        if table.empty:
            raise MarketDataError(f"{name}: no row on the requested dates")
        path.unlink()
        return table
    key = hashlib.sha256(" ".join(sorted(dates)).encode()).hexdigest()[:12]
    return _cached(f"author_{name}_{key}", build)


def _member(path: Path, name: str) -> str:
    """Full name of the archive member that ends with ``name``."""
    with zipfile.ZipFile(path) as archive:
        return next(n for n in archive.namelist() if n.endswith(name))


def permno_links(universes: pd.DataFrame, quotes: pd.DataFrame) -> dict[tuple[str, str], int]:
    """PERMNO by (issuer CIK, ticker root) from the symbols of the QIDRes file.

    The file lists symbol and PERMNO together for 2010-2019.  A stock linked there keeps its
    PERMNO in other years while the issuer and the share class are unchanged.

    Args:
        universes: Columns month, date, ticker, cik.
        quotes: The QIDRes rows with date, symbol and permno.
    """
    symbols = quotes.assign(symbol=quotes["symbol"].str.replace(r"[^A-Z]", "", regex=True))
    symbols = symbols.drop_duplicates(["date", "symbol"])[["date", "symbol", "permno"]]
    held = universes.assign(symbol=universes["ticker"].str.replace(r"[^A-Z]", "", regex=True))
    linked = held.merge(symbols, on=["date", "symbol"])
    links = linked.drop_duplicates(["cik", "ticker"], keep="last")
    out = {(c, t): int(p) for c, t, p in zip(links["cik"], links["ticker"], links["permno"])}
    single = links.groupby("cik")["permno"].agg(["nunique", "first"])
    for cik, row in single[single["nunique"] == 1].iterrows():
        out[(cik, "")] = int(row["first"])  # issuers with one share class survive ticker changes
    return out


DAILY_MEASURES = {"ITI(13D)": "ITI", "ITI(impatient)": "ITI", "ITI(short)": "ITI", "QIDRes": "QIDRes",
                  "MIA": "MIA", "CPIE(PIN)": "CPIE", "CPIE(DY)": "CPIE", "HFOIV": "HFOIV"}


def daily_measures(months: list[str], size: int, days: int) -> dict[str, dict[str, np.ndarray]]:
    """Published stock-day measures of informed trading and inventory risk, lagged one day.

    Returns, by month and measure, arrays (stock, sampled day) with the value of the trading
    day before each sampled day; NaN where the source has no value.  QIDRes is multiplied by
    -1, so that it increases with informed trading.
    """
    def build() -> dict[str, dict[str, np.ndarray]]:
        metas = {m: load_month(m, size, days) for m in months}
        lagged = {m: previous_sessions(meta["dates"][1:]) for m, meta in metas.items()}
        sampled = [d for m in pd.period_range(cfg.FIRST_TEST_MONTH, cfg.LAST_MONTH, freq="M")
                   for d in month_days(str(m), days)[0]]
        wanted = sorted(set(previous_sessions(sampled)))
        tables = {name: _author_file(name, wanted) for name in sorted(set(DAILY_MEASURES.values()))}
        universes = pd.concat([metas[m]["universe"][["ticker", "cik"]].assign(date=d)
                               for m in months for d in lagged[m]], ignore_index=True)
        links = permno_links(universes, tables["QIDRes"])
        tables["QIDRes"]["qid10ms_res"] *= -1
        names = {"QIDRes": "qid10ms_res", "CPIE(PIN)": "cpie_pin", "CPIE(DY)": "cpie_dy"}
        series = {}
        for measure, source in DAILY_MEASURES.items():
            table = tables[source].drop_duplicates(["date", "permno"]).set_index(["date", "permno"])
            series[measure] = table[names.get(measure, measure)]
        out: dict[str, dict[str, np.ndarray]] = {}
        for m, meta in metas.items():
            universe = meta["universe"]
            permno = [links.get((c, t), links.get((c, ""), -1))
                      for c, t in zip(universe["cik"], universe["ticker"])]
            out[m] = {"permno": np.array(permno)}
            for measure, values in series.items():
                out[m][measure] = np.column_stack([
                    values.reindex(pd.MultiIndex.from_product([[d], permno])).to_numpy(float)
                    for d in lagged[m]])
        return out
    return _cached(f"daily_measures_n{size}_d{days}_{months[0]}_{months[-1]}", build)


def earnings_releases(cik: str) -> list[str]:
    """Trading days on which earnings releases reach the market, from EDGAR.

    A release is a Form 8-K with item 2.02 (results of operations); one accepted at or after
    16:00 New York time belongs to the next trading day.
    """
    def build() -> list[str]:
        filings = _sec_json(f"submissions/CIK{int(cik):010d}.json").get("filings", {})
        pages = [filings.get("recent", {})]
        pages += [_sec_json(f"submissions/{f['name']}") for f in filings.get("files", [])]
        stamps = [stamp for page in pages
                  for form, items, stamp in zip(page.get("form", []), page.get("items", []),
                                                page.get("acceptanceDateTime", []))
                  if form == "8-K" and "2.02" in items.split(",")]
        if not stamps:
            return []
        local = pd.DatetimeIndex(pd.to_datetime(stamps, utc=True)).tz_convert(NEW_YORK)
        # sessions are searched from the calendar day on which the release can still be traded
        day = (local + pd.Timedelta(hours=8)).tz_localize(None).normalize()
        sessions = mcal.get_calendar("NYSE").schedule(cfg.FIRST_MONTH, "2026-01-31").index
        at = sessions.searchsorted(day)
        return sorted({f"{sessions[i]:%Y-%m-%d}" for i in at if i < len(sessions)})
    return _cached(f"earnings_{int(cik)}", build)


NO_RELEASE, PRE_RELEASE, RELEASE, POST_RELEASE = 0, 1, 2, 3


def release_groups(month: str, size: int, days: int) -> np.ndarray:
    """Position of each stock-day relative to earnings releases (Section 6.2).

    Returns an array (stock, sampled day) of ``NO_RELEASE``, ``PRE_RELEASE`` (trading day
    before a release), ``RELEASE`` or ``POST_RELEASE`` (day after, in no group); -1 for issuers
    without any earnings filing on EDGAR.
    """
    meta = load_month(month, size, days)
    dates = meta["dates"][1:]
    sessions = mcal.get_calendar("NYSE").schedule(
        pd.Timestamp(dates[0]) - pd.Timedelta(days=15),
        pd.Timestamp(dates[-1]) + pd.Timedelta(days=15)).index.strftime("%Y-%m-%d")
    out = np.full((len(meta["universe"]), len(dates)), -1, np.int8)
    for i, cik in enumerate(meta["universe"]["cik"]):
        releases = set(earnings_releases(cik))
        for d, date in enumerate(dates):
            k = sessions.get_loc(date)
            if not releases:
                continue
            out[i, d] = (RELEASE if date in releases else PRE_RELEASE if sessions[k + 1] in releases
                         else POST_RELEASE if sessions[k - 1] in releases else NO_RELEASE)
    return out


# --------------------------------------------------------------------------- tick panel

MonthTicks = dict[str, Any]


def _stock_day(ticker: str, date: str, trades: float, pool: ThreadPoolExecutor) -> np.ndarray:
    """Interval table of one stock-day; all NaN when the stock did not trade."""
    slices = [int(np.clip(np.ceil(m * trades / PAGE_LIMIT), 1, 24)) for m in (1.0, 3.0)]
    raw = load_ticks(ticker, date, "trades", slices[0], pool)
    clean = ticks.clean_trades(*raw, odd_lots=date >= cfg.ODD_LOT_START)
    if clean[0].size == 0:
        return np.full((cfg.BARS_PER_DAY, len(ticks.RAW_COLUMNS)), np.nan)
    quotes = load_ticks(ticker, date, "quotes", slices[1], pool)
    return ticks.stock_day(clean, ticks.clean_quotes(*quotes[:3]))


def _market_day(date: str, pool: ThreadPoolExecutor) -> np.ndarray:
    """Log price of the market proxy in the last traded second of each interval."""
    raw = load_ticks(cfg.MARKET_TICKER, date, "trades", 16, pool)
    clean = ticks.clean_trades(*raw, odd_lots=date >= cfg.ODD_LOT_START)
    return ticks.closing_prices(*clean[:2])


def market_open(date: str) -> float:
    """Log price of the market proxy in the first traded second of ``date``."""
    def build() -> float:
        start = session_open_ns(date)
        path = (f"/v3/trades/{cfg.MARKET_TICKER}?timestamp.gte={start}"
                f"&timestamp.lt={start + 60 * 10**9}&limit=5000&order=asc&sort=timestamp")
        page, _ = parse_page(massive_get_raw(path), quotes=False)
        ts, num, _ = ticks.clean_trades(*page, odd_lots=date >= cfg.ODD_LOT_START)
        seconds = (ts - start) // 10**9
        first = seconds == seconds[0]
        return float(np.log(np.average(num[first, 0], weights=num[first, 1])))
    return _cached(f"open_{cfg.MARKET_TICKER}_{date}", build)


def load_month(month: str, size: int, days: int) -> MonthTicks:
    """Interval building blocks of one month, downloaded once and cached.

    Returns a dictionary with ``universe`` (table of ``monthly_universe``), ``unknown``,
    ``dates`` (one warm-up session followed by the sampled sessions), ``raw`` (stock, day,
    interval, ``RAW_COLUMNS``), ``market`` (day, interval) log prices of the market proxy,
    ``market_open`` (day) its opening log prices,
    ``previous_close`` (stock, day) log prices in the share terms of the day and
    ``shares`` (stock, day).
    """
    folder = Path(cfg.CACHE_DIR) / "ticks" / f"n{size}_d{days}"
    raw_path, meta_path = folder / f"{month}.npy", folder / f"{month}.pkl"
    if meta_path.exists():
        meta = pd.read_pickle(meta_path)
        opening = np.array([market_open(date) for date in meta["dates"]])
        return {**meta, "market_open": opening, "raw": np.load(raw_path, mmap_mode="r")}
    universe, unknown = monthly_universe(month, size, days)
    sampled, before = month_days(month, days)
    dates = [before[-1], *sampled]
    previous = [before[-2], *dates[:-1]]
    tickers = list(universe["ticker"])
    raw = np.empty((len(tickers), len(dates), cfg.BARS_PER_DAY, len(ticks.RAW_COLUMNS)), np.float32)
    with ThreadPoolExecutor(cfg.SLICE_THREADS) as slices, ThreadPoolExecutor(cfg.DAY_THREADS) as pool:
        market = [pool.submit(_market_day, date, slices) for date in dates]
        jobs = {(i, d): pool.submit(_stock_day, ticker, date, universe["trades"][i], slices)
                for i, ticker in enumerate(tickers) for d, date in enumerate(dates)}
        for (i, d), job in jobs.items():
            raw[i, d] = job.result()
        market_prices = np.stack([job.result() for job in market])
    close = np.array([[daily_summary(p)["close"].get(t, np.nan) for p in previous] for t in tickers])
    factor = np.array([[split_factor(t, p, d) for p, d in zip(previous, dates)] for t in tickers])
    growth = np.array([[split_factor(t, before[-1], d) for d in dates] for t in tickers])
    meta = {"universe": universe, "unknown": unknown, "dates": dates, "market": market_prices,
            "previous_close": np.log(close / factor),
            "shares": universe["shares"].to_numpy()[:, None] * growth}
    folder.mkdir(parents=True, exist_ok=True)
    np.save(raw_path, raw)
    pd.to_pickle(meta, meta_path)
    return {**meta, "market_open": np.array([market_open(d) for d in dates]), "raw": raw}


def build_panel(month_ticks: MonthTicks, month: str) -> dict[str, np.ndarray]:
    """Prediction panel of the stocks in ``month_ticks``."""
    first = pd.Timestamp(month)
    sessions = full_sessions(str((first - pd.DateOffset(months=1)).date()),
                             str((first + pd.DateOffset(months=2, days=-1)).date()))
    panel = characteristics.month_panel(month_ticks, sessions)
    panel["ticker"] = np.array(month_ticks["universe"]["ticker"], str)
    return panel


def load_largest(month: str, size: int, stored: int, days: int) -> dict[str, np.ndarray]:
    """Panel of the ``size`` most traded stocks among the ``stored`` stocks of a month."""
    whole = load_month(month, stored, days)
    part = {key: whole[key][:size] for key in ("universe", "raw", "previous_close", "shares")}
    return build_panel({**whole, **part}, month)


def load_panel(month: str, size: int, days: int) -> dict[str, np.ndarray]:
    """Prediction panel of one month (see ``characteristics.month_panel``), cached."""
    folder = Path(cfg.CACHE_DIR) / "panel" / f"n{size}_d{days}"
    path = folder / f"{month}.npz"
    if path.exists():
        with np.load(path) as stored:
            return dict(stored)
    panel = build_panel(load_month(month, size, days), month)
    folder.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.tmp.npz")  # parallel readers never see a partial file
    np.savez(partial, **panel)
    partial.rename(path)
    return panel


def universe_gaps(months: list[str], size: int, days: int) -> pd.DataFrame:
    """Names of the monthly universes with incomplete reference data.

    Returns one row per ticker and gap: ``no reference record`` for traded names left out because
    their security type is unknown, ``no share count`` for stocks whose share-scaled
    characteristics are missing, with the number of months and the first and last of them.
    """
    rows = []
    for month in months:
        stored = load_month(month, size, days)
        universe = stored["universe"]
        no_shares = universe["ticker"][universe["shares"].isna()]
        rows += [(ticker, "no reference record", month) for ticker in stored["unknown"]]
        rows += [(ticker, "no share count", month) for ticker in no_shares]
    gaps = pd.DataFrame(rows, columns=["ticker", "gap", "month"])
    table = gaps.groupby(["gap", "ticker"])["month"].agg(months="count", first="min", last="max")
    return table.sort_values(["gap", "months"], ascending=[True, False]).reset_index()


def sample_months() -> list[str]:
    """Every month from the first training month to the last test month."""
    return [str(m) for m in pd.period_range(cfg.FIRST_MONTH, cfg.LAST_MONTH, freq="M")]


def _prefetch(job: tuple[str, int, int]) -> str:
    """Download one month and report the time and the peak memory of the worker."""
    start = time.time()
    month = load_month(*job)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return (f"{job[0]}: {month['raw'].shape[0]} stocks, {month['dates']}, no reference record: "
            f"{month['unknown']}, {time.time() - start:.0f} s, {peak:.0f} MiB")


def prefetch(months: list[str], size: int, days: int, processes: int) -> None:
    """Download ``months`` in parallel processes; finished months are skipped."""
    jobs = [(month, size, days) for month in months]
    with multiprocessing.get_context("spawn").Pool(processes, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(_prefetch, jobs, chunksize=1):
            print(line, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the tick panel")
    parser.add_argument("--full", action="store_true", help="every stock and trading day")
    parser.add_argument("--months", nargs="*", default=None, help="default: the whole sample")
    parser.add_argument("--processes", type=int, default=cfg.DOWNLOAD_PROCESSES)
    options = parser.parse_args()
    prefetch(options.months or sample_months(),
             cfg.UNIVERSE_SIZE_PAPER if options.full else cfg.UNIVERSE_SIZE_RUN,
             cfg.DAYS_PER_MONTH_PAPER if options.full else cfg.DAYS_PER_MONTH_RUN,
             options.processes)
