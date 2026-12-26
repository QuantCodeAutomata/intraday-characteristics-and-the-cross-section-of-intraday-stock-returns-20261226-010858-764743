"""Shared fixtures: synthetic ticks for unit tests and a small market-data slice."""

import os
from pathlib import Path

import numpy as np
import pytest
from dotenv import load_dotenv

from data import data_loader
from src import characteristics, ticks
from src import config as cfg

SECOND = 1_000_000_000
SLICE_MONTHS = ("2010-03", "2010-04")
SLICE_STOCKS, SLICE_DAYS = 25, 1


def pytest_configure(config: pytest.Config) -> None:
    """Register the marker of the tests that need market data."""
    config.addinivalue_line("markers", "market_data: loads a small slice of market data")


def make_ticks(seed: int, sigma: float = 2e-4, spread: float = 4e-4, start: float = 50.0
               ) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """One synthetic stock-day: a quote every second and trades at the bid or the ask."""
    rng = np.random.default_rng(seed)
    n = cfg.SESSION_SECONDS
    mid = start * np.exp(np.cumsum(rng.normal(0, sigma, n)))
    quotes_ts = np.arange(n, dtype=np.int64) * SECOND
    quotes_num = np.column_stack([mid * (1 - spread / 2), mid * (1 + spread / 2),
                                  rng.integers(1, 20, n) * 100.0, rng.integers(1, 20, n) * 100.0])
    venues = np.array([10, 11, 12, 8, 19])
    quotes_ids = np.column_stack([rng.choice(venues, n), rng.choice(venues, n)]).astype(np.int64)
    at = np.flatnonzero(rng.random(n) < 0.7)
    side = rng.choice([-1, 1], at.size)
    trades_ts = at.astype(np.int64) * SECOND + SECOND // 2
    trades_num = np.column_stack([mid[at] * (1 + side * spread / 2),
                                  rng.integers(1, 10, at.size) * 50.0])
    venue = rng.choice(np.array([4, 10, 12, 8]), at.size).astype(np.int64)
    return (trades_ts, trades_num, venue), (quotes_ts, quotes_num, quotes_ids)


@pytest.fixture(scope="session")
def month() -> dict:
    """A synthetic month in the layout of ``data_loader.load_month``: 30 stocks, 1 + 2 days."""
    stocks, dates = 30, ["2015-03-09", "2015-03-10", "2015-03-11"]
    raw = np.stack([[ticks.stock_day(*make_ticks(100 * i + d, sigma=1e-4 * (1 + i % 5)))
                     for d in range(3)] for i in range(stocks)])
    market = np.stack([ticks.closing_prices(*make_ticks(9_000 + d)[0][:2]) for d in range(3)])
    return {"raw": raw, "dates": dates, "market": market, "market_open": np.full(3, np.log(50.0)),
            "previous_close": np.full((stocks, 3), np.log(50.0)),
            "shares": np.linspace(1e7, 1e9, stocks)[:, None] * np.ones(3)}


@pytest.fixture(scope="session")
def sessions() -> list[str]:
    """Trading days from February to April 2015."""
    return data_loader.full_sessions("2015-02-01", "2015-04-30")


@pytest.fixture(scope="session")
def panel(month: dict, sessions: list[str]) -> dict[str, np.ndarray]:
    """Prediction panel of the synthetic month."""
    return characteristics.month_panel(month, sessions)


@pytest.fixture(scope="session")
def market_panels(request: pytest.FixtureRequest) -> list[dict[str, np.ndarray]]:
    """Panels of 25 stocks on one day of two months, downloaded once and kept by pytest."""
    load_dotenv()
    if not os.environ.get("MASSIVE_API_KEY"):
        pytest.skip("MASSIVE_API_KEY is not set: the market-data slice cannot be loaded")
    original = cfg.CACHE_DIR
    cfg.CACHE_DIR = str(Path(request.config.cache.mkdir("market_data")))
    try:
        return [data_loader.load_panel(m, SLICE_STOCKS, SLICE_DAYS) for m in SLICE_MONTHS]
    finally:
        cfg.CACHE_DIR = original
