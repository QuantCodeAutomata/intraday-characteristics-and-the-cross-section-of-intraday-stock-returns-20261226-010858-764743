"""Cleaning, trade signing and interval aggregation of ticks (Section 3.1)."""

import numpy as np
import pytest

from src import config as cfg
from src import ticks
from tests.conftest import SECOND, make_ticks


def table(trades: tuple, quotes: tuple) -> dict[str, np.ndarray]:
    """Interval table of a stock-day by column name."""
    return dict(zip(ticks.RAW_COLUMNS, ticks.stock_day(trades, quotes).T))


def one_quote(bid: float = 10.0, ask: float = 10.02) -> tuple:
    """A single NBBO record at the open."""
    return (np.array([0], np.int64), np.array([[bid, ask, 300.0, 100.0]]),
            np.array([[10, 12]], np.int64))


def prints(prices: list[float], sizes: list[float], venue: int, start: int = 5) -> tuple:
    """Trades one second apart on one exchange."""
    n = len(prices)
    return ((start + np.arange(n, dtype=np.int64)) * SECOND, np.column_stack([prices, sizes]),
            np.full(n, venue, np.int64))


def test_clean_trades_keeps_only_regular_uncorrected_trades() -> None:
    codes = [0, 14, 3, 37, 2, 14]
    cond = np.array([1 << c for c in codes], np.uint64)
    ids = np.array([[10, 0]] * 5 + [[10, 1]])
    ts, num = np.arange(6, dtype=np.int64), np.full((6, 2), 10.0)
    assert ticks.clean_trades(ts, num, ids, cond, odd_lots=False)[0].tolist() == [0, 1, 2]
    assert ticks.clean_trades(ts, num, ids, cond, odd_lots=True)[0].tolist() == [0, 1, 2, 3]


def test_clean_quotes_drops_crossed_and_one_sided_records() -> None:
    num = np.array([[10, 10.1, 1, 1], [10.2, 10.1, 1, 1], [0, 10.1, 0, 1], [5, 10, 1, 1.0]])
    kept = ticks.clean_quotes(np.arange(4, dtype=np.int64), num, np.ones((4, 2)))
    assert kept[0].tolist() == [0]


def test_trades_at_the_ask_are_buys_with_the_quoted_spread() -> None:
    out = table(prints([10.02] * 4, [200.0] * 4, 10), one_quote())
    assert out["OrdImb_Num_Total"][0] == pytest.approx(np.log(5))
    assert out["OrdImb_Sh_Total"][0] == pytest.approx(np.log(801))
    assert out["OrdImb_Num_NYSE"][0] == pytest.approx(np.log(5))
    assert out["OrdImb_Num_NASD"][0] == 0
    spread = 2 * abs(np.log(10.02) - np.log(10.01))
    assert out["eff_spread"][0] == pytest.approx(spread)
    assert out["cost"][0] == pytest.approx(spread)


def test_trade_is_matched_to_the_quote_one_unit_earlier() -> None:
    """A quote with the same timestamp as the trade must not be used."""
    ts = np.array([0, 5 * SECOND], np.int64)
    num = np.array([[10.0, 10.02, 100, 100], [10.02, 10.04, 100, 100]])
    quotes = (ts, num, np.full((2, 2), 10, np.int64))
    out = table(prints([10.02], [100.0], 10, start=5), quotes)
    assert out["OrdImb_Num_Total"][0] == pytest.approx(np.log(2))  # ask of the first quote


def test_tick_test_signs_midpoint_trades() -> None:
    out = table(prints([10.0, 10.01], [100.0, 100.0], 10), one_quote())
    assert out["OrdImb_Num_Total"][0] == pytest.approx(0)  # sell at the bid, then uptick to the mid
    assert out["mid_volume"][0] == 100


def test_subpenny_retail_trades_are_signed_by_the_fraction_of_a_cent() -> None:
    buys = table(prints([10.0199] * 3, [150.0] * 3, cfg.OFF_EXCHANGE_ID), one_quote())
    sells = table(prints([10.0001] * 3, [50.0] * 3, cfg.OFF_EXCHANGE_ID), one_quote())
    middle = table(prints([10.0150] * 3, [50.0] * 3, cfg.OFF_EXCHANGE_ID), one_quote())
    assert buys["OrdImb_Num_RetailSubpenny"][0] == pytest.approx(np.log(4))
    assert buys["OrdImb_Num_Odd_RetailSubpenny"][0] == 0
    assert sells["OrdImb_Num_RetailSubpenny"][0] == pytest.approx(-np.log(4))
    assert sells["OrdImb_Num_Odd_RetailQMid"][0] == pytest.approx(-np.log(4))
    assert middle["OrdImb_Num_RetailSubpenny"][0] == 0


def test_interval_end_price_is_the_share_weighted_price_of_the_last_traded_second() -> None:
    ts = np.array([100, 200, 200], np.int64) * SECOND + np.array([0, 1, 2])
    trades = (ts, np.array([[10.0, 100], [10.0, 100], [10.02, 300.0]]), np.full(3, 10, np.int64))
    out = table(trades, one_quote())
    assert out["p_end"][0] == pytest.approx(np.log((10.0 * 100 + 10.02 * 300) / 400))


def test_one_second_statistics_match_their_definitions() -> None:
    trades, quotes = make_ticks(1)
    out = table(trades, quotes)
    first = trades[0] < 300 * SECOND
    r = np.diff(np.log(trades[1][first, 0]))  # one trade per second
    assert out["nonzero"][0] == np.count_nonzero(r)
    assert out["Sec_AbsRet"][0] == pytest.approx(np.abs(r).mean())
    assert out["Sec_MaxRet"][0] == pytest.approx(r.max())
    assert out["Sec_VaR5"][0] == pytest.approx(-np.quantile(r, 0.05))
    q1, q2, q3 = np.quantile(r, [0.25, 0.5, 0.75])
    assert out["Sec_BowleySkew"][0] == pytest.approx((q3 + q1 - 2 * q2) / (q3 - q1))
    assert (out["Sec_ExShortfall5"] >= out["Sec_VaR5"]).all()
    assert (np.abs(out["OrdImb_BVC"]) <= 1).all()
    assert ((out["VPIN"] >= 0) & (out["VPIN"] <= 1)).all()


def test_intervals_do_not_depend_on_later_ticks() -> None:
    """Only the leading spread components and the delayed entry price look ahead."""
    trades, quotes = make_ticks(2)
    cut = 10 * 300 * SECOND
    changed = trades[1].copy()
    changed[trades[0] >= cut] *= [1.01, 2.0]
    moved = quotes[1].copy()
    moved[quotes[0] >= cut, :2] *= 1.01
    before = ticks.stock_day(trades, quotes)[:10]
    after = ticks.stock_day((trades[0], changed, trades[2]), (quotes[0], moved, quotes[2]))[:10]
    ahead = {"realized_spread", "price_impact", "p_latency"}
    same = [j for j, name in enumerate(ticks.RAW_COLUMNS) if name not in ahead]
    np.testing.assert_array_equal(before[:, same], after[:, same])


def test_depth_imbalance_increases_with_the_bid_size() -> None:
    trades, (ts, num, ids) = make_ticks(3)
    heavy = num.copy()
    heavy[:, 2] *= 5
    light = table(trades, (ts, num, ids))["DepthImb_Sh_Total"]
    assert (table(trades, (ts, heavy, ids))["DepthImb_Sh_Total"] > light).all()


def test_stock_day_without_quotes_has_no_spread() -> None:
    empty = (np.zeros(0, np.int64), np.zeros((0, 4)), np.zeros((0, 2), np.int64))
    out = table(prints([10.0, 10.01], [100.0, 100.0], 10), empty)
    assert np.isnan(out["eff_spread"]).all()
    assert out["trades"][0] == 2
