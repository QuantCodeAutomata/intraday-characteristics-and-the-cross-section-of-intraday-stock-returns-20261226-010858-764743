"""Definitions, windows and timing of the characteristics (Section 3.2, Table IA1)."""

import copy

import numpy as np
import pytest

from src import characteristics as ch
from src import config as cfg
from src import ticks


@pytest.fixture(scope="module")
def signals(month: dict) -> dict[str, np.ndarray]:
    return ch.raw_characteristics(month)[0]


def interval_returns(month: dict) -> np.ndarray:
    """Five-minute returns (stock, continuous interval) without the opening intervals."""
    p = np.asarray(month["raw"], float)[..., ticks.RAW_COLUMNS.index("p_end")]
    out = np.full(p.shape, np.nan)
    out[..., 1:] = np.diff(p, axis=-1)
    return out


def test_number_of_signals_by_category() -> None:
    sizes = {name: len(group) for name, group in ch.CATEGORIES.items()}
    assert sorted(sizes.values()) == sorted([17, 18, 17, 16, 24, 19, 14, 21, 19, 9])
    assert len(ch.SIGNALS) == len(set(ch.SIGNALS)) == 174
    assert len(ch.PREDICTORS) == 187


def test_past_returns(month: dict, signals: dict[str, np.ndarray]) -> None:
    r = interval_returns(month)
    np.testing.assert_allclose(signals["lagRet1"][:, 1, 5], r[:, 1, 5], atol=1e-6)
    np.testing.assert_allclose(signals["lagRet3"][:, 1, 5], r[:, 1, 3], atol=1e-6)
    np.testing.assert_allclose(signals["lagCumRet3"][:, 1, 5], r[:, 1, 3:6].sum(1), atol=1e-6)


def test_time_restricted_signals(signals: dict[str, np.ndarray]) -> None:
    """The four late-day signals exist from 15:30 on and MorningRet from 10:00 on."""
    late = np.isfinite(signals["SecondLastHalfHourRet"][0, 1])
    assert np.flatnonzero(late)[0] + 1 == 72
    assert np.flatnonzero(np.isfinite(signals["MorningRet"][0, 1]))[0] + 1 == 6


def test_trailing_window_is_one_trading_day(month: dict) -> None:
    rng = np.random.default_rng(0)
    r, m = rng.normal(0, 1e-3, (2, 234))
    out = ch.trailing_statistics(r, m, np.ones(234), 78, cfg.TRAILING_BARS, cfg.DELAY_LAGS)
    names = list(ch._TRAILING)
    w, v = r[100 - 77: 101], m[100 - 77: 101]
    assert out[100, names.index("Realized_Var")] == pytest.approx((w ** 2).sum())
    assert out[100, names.index("Realized_Beta")] == pytest.approx((w * v).sum() / (v ** 2).sum())
    assert out[100, names.index("Realized_SemiVarUp")] == pytest.approx((w[w > 0] ** 2).sum())
    semi = [out[100, names.index(f"Realized_SemiBeta_{s}")]
            for s in ("Positive", "Negative", "MarketPlus", "MarketMinus")]
    assert min(semi) >= 0
    # beta equals the concordant minus the discordant semi-betas
    assert semi[0] + semi[1] - semi[2] - semi[3] == pytest.approx((w * v).sum() / (v ** 2).sum())


def test_signals_use_no_information_after_the_forecast_time(month: dict) -> None:
    """Changing everything after interval t leaves the signals at t unchanged."""
    t = 39
    changed = copy.deepcopy(month)
    later = [j for j, name in enumerate(ticks.RAW_COLUMNS) if name != "p_open"]  # first price of the day
    changed["raw"][:, 2, t + 1:, later] *= 1.01
    changed["market"][2, t + 1:] += 0.01
    # the spread components of interval t itself use the midpoint five minutes ahead
    for name in ("realized_spread", "price_impact", "p_latency"):
        changed["raw"][:, 2, t, ticks.RAW_COLUMNS.index(name)] += 0.01
    before, after = (ch.raw_characteristics(m)[0] for m in (month, changed))
    for name in ch.SIGNALS:
        np.testing.assert_array_equal(before[name][:, 2, t], after[name][:, 2, t], err_msg=name)


def test_previous_day_signals_refer_to_the_predicted_interval(month: dict, signals: dict) -> None:
    r = interval_returns(month)
    np.testing.assert_allclose(signals["yday_Ret"][:, 2, 20], r[:, 1, 21], atol=1e-6)


def test_cross_sectional_rank() -> None:
    x = np.array([[3.0], [1.0], [np.nan], [1.0], [7.0], [5.0]])
    rank = ch.cross_sectional_rank(x, np.array([0, 4, 6]))[:, 0]
    np.testing.assert_allclose(rank, [1.0, 0.25, np.nan, 0.25, 1.0, 0.0])


def test_panel_returns_start_after_the_forecast_time(month: dict, panel: dict) -> None:
    p = np.asarray(month["raw"], float)[..., ticks.RAW_COLUMNS.index("p_end")]
    row = np.flatnonzero((panel["day"] == 1) & (panel["bar"] == 40) & (panel["stock"] == 7))[0]
    assert panel["ret"][row, 0] == pytest.approx(p[7, 2, 40] - p[7, 2, 39], abs=1e-6)
    assert panel["ret"][row, 5] == pytest.approx(p[7, 2, 45] - p[7, 2, 39], abs=1e-6)


def test_panel_layout(panel: dict) -> None:
    assert panel["bar"].min() == 2 and panel["bar"].max() == 77  # 9:40 to 15:55
    assert np.unique(panel["bar"]).size == 76
    assert np.isnan(panel["ret"][panel["bar"] == 77, 1:]).all()  # returns end by 16:00
    assert np.isfinite(panel["ret"][:, 0]).all()
    assert np.nanmin(panel["x"]) >= 0 and np.nanmax(panel["x"]) <= 1
    assert panel["x"].shape[1] == 174 and panel["calendar"].shape[1] == 13
    assert (panel["cost"] > 0).all()


def test_sessions_with_calendar_variables(sessions: list[str]) -> None:
    dates = ["2015-03-31", "2015-03-19"]  # month end T, and eight trading days before it
    out = ch.calendar_variables(dates, sessions, np.array([2, 77, 40]), np.array([0, 0, 1]))
    c = {name: out[:, j] for j, name in enumerate(ch.CALENDAR)}
    assert c["BarOfDay"].tolist() == [1, 76, 39]
    assert c["EOM_Buy"].tolist() == [1, 1, 0]
    assert c["EOM_Sell"].tolist() == [0, 0, 1]
    assert c["DoW_Tue"].tolist() == [1, 1, 0]
    assert c["Hour_Open"].tolist() == [1, 0, 0] and c["Hour_Close"].tolist() == [0, 1, 0]
