"""Workflows of the experiments on the synthetic panel and on the market-data slice."""

import numpy as np
import pandas as pd
import pytest

from exp import common, exp1, exp2, exp3, exp4, exp5, exp6
from src import config as cfg
from src import evaluation, regressions
from src.characteristics import PREDICTORS, SIGNALS
from src.models import ALL_FORECASTS


def reversal_tracks(panel: dict[str, np.ndarray], target: str = "trade1") -> dict[str, evaluation.Track]:
    """The same reversal forecast under the name of every model."""
    rank = np.nan_to_num(panel["x"][:, SIGNALS.index("lagRet1")], nan=0.5)
    track = evaluation.forecast_track(panel, 1e-4 * (0.5 - rank), target)
    return {name: track for name in ALL_FORECASTS}


def test_restricted_signals_are_sorted_in_their_active_intervals_only(panel: dict) -> None:
    """The return of a restricted signal does not depend on the inactive forecast times."""
    changed = dict(panel, ret=panel["ret"].copy())
    changed["ret"][panel["bar"] < 72] += 0.01 * np.arange((panel["bar"] < 72).sum())[:, None] % 0.05
    column = SIGNALS.index("MorningONRet")
    assert regressions.active_bars("MorningONRet") == (72, 77)
    before, after = exp1.daily_quintiles(panel), exp1.daily_quintiles(changed)
    np.testing.assert_allclose(before[:, column], after[:, column])
    assert not np.allclose(before[:, SIGNALS.index("lagRet1")], after[:, SIGNALS.index("lagRet1")])


def test_sort_table_without_factor_exposure(panel: dict) -> None:
    """With zero factor returns only the mean and its sign matter."""
    daily = np.zeros((9, len(SIGNALS), cfg.QUINTILES))
    daily[:, :, -1] = 0.01
    month = common.month_of_day([3, 3, 3])
    factors = np.random.default_rng(0).normal(0, 0.01, (9, len(cfg.FACTORS)))
    table = exp1.sort_table(daily, month, factors, True)
    np.testing.assert_allclose(table["ls_pct"], 100 * np.expm1(0.21))
    counts = exp1.count_table(table).set_index("statistic")["replication"]
    assert counts["signals tested"] == len(SIGNALS)


def test_controls_leave_out_the_focal_signal(panel: dict) -> None:
    """A control keeps its slope with controls because it is dropped from the control set."""
    slopes = exp2.monthly_slopes(panel)
    assert set(slopes) == set(exp2.SPECIFICATIONS)
    slope, fit = slopes["raw_controls"]
    assert np.isfinite(slope[:, SIGNALS.index("lagRet1")]).any()
    assert np.nanmax(fit) <= 1


def test_performance_rows_agree_across_identical_models(panel: dict) -> None:
    month = common.month_of_day([panel["dates"].size])
    table = exp3.performance_table("trade1", "trade_1", reversal_tracks(panel), month, True)
    assert list(table["model"]) == list(ALL_FORECASTS)
    assert table["r2"].nunique() == 1
    np.testing.assert_allclose(table["hl"], table["q5"] - table["q1"])
    np.testing.assert_allclose(table["ls"], table["short"] + table["long"])
    change = exp6.latency_table(table, table)
    assert (change[["r2_change", "hl_change", "ls_change"]] == 0).all().all()


def test_importance_shares_and_ranks() -> None:
    sums = np.zeros((2, 4, len(PREDICTORS)))
    sums[:, :, PREDICTORS.index("lagRet1")] = 3
    sums[:, :, PREDICTORS.index("BarOfDay")] = 1
    table = exp4.importance_table(sums)
    assert list(table["signal"][:2]) == ["lagRet1", "BarOfDay"]
    assert list(table["share"][:2]) == [75, 25]
    yearly = exp4.yearly_categories(sums, ["2005-01", "2006-01"])
    np.testing.assert_allclose(yearly.sum(), 100)
    assert yearly.loc["Seasonality and Calendar", "2005"] == 25


def test_conditional_groups_are_terciles_and_skip_missing_measures(panel: dict) -> None:
    shape = int(panel["stock"].max()) + 1, panel["dates"].size
    names = (*cfg.INFORMATION_MEASURES, *cfg.INVENTORY_MEASURES)
    measures = {name: np.full(shape, np.nan) for name in names}
    release = np.zeros(shape, dtype=int)
    release[0] = exp5.RELEASE_GROUPS  # the day after a release belongs to no group
    groups = exp5.conditioning_groups(panel, measures, release)
    assert set(groups) == set(exp5.channel_of())
    assert (groups["HFOIV"] == -1).all()
    assert (groups["Release"][panel["stock"] == 0] == -1).all()
    assert set(np.unique(groups["Size"])) <= {-1, 0, 1, 2}
    track = evaluation.forecast_track(panel, np.zeros(panel["bar"].size), "trade1", groups["HFOIV"], 3)
    assert exp5.conditional_rows("HFOIV", track, common.month_of_day([shape[1]]), True) == []


def test_result_tables_reject_time_series() -> None:
    with pytest.raises(AssertionError):
        common.save_table([{"date": "2020-01-02", "value": 1.0}], "never_written")


@pytest.mark.market_data
def test_sorts_and_regressions_agree_on_market_data(market_panels: list[dict]) -> None:
    """Sorts and regressions give the reversal signals the negative signs of Tables 1 and 2.

    The depth imbalance is checked on the regression slope only: its quintile return is positive
    over the full sample but changes sign between single months, so two days do not determine it.
    """
    daily = np.concatenate([exp1.daily_quintiles(p) for p in market_panels]).sum(axis=0)
    slopes = np.concatenate([exp2.monthly_slopes(p)["raw"][0] for p in market_panels])
    for name in ("lagRet1", "lagCumRet2"):
        j = SIGNALS.index(name)
        assert daily[j, -1] < daily[j, 0]
        assert np.nanmean(slopes[:, j]) < 0
    assert np.nanmean(slopes[:, SIGNALS.index("DepthImb_Sh_Total")]) > 0


@pytest.mark.market_data
def test_delay_and_midquotes_weaken_reversal_on_market_data(market_panels: list[dict]) -> None:
    """The bid-ask bounce makes transaction prices reverse more than midquotes (Section 7.3)."""
    gross = {}
    for target in ("trade1", "late1", "mid1"):
        tracks = [reversal_tracks(p, target)["AR1"]["quintiles"] for p in market_panels]
        total = np.concatenate(tracks).sum(axis=0)
        gross[target] = total[-1] - total[0]
    assert gross["trade1"] > gross["mid1"]
    assert gross["trade1"] > gross["late1"]


@pytest.mark.market_data
def test_tables_hold_verdicts_on_market_data(market_panels: list[dict]) -> None:
    month = common.month_of_day([p["dates"].size for p in market_panels])
    parts = [reversal_tracks(p)["GBT"] for p in market_panels]
    joined = evaluation.join_tracks(parts)
    table = exp3.performance_table("trade1", "trade_1", dict.fromkeys(ALL_FORECASTS, joined), month, True)
    assert set(table["verdict_hl"]) <= {"reproduced", "partially reproduced", "not reproduced"}
    assert isinstance(table, pd.DataFrame) and np.isfinite(table["ls"]).all()
