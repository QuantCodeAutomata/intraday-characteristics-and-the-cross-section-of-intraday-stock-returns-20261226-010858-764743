"""Properties of the experiments on a small slice of market data (25 stocks, two days)."""

import numpy as np
import pytest

from src import config as cfg
from src import evaluation, portfolio, regressions
from src.characteristics import SIGNALS

pytestmark = pytest.mark.market_data


def test_slice_layout(market_panels: list[dict]) -> None:
    for panel in market_panels:
        assert panel["bar"].min() == cfg.FIRST_FORECAST_BAR
        assert panel["bar"].max() == cfg.LAST_FORECAST_BAR
        assert np.diff(panel["groups"]).max() <= 25
        assert 0 < np.nanmedian(panel["cost"]) < 0.002  # liquid stocks trade within 20 bp
        observed = np.isfinite(panel["x"]).mean(axis=0)
        odd = [SIGNALS.index(s) for s in SIGNALS if "Odd" in s]
        assert (observed[odd] == 0).all()  # odd lots are reported from 2014 on
        assert observed[SIGNALS.index("OrdImb_Sh_RetailSubpenny")] > 0.9


def test_short_term_reversal_and_depth(market_panels: list[dict]) -> None:
    """Returns reverse over five minutes and rise with the bid-ask depth imbalance."""
    slopes = []
    for panel in market_panels:
        x = np.nan_to_num(panel["x"], nan=0.5)
        slope, fit = regressions.cross_sectional_slopes(
            x, panel["ret"][:, :1].astype(float), panel["groups"], np.zeros(0, np.int64))
        assert np.nanmax(fit) <= 1
        slopes.append(slope[:, :, 0])
    mean = np.nanmean(np.concatenate(slopes), axis=0)
    assert mean[SIGNALS.index("lagRet1")] < 0
    assert mean[SIGNALS.index("DepthImb_Sh_Total")] > 0


def test_reversal_forecast_in_the_shared_evaluation(market_panels: list[dict]) -> None:
    panel = market_panels[0]
    forecast = 1e-4 * (0.5 - np.nan_to_num(panel["x"][:, SIGNALS.index("lagRet1")], nan=0.5))
    track = evaluation.forecast_track(panel, forecast, "trade1")
    gross = track["quintiles"][:, -1] - track["quintiles"][:, 0]
    assert gross.sum() > 0
    monthly = portfolio.monthly_returns(track["legs"], np.zeros(track["legs"].shape[0], int), True)
    assert np.isfinite(monthly).all()
