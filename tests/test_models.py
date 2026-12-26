"""Regressions and forecasting models on data with known answers (Sections 3.4 and 3.5)."""

from functools import partial
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm

from data.data_loader import sample_months
from src import config as cfg
from src import forecasting, models, regressions
from src.characteristics import CALENDAR, PREDICTORS, SIGNALS


@pytest.fixture(scope="module")
def sample() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return-sized target with a linear and an interaction term: x, y, x_new, expected y_new."""
    rng = np.random.default_rng(0)
    x = rng.random((12_000, 12)).astype(np.float32)
    signal = 1e-3 * (-(x[:, 0] - 0.5) + 2 * np.sign(x[:, 1] - 0.5) * (x[:, 2] - 0.5))
    y = (signal + rng.normal(0, 5e-4, x.shape[0])).astype(np.float32)
    return x[:9000], y[:9000], x[9000:], signal[9000:]


def test_cross_sectional_slopes_match_ols() -> None:
    rng = np.random.default_rng(1)
    x = rng.random((60, 5)).astype(np.float32)
    y = np.column_stack([x @ rng.normal(size=5) + rng.normal(size=60), rng.normal(size=60)])
    slope, fit = regressions.cross_sectional_slopes(x, y, np.array([0, 60]), np.array([0, 3]))
    ols = sm.OLS(y[:, 0], sm.add_constant(x[:, [1, 0, 3]].astype(float))).fit()
    assert slope[0, 1, 0] == pytest.approx(ols.params[1], rel=1e-6)
    assert fit[0, 1, 0] == pytest.approx(ols.rsquared_adj, rel=1e-6)
    own = sm.OLS(y[:, 0], sm.add_constant(x[:, [0, 3]].astype(float))).fit()  # focal is a control
    assert slope[0, 0, 0] == pytest.approx(own.params[1], rel=1e-6)


def test_constant_signal_has_no_slope() -> None:
    x = np.full((30, 1), 0.5, np.float32)
    y = np.random.default_rng(0).normal(size=(30, 1))
    slope, _ = regressions.cross_sectional_slopes(x, y, np.array([0, 30]), np.zeros(0, np.int64))
    assert np.isnan(slope).all()


def test_cost_adjusted_return() -> None:
    z = regressions.cost_adjusted_return(np.array([0.03, 0.005, -0.03]), np.full(3, 0.01))
    np.testing.assert_allclose(z, [0.02, 0, -0.02])


def test_coefficients_are_scaled_by_the_active_intervals() -> None:
    bar = np.tile(np.arange(2, 78), 40)
    slope = np.random.default_rng(2).normal(1e-4, 1e-5, (bar.size, len(SIGNALS)))
    rows = {r["signal"]: r for r in regressions.summarize_slopes(slope, slope, bar)}
    assert rows["lagRet1"]["coef_pct"] == pytest.approx(1e-2 * 76 * 21, rel=0.01)
    assert rows["MorningONRet"]["coef_pct"] == pytest.approx(1e-2 * 6 * 21, rel=0.02)
    assert rows["MorningRet"]["intervals"] == 40 * 72


def test_huber_regression_ignores_outliers() -> None:
    rng = np.random.default_rng(3)
    x = rng.random((5000, 3)).astype(np.float32)
    y = (0.2 + x @ [1.0, -2.0, 0.0] + rng.normal(0, 0.1, 5000)).astype(np.float32)
    y[:3] += 500
    intercept, slopes = models.fit_huber_linear(x, y, models.cross_moments(x, y))
    np.testing.assert_allclose(slopes, [1, -2, 0], atol=0.4)
    ols = np.linalg.lstsq(np.column_stack([np.ones(5000), x]), y, rcond=None)[0][1:]
    assert np.abs(slopes - [1, -2, 0]).sum() < np.abs(ols - [1, -2, 0]).sum()


def test_lasso_penalty_sets_slopes_to_zero(sample: tuple) -> None:
    x, y = sample[:2]
    moments = models.cross_moments(x, y)
    weak = models.fit_huber_linear(x, y, moments, l1=1e-9)[1]
    strong = models.fit_huber_linear(x, y, moments, l1=1e-3)[1]
    assert np.count_nonzero(strong) == 0 < np.count_nonzero(weak)


def test_all_principal_components_give_ols(sample: tuple) -> None:
    x, y = sample[:2]
    slopes = models.fit_pcr(models.cross_moments(x, y), (12,))[12][1]
    ols = np.linalg.lstsq(np.column_stack([np.ones(y.size), x]), y, rcond=None)[0][1:]
    np.testing.assert_allclose(slopes, ols, atol=1e-6)


def test_forest_leaf_size_bounds_the_forecasts(sample: tuple) -> None:
    """Larger leaves give smoother forecasts, and a leaf of all rows gives a constant."""
    x, y = sample[0], sample[1]
    spread = [np.std(models.forest_forecast(x, y, x, 15, 5, leaf)) for leaf in (1, 50, y.size)]
    assert spread[0] > spread[1] > spread[2]
    assert spread[2] < 1e-12  # no split is possible


def test_models_forecast_out_of_sample(sample: tuple) -> None:
    """Only the nonlinear models can use the interaction."""
    x, y, x_new, truth = sample
    forecasts, settings, booster = models.forecast_window(
        (x[:7000], y[:7000]), (x[7000:], y[7000:]), x_new, 0, 1, 20)
    forecasts = models.add_ensembles(forecasts)
    assert set(forecasts) == set(models.ALL_FORECASTS)
    share = {m: 1 - np.sum((truth - f) ** 2) / np.sum(truth**2) for m, f in forecasts.items()}
    assert share["LS"] > 0.1 and share["AR1"] > 0.1
    assert min(share[m] for m in ("RF", "GBT", "NN1", "NLMED")) > share["LS"] + 0.1
    assert settings["GBT"]["depth"] in cfg.GBT_DEPTH and booster is not None
    np.testing.assert_allclose(
        forecasts["LMED"], np.median([forecasts[m] for m in models.LINEAR], axis=0))


def test_windows_never_overlap_the_test_months() -> None:
    months = sample_months()
    plan = forecasting.windows(months, 1)
    assert len(plan) == 252
    assert plan[0] == (months[:12], "2004-12", ["2005-01"])
    assert all(max(train) < valid < min(test) for train, valid, test in plan)
    annual = forecasting.windows(months, 12)
    assert [m for _, _, test in annual for m in test] == [m for _, _, t in plan for m in t]


def _toy_panel(month: str, start: str = "2005-02") -> dict[str, np.ndarray]:
    """Random panel; the last signal is observed only from ``start`` on."""
    rng = np.random.default_rng(int(month.replace("-", "")))
    rows, width = 600, 30
    x = rng.random((rows, len(SIGNALS))).astype(np.float32)
    if month < start:
        x[:, -1] = np.nan
    ret = np.repeat(1e-3 * (0.5 - x[:, :1]), 6, axis=1) + rng.normal(0, 1e-4, (rows, 6))
    ret[-width:, 1:] = np.nan
    return {"x": x, "calendar": np.zeros((rows, len(CALENDAR)), np.float32), "ret": ret,
            "bar": np.repeat(np.arange(2, 22), width), "groups": np.arange(0, rows + 1, width)}


def test_run_window_stores_forecasts_and_shap(tmp_path: Path) -> None:
    months = [f"2003-{m}" for m in ("12",)] + [f"2004-{m:02d}" for m in range(1, 13)] + ["2005-01", "2005-02"]
    window = forecasting.windows(months, 2)[0]
    run = partial(forecasting.run_window, window, load=_toy_panel, folder=tmp_path, seeds=1, trees=5,
                  stride=1, reuse=True, names=("AR1", "LS", "GBT"))
    run(target="trade1")
    run(target="trade2")
    first = forecasting.load_forecasts(tmp_path, "trade1", window[2])
    truth = np.concatenate([_toy_panel(m)["ret"][:, 0] for m in window[2]])
    assert first["LS"].shape == truth.shape
    assert np.corrcoef(first["GBT"], truth)[0, 1] > 0.8
    with np.load(tmp_path / "trade1_2005-01.npz") as stored:
        shap, rows = stored["shap"], stored["shap_rows"]
    assert shap.shape == (2, 4, len(PREDICTORS)) and rows[:, 0].tolist() == [600, 600]
    assert shap[0, 0].argmax() == 0
    assert (shap[..., len(SIGNALS) - 1] == 0).all()  # not observed throughout the window
    assert run(target="trade1").endswith("cached")
