"""Portfolio sorts, the sign strategy and the test statistics (Sections 3.3, 3.5 and 5)."""

import numpy as np
import pytest

from src import config as cfg
from src import evaluation, inference, paper_values, portfolio

ONE = np.array([0, 4])


def strategy(forecast: list[float], ret: list[float], cost: float, horizon: int = 1) -> np.ndarray:
    """Legs (short, long) of one interval without conditioning."""
    n = len(forecast)
    return portfolio.sign_strategy(np.array(forecast), np.array(ret), np.full(n, cost),
                                   np.zeros(n, np.int8), np.array([0, n]), 1, horizon)[0, 0]


def test_quintiles_are_ordered_and_balanced() -> None:
    x = np.random.default_rng(0).normal(size=203)
    bucket = portfolio.assign_buckets(x, np.array([0, 100, 203]), 5, 0)
    for lo, hi in ((0, 100), (100, 203)):
        counts = np.bincount(bucket[lo:hi], minlength=5)
        assert counts.max() - counts.min() <= 1
        assert all(x[lo:hi][bucket[lo:hi] == b].max() <= x[lo:hi][bucket[lo:hi] == b + 1].min()
                   for b in range(4))


def test_missing_signals_are_not_sorted_and_ties_do_not_follow_the_row_order() -> None:
    bucket = portfolio.assign_buckets(np.array([1.0, np.nan, 2, 3, 4, 5]), np.array([0, 6]), 5, 0)
    assert bucket.tolist() == [0, -1, 1, 2, 3, 4]
    tied = portfolio.assign_buckets(np.zeros(1000), np.array([0, 1000]), 5, 0)
    assert abs(np.corrcoef(tied, np.arange(1000))[0, 1]) < 0.1


def test_sorted_returns_are_arithmetic_and_scaled_by_the_horizon() -> None:
    out = portfolio.sorted_returns(np.array([0, 0, 1, 1], np.int8), np.array([0.1, 0.2, np.nan, -0.1]),
                                   ONE, 2, 2)
    assert out[0, 0] == pytest.approx((np.expm1(0.1) + np.expm1(0.2)) / 4)
    assert out[0, 1] == pytest.approx(np.expm1(-0.1) / 2)


def test_sign_strategy_trades_only_beyond_the_spread() -> None:
    short, long = strategy([0.003, 0.0005, -0.0005, -0.003], [0.01, 0.5, -0.5, -0.02], 0.001)
    assert long == pytest.approx(np.expm1(0.01 - 0.001))
    assert short == pytest.approx(-np.expm1(-0.02 + 0.001))
    assert strategy([0.0, 0.0], [0.1, -0.1], 0.001).tolist() == [0, 0]


def test_net_return_falls_with_the_cost() -> None:
    forecast, ret = [0.02, -0.02], [0.01, -0.01]
    nets = [strategy(forecast, ret, c).sum() for c in (0.0, 0.002, 0.012)]
    assert nets[0] > nets[1] > 0 > nets[2]


def test_monthly_compounding() -> None:
    returns = np.array([[0.01], [0.02], [np.nan], [-0.01]])
    daily = portfolio.daily_log_returns(returns, np.array([0, 0, 1, 1]), 2)
    full = portfolio.monthly_returns(daily, np.array([0, 0]), sampled=False)
    assert full[0, 0] == pytest.approx(1.01 * 1.02 * 0.99 - 1)
    scaled = portfolio.monthly_returns(daily, np.array([0, 0]), sampled=True)
    assert np.log1p(scaled[0, 0]) == pytest.approx(np.log1p(full[0, 0]) * 21 / 2)


def test_newey_west_mean_matches_the_formula() -> None:
    x = np.random.default_rng(1).normal(0.3, 1, 400)
    e, n = x - x.mean(), x.size
    variance = (e @ e + 2 * 0.5 * (e[1:] @ e[:-1])) / n**2  # Bartlett weight with one lag
    mean, t = inference.newey_west_mean(np.append(x, np.nan), 1)
    assert mean == pytest.approx(x.mean())
    assert t == pytest.approx(x.mean() / np.sqrt(variance))


def test_alpha_removes_factor_exposure() -> None:
    rng = np.random.default_rng(2)
    f = rng.normal(0, 0.04, (252, 6))
    r = 0.02 + 0.5 * f[:, 0] + rng.normal(0, 0.005, 252)
    out = inference.factor_alpha(r, f, cfg.FACTORS)
    assert out["alpha_pct"] == pytest.approx(2, abs=0.1)
    assert out["beta_MKT"] == pytest.approx(0.5, abs=0.05)
    assert out["alpha_t"] > 10


def test_r2_and_diebold_mariano_signs() -> None:
    assert inference.r2_out_of_sample(0.9, 1.0) == pytest.approx(10)
    assert inference.r2_out_of_sample(1.1, 1.0) < 0
    rng = np.random.default_rng(3)
    good, bad = rng.random(300), 0.2 + rng.random(300)
    assert inference.diebold_mariano(bad, good) > 2
    assert inference.diebold_mariano(good, bad) < -2


def test_single_observation_has_no_t_statistic() -> None:
    assert np.isnan(inference.newey_west_mean(np.array([1.0]), 1)[1])
    assert np.isnan(inference.sharpe(np.array([]), 12))


def test_track_of_a_perfect_and_a_zero_forecast(panel: dict) -> None:
    ret = panel["ret"][:, 0].astype(float)
    perfect = evaluation.forecast_track(panel, ret, "trade1")
    zero = evaluation.forecast_track(panel, np.zeros(ret.size), "trade1")
    assert evaluation.r2_by_group(perfect)[0] == pytest.approx(100)
    assert evaluation.r2_by_group(zero)[0] == pytest.approx(0)
    assert (zero["legs"] == 0).all()
    assert (perfect["legs"] > 0).all()
    assert (np.diff(perfect["quintiles"], axis=1) > 0).all()


def test_conditional_groups_add_up(panel: dict) -> None:
    """Terciles and excluded rows split the squared returns of the sample."""
    forecast = np.random.default_rng(4).normal(0, 1e-3, panel["bar"].size)
    group = np.arange(forecast.size) % 4 - 1
    track = evaluation.forecast_track(panel, forecast, "trade1", group, 3)
    ret = panel["ret"][:, 0].astype(float)
    use = np.isfinite(panel["cost"]) & (group >= 0)
    assert track["sst"].sum() == pytest.approx((ret[use] ** 2).sum())
    assert track["legs"].shape == (panel["dates"].size, 3, 2)


def test_paper_values_and_verdicts() -> None:
    values = paper_values.signal_values()
    assert len(values) == 174
    assert sum(abs(v["sort_t"]) > cfg.SIGNIFICANT_T for v in values.values()) == 154
    assert paper_values.verdict(1.05, 1.0) == "reproduced"
    assert paper_values.verdict(1.3, 1.0) == "partially reproduced"
    assert paper_values.verdict(1.6, 1.0) == "not reproduced"
    assert paper_values.verdict(-1.0, 1.0) == "not reproduced"
