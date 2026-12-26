"""Test statistics: Newey-West means, factor alphas, Diebold-Mariano tests, out-of-sample R2."""

import numpy as np
import statsmodels.api as sm

from src import config as cfg


def newey_west_mean(series: np.ndarray, lags: int) -> tuple[float, float]:
    """Mean of a series and its Newey-West t-statistic; missing values are dropped."""
    x = np.asarray(series, float)
    x = x[np.isfinite(x)]
    if x.size <= lags + 1 or np.ptp(x) == 0:
        return (float(x.mean()) if x.size else np.nan), np.nan
    # statsmodels OLS on a constant with a HAC covariance
    fit = sm.OLS(x, np.ones(x.size)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(fit.params[0]), float(fit.tvalues[0])


def sharpe(series: np.ndarray, periods: int) -> float:
    """Mean over standard deviation, annualized with ``periods`` observations per year."""
    x = np.asarray(series, float)
    x = x[np.isfinite(x)]
    deviation = x.std(ddof=1) if x.size > 1 else 0.0
    return float(x.mean() / deviation * np.sqrt(periods)) if deviation > 0 else np.nan


def return_summary(monthly: np.ndarray, daily: np.ndarray) -> dict[str, float]:
    """Mean monthly return in percent, Newey-West(1) t-statistic and annualized Sharpe ratios.

    Args:
        monthly: Arithmetic monthly returns.
        daily: Arithmetic returns of the individual days behind them.  Their Sharpe ratio does
            not depend on how many days of a month are observed.
    """
    mean, t = newey_west_mean(monthly, cfg.MONTHLY_NW_LAGS)
    return {"mean_pct": 100 * mean, "t": t, "sharpe": sharpe(monthly, 12),
            "sharpe_daily": sharpe(daily, 252)}


def factor_alpha(monthly: np.ndarray, factors: np.ndarray, names: tuple[str, ...]) -> dict[str, float]:
    """Alpha in percent, betas, Newey-West(1) t-statistics and adjusted R2.

    Args:
        monthly: Returns of a self-financing portfolio; no risk-free rate is subtracted.
        factors: Factor returns (month, factor) in the units of ``monthly``.
        names: Factor names.
    """
    assert factors.shape == (monthly.size, len(names))
    fit = sm.OLS(monthly, sm.add_constant(factors, has_constant="add")).fit(
        cov_type="HAC", cov_kwds={"maxlags": cfg.MONTHLY_NW_LAGS})
    out = {"alpha_pct": 100 * fit.params[0], "alpha_t": fit.tvalues[0]}
    for j, name in enumerate(names, start=1):
        out[f"beta_{name}"], out[f"beta_{name}_t"] = fit.params[j], fit.tvalues[j]
    out["adj_r2_pct"] = 100 * fit.rsquared_adj
    return {k: float(v) for k, v in out.items()}


def r2_out_of_sample(squared_error: float, squared_return: float) -> float:
    """Out-of-sample R2 in percent against a forecast of zero."""
    return 100 * (1 - squared_error / squared_return) if squared_return > 0 else np.nan


def diebold_mariano(benchmark: np.ndarray, model: np.ndarray) -> float:
    """t-statistic of the daily difference in summed squared errors, benchmark minus model.

    Positive values favour the model.  Newey-West standard errors with 20 lags.
    """
    return newey_west_mean(np.asarray(benchmark) - np.asarray(model), cfg.DM_NW_LAGS)[1]
