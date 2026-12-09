"""Performance statistics of Section 2 and Tables 1, 2, 4 and 5 of "Buffett's Alpha".

All inputs are monthly decimal returns indexed by month-end dates. Annualization follows
Table 1: average excess return = 12 x monthly mean, volatility = sqrt(12) x monthly standard
deviation, Sharpe ratio = their ratio, Information ratio = 12 x alpha / (sqrt(12) x residual s.d.)
from the regression on the market excess return.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.config import MONTHS_PER_YEAR


def _aligned(y: pd.Series, x: pd.DataFrame | pd.Series) -> tuple[pd.Series, pd.DataFrame]:
    """Drop months where the dependent variable or any regressor is missing."""
    x = x.to_frame() if isinstance(x, pd.Series) else x
    data = pd.concat([y.rename("__y__"), x], axis=1, join="inner").dropna()
    return data["__y__"], data.drop(columns="__y__")


def ols(y: pd.Series, x: pd.DataFrame | pd.Series) -> sm.regression.linear_model.RegressionResultsWrapper:
    """OLS of ``y`` on a constant and ``x`` with plain OLS standard errors (statsmodels OLS).

    The paper does not specify the standard-error method of its t-statistics.
    """
    y, x = _aligned(y, x)
    if len(y) <= x.shape[1] + 1:
        raise ValueError(f"too few observations ({len(y)}) for {x.shape[1]} regressors")
    return sm.OLS(y, sm.add_constant(x)).fit()


def annualized_stats(excess: pd.Series, market_excess: pd.Series) -> dict[str, float]:
    """Annualized statistics of a monthly excess-return series (Table 1 / Table 2 rows).

    Returns keys: n_months, avg_excess, volatility, sharpe, beta, alpha, idio_vol,
    information_ratio. Mean, volatility and Sharpe use the months where ``excess`` is
    observed; beta, alpha and idiosyncratic volatility use the months shared with the market.
    """
    excess = excess.dropna()
    if len(excess) < 3:
        raise ValueError("need at least 3 monthly observations")
    k = MONTHS_PER_YEAR
    avg = k * excess.mean()
    vol = np.sqrt(k) * excess.std(ddof=1)
    fit = ols(excess, market_excess.rename("MKT"))
    resid_sd = np.sqrt(k) * fit.resid.std(ddof=1)
    alpha = k * fit.params["const"]
    return {
        "n_months": int(len(excess)),
        "avg_excess": float(avg),
        "volatility": float(vol),
        "sharpe": float(avg / vol) if vol > 0 else np.nan,
        "beta": float(fit.params["MKT"]),
        "alpha": float(alpha),
        "idio_vol": float(resid_sd),
        # A series regressed on itself (the market) has numerically zero residuals.
        "information_ratio": float(alpha / resid_sd) if resid_sd > 1e-8 * vol else np.nan,
    }


def factor_regression(excess: pd.Series, factors: pd.DataFrame,
                      names: tuple[str, ...]) -> dict[str, float]:
    """Time-series regression of Table 4: excess = alpha + sum_f beta_f F_f + e.

    Returns alpha (annualized, 12 x intercept), t_alpha, beta_<F> and t_<F> for each factor,
    adj_r2 and n_obs.
    """
    fit = ols(excess, factors[list(names)])
    out: dict[str, float] = {
        "alpha": float(MONTHS_PER_YEAR * fit.params["const"]),
        "t_alpha": float(fit.tvalues["const"]),
    }
    for name in names:
        out[f"beta_{name}"] = float(fit.params[name])
        out[f"t_{name}"] = float(fit.tvalues[name])
    out["adj_r2"] = float(fit.rsquared_adj)
    out["n_obs"] = int(fit.nobs)
    return out


def cumulative_growth(returns: pd.Series) -> pd.Series:
    """Value of $1 invested at the start of the series (compounded total returns)."""
    return (1.0 + returns.fillna(0.0)).cumprod()


def period_return(returns: pd.Series, start_exclusive: str, end_inclusive: str) -> float:
    """Compounded return over (start_exclusive, end_inclusive], month-end dates."""
    window = returns[(returns.index > pd.Timestamp(start_exclusive)) &
                     (returns.index <= pd.Timestamp(end_inclusive))]
    if window.empty:
        raise ValueError(f"no returns between {start_exclusive} and {end_inclusive}")
    return float((1.0 + window).prod() - 1.0)


def max_drawdown(returns: pd.Series) -> dict[str, object]:
    """Largest peak-to-trough loss of the compounded return path (month-end observations)."""
    wealth = cumulative_growth(returns.dropna())
    wealth = pd.concat([pd.Series([1.0], index=[wealth.index[0] - pd.offsets.MonthEnd(1)]), wealth])
    peak = wealth.cummax()
    dd = wealth / peak - 1.0
    trough = dd.idxmin()
    peak_date = wealth.loc[:trough].idxmax()
    return {"max_drawdown": float(dd.min()), "peak": peak_date.strftime("%Y-%m-%d"),
            "trough": trough.strftime("%Y-%m-%d")}


def optimal_market_combination(asset_excess: pd.Series, market_excess: pd.Series,
                               grid_points: int) -> dict[str, float]:
    """Sharpe-maximizing weight w on the asset in w x asset + (1 - w) x market (Section 2).

    The combination is evaluated on a grid of w in [0, 1]; the Treynor and Black (1973)
    relation sqrt(SR_m^2 + IR^2) is reported for comparison.
    """
    data = pd.concat([asset_excess, market_excess], axis=1, join="inner").dropna()
    a, m = data.iloc[:, 0].to_numpy(), data.iloc[:, 1].to_numpy()
    weights = np.linspace(0.0, 1.0, grid_points)
    combos = np.outer(weights, a) + np.outer(1.0 - weights, m)
    sharpe = np.sqrt(MONTHS_PER_YEAR) * combos.mean(axis=1) / combos.std(axis=1, ddof=1)
    best = int(np.argmax(sharpe))
    stats = annualized_stats(data.iloc[:, 0], data.iloc[:, 1])
    sr_m = np.sqrt(MONTHS_PER_YEAR) * m.mean() / m.std(ddof=1)
    return {
        "optimal_weight": float(weights[best]),
        "optimal_sharpe": float(sharpe[best]),
        "market_sharpe": float(sr_m),
        "treynor_black_sharpe": float(np.sqrt(sr_m ** 2 + stats["information_ratio"] ** 2)),
    }


def cross_section_ratios(excess_panel: pd.DataFrame, market_excess: pd.Series,
                         min_months: int) -> pd.DataFrame:
    """Sharpe and Information ratios of every column with at least ``min_months`` returns.

    Vectorized per column: Sharpe = sqrt(12) mean / s.d.; IR = sqrt(12) alpha / residual s.d.
    from the OLS of the column's excess return on the market excess return over the column's
    own observed months. Returns columns n_months, sharpe, information_ratio indexed by name.
    """
    mkt = market_excess.reindex(excess_panel.index)
    rows = {}
    k = np.sqrt(MONTHS_PER_YEAR)
    for name, col in excess_panel.items():
        y = col.dropna()
        x = mkt.reindex(y.index)
        ok = x.notna()
        y, x = y[ok], x[ok]
        n = len(y)
        if n < min_months or y.std(ddof=1) == 0:
            continue
        xc, yc = x - x.mean(), y - y.mean()
        beta = float((xc * yc).sum() / (xc ** 2).sum())
        alpha = float(y.mean() - beta * x.mean())
        resid = y - alpha - beta * x
        resid_sd = float(resid.std(ddof=1))
        rows[name] = {"n_months": n, "sharpe": k * y.mean() / y.std(ddof=1),
                      "information_ratio": k * alpha / resid_sd if resid_sd > 0 else np.nan}
    return pd.DataFrame.from_dict(rows, orient="index")


def universe_summary(values: pd.Series, own_value: float) -> dict[str, float]:
    """Table 1 statistics of a cross-section and the rank / percentile of ``own_value``.

    Rank 1 is the highest value; the entity itself is counted in the universe. Percentile =
    share of the universe with a value at or below ``own_value``.
    """
    values = values.dropna()
    if values.empty:
        raise ValueError("empty cross-section")
    return {
        "n": int(len(values)),
        "median": float(values.median()),
        "p95": float(values.quantile(0.95)),
        "p99": float(values.quantile(0.99)),
        "max": float(values.max()),
        "own": float(own_value),
        "rank": int((values > own_value).sum() + 1),
        "percentile": float(100.0 * (values <= own_value).mean()),
    }
