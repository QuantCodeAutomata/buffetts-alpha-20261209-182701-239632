"""Systematic Buffett-style portfolios (Section 6 and Appendix C), custom implementation.

In-sample (Section 6): beta^Buffett from the univariate market regression; loadings
(m, s, h, u, b, q) from the regression of r - r^f - beta^Buffett MKT on the six factors;
r^A = m MKT + s SMB + h HML + u UMD + b BAB + q QMJ; r^Active = r^A sigma_I / sigma_{r^A};
r^style - r^f = beta^Buffett MKT + r^Active.
Out-of-sample (Appendix C): the same quantities estimated each month t on data up to t
(expanding window, at least ``min_months`` observations) and applied to month t+1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.performance import _aligned, ols


def _style_estimates(excess: pd.Series, factors: pd.DataFrame,
                     names: tuple[str, ...]) -> dict[str, object]:
    """beta^Buffett, active loadings, sigma_I and sigma_{r^A} on one estimation sample."""
    y, x = _aligned(excess, factors[list(names)])
    beta = float(ols(y, x["MKT"]).params["MKT"])
    resid_mkt = ols(y, x["MKT"]).resid
    fit = ols(y - beta * x["MKT"], x)
    loadings = fit.params[list(names)]
    r_a = x[list(names)] @ loadings
    return {"beta": beta, "loadings": loadings, "sigma_I": float(resid_mkt.std(ddof=1)),
            "sigma_A": float(r_a.std(ddof=1))}


def style_in_sample(excess: pd.Series, factors: pd.DataFrame,
                    names: tuple[str, ...]) -> dict[str, object]:
    """Full-sample Buffett-style excess return of Section 6.

    Returns keys: excess (Series of r^style - r^f on the months of ``excess``), beta,
    loadings (Series), sigma_I, sigma_A, leverage (= sigma_I / sigma_{r^A}).
    """
    est = _style_estimates(excess, factors, names)
    y, x = _aligned(excess, factors[list(names)])
    leverage = est["sigma_I"] / est["sigma_A"]
    r_active = (x[list(names)] @ est["loadings"]) * leverage
    style = est["beta"] * x["MKT"] + r_active
    return {"excess": style.rename("style"), "beta": est["beta"], "loadings": est["loadings"],
            "sigma_I": est["sigma_I"], "sigma_A": est["sigma_A"], "leverage": leverage}


def style_out_of_sample(excess: pd.Series, factors: pd.DataFrame, names: tuple[str, ...],
                        min_months: int) -> dict[str, object]:
    """Implementable Buffett-style excess return of Appendix C (expanding window).

    At each month-end t with at least ``min_months`` observations of ``excess`` up to t, the
    estimates use data up to t only and the return of month t+1 is
    beta_t MKT_{t+1} + (sum_f loading_{f,t} F_{f,t+1}) sigma_{t,I} / sigma_{t,r^A}.
    Returns keys: excess (Series indexed by month t+1), leverage (Series of rescaling factors
    indexed by t+1).
    """
    y, x = _aligned(excess, factors[list(names)])
    f_all = factors[list(names)].dropna()
    out, lev = {}, {}
    for i in range(min_months - 1, len(y)):
        t = y.index[i]
        nxt = f_all.index[f_all.index > t]
        if len(nxt) == 0:
            break
        t1 = nxt[0]
        est = _style_estimates(y.iloc[: i + 1], x.iloc[: i + 1], names)
        scale = est["sigma_I"] / est["sigma_A"]
        f1 = f_all.loc[t1]
        out[t1] = est["beta"] * f1["MKT"] + float(f1[list(names)] @ est["loadings"]) * scale
        lev[t1] = scale
    return {"excess": pd.Series(out, name="style_oos"), "leverage": pd.Series(lev, name="leverage")}


def two_way_regressions(actual: pd.Series, systematic: pd.Series,
                        market: pd.Series) -> dict[str, float]:
    """Table 5: correlation and regressions of each series on the other, controlling for MKT.

    Returns correlation, alpha_actual_on_style (annualized), t_alpha_actual_on_style,
    loading_actual_on_style, alpha_style_on_actual, t_alpha_style_on_actual,
    loading_style_on_actual.
    """
    data = pd.concat([actual.rename("actual"), systematic.rename("style"), market.rename("MKT")],
                     axis=1, join="inner").dropna()
    fit_a = ols(data["actual"], data[["style", "MKT"]])
    fit_s = ols(data["style"], data[["actual", "MKT"]])
    return {
        "correlation": float(np.corrcoef(data["actual"], data["style"])[0, 1]),
        "alpha_actual_on_style": float(12 * fit_a.params["const"]),
        "t_alpha_actual_on_style": float(fit_a.tvalues["const"]),
        "loading_actual_on_style": float(fit_a.params["style"]),
        "alpha_style_on_actual": float(12 * fit_s.params["const"]),
        "t_alpha_style_on_actual": float(fit_s.tvalues["const"]),
        "loading_style_on_actual": float(fit_s.params["actual"]),
        "n_obs": int(len(data)),
    }


def style_given_loadings(factors: pd.DataFrame, names: tuple[str, ...], beta: float,
                         total_loadings: pd.Series, sigma_I: float) -> pd.Series:
    """Buffett-style excess return built from given (e.g. reported) factor loadings.

    ``total_loadings`` are the six-factor regression loadings of Table 4 (column 4), so the
    active market loading is m = loading_MKT - beta^Buffett (Section 6). ``sigma_I`` is the
    annualized idiosyncratic volatility to which r^A is rescaled.
    """
    if sigma_I <= 0:
        raise ValueError("sigma_I must be positive")
    active = total_loadings.reindex(list(names)).astype(float).copy()
    if active.isna().any():
        raise ValueError("a loading is missing for one of the factors")
    active["MKT"] -= beta
    r_a = factors[list(names)].dropna() @ active
    r_active = r_a * (sigma_I / np.sqrt(12.0) / float(r_a.std(ddof=1)))
    return (beta * factors["MKT"].reindex(r_a.index) + r_active).rename("style_given")
