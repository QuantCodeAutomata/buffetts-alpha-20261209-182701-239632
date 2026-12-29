"""Berkshire's balance sheet, leverage and public/private decomposition (Sections 3-4, Appendix B).

Notation follows the paper: TA^MV = TA^BV + Equity^MV - Equity^BV, Liabilities^MV = TA^MV -
Equity^MV, Private^MV = TA^MV - Public^MV - Cash^MV, leverage L = (TA^MV - Cash^MV)/Equity^MV,
and the private return of Appendix B

    r^private_{t+1} = [r^f_{t+1} Liab^MV_t + r^Equity_{t+1} Equity^MV_t
                       - r^public_{t+1} Public^MV_t - r^f_{t+1} Cash^MV_t] / Private^MV_t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def public_portfolio(holdings: pd.DataFrame, stock_returns: pd.DataFrame) -> pd.DataFrame:
    """Monthly 13F mimicking portfolio of Section 4 (custom implementation, paper Section 4).

    holdings: rows of ``period`` (quarter-end Timestamp), ``ticker`` (or ``security_key``),
    ``value_usd`` (reported market value).
    stock_returns: monthly returns, month-end index, one column per ticker/security_key.

    Between filing periods the portfolio holds that period's stocks with weights proportional
    to the reported dollar values, rebalanced monthly to keep weights constant; holdings are
    refreshed at the next filing. Stocks without a return in a month are dropped from that
    month and the weights renormalized.

    ``public_mv`` equals the reported total public-equity market value at each period-end date
    (including the initial date before the first return month, so month-t balance-sheet weights
    align with month-(t+1) returns in Appendix B) and evolves intra-period with the portfolio
    return.

    Returns columns r_public, public_mv (dollars, end of month), covered_weight (share of the
    reported value with a return that month), n_stocks; month-end index.
    """
    key_col = "security_key" if ("security_key" in holdings.columns and
                                 set(holdings["security_key"].dropna()) & set(stock_returns.columns)) else "ticker"
    required = {"period", key_col, "value_usd"}
    if not required <= set(holdings.columns):
        raise ValueError(f"holdings need columns {required}")
    total_by_period = holdings.groupby("period")["value_usd"].sum()
    if "period_total_mv_usd" in holdings.columns:
        reported_total = holdings.groupby("period")["period_total_mv_usd"].max().dropna()
        total_by_period = reported_total.combine_first(total_by_period)
    h = holdings.dropna(subset=[key_col]).groupby(["period", key_col], as_index=False)["value_usd"].sum()
    # Even a filing with no mapped securities replaces the previous portfolio.
    periods = sorted(total_by_period.index)
    if not periods or (total_by_period <= 0).any():
        raise ValueError("each holdings period needs positive reported value")
    if not stock_returns.index.is_unique:
        raise ValueError("duplicate return month")
    rows: list[dict] = []
    if periods:
        p0 = pd.Timestamp(periods[0])
        rows.append({"date": p0, "r_public": np.nan, "public_mv": float(total_by_period.loc[p0]),
                     "covered_weight": np.nan, "n_stocks": 0})
    for i, period in enumerate(periods):
        period = pd.Timestamp(period)
        nxt = pd.Timestamp(periods[i + 1]) if i + 1 < len(periods) else period + pd.offsets.MonthEnd(3)
        months = pd.date_range(period + pd.offsets.MonthEnd(), min(nxt, stock_returns.index.max()), freq="ME")
        values = h[h["period"] == period].set_index(key_col)["value_usd"]
        total_value = float(total_by_period.loc[period])
        priced = values[values.index.isin(stock_returns.columns)]
        mv = float(total_value)
        for month, ret in stock_returns.reindex(index=months, columns=priced.index).iterrows():
            r = ret.dropna()
            # An unobserved return breaks the inferred value path until a new report.
            r_pub = float(np.average(r, weights=priced[r.index])) if len(r) else np.nan
            mv *= 1.0 + r_pub
            if month in total_by_period.index:
                mv_out = float(total_by_period.loc[month])
            else:
                mv_out = mv
            rows.append({"date": month, "r_public": r_pub, "public_mv": mv_out,
                         "covered_weight": float(priced[r.index].sum() / total_value),
                         "n_stocks": int(len(r))})
    out = pd.DataFrame(rows).set_index("date").sort_index()
    if out.index.duplicated().any():
        raise ValueError("overlapping 13F periods produced duplicate months")
    return out


def monthly_balance_sheet(balance_sheet: pd.DataFrame, months: pd.DatetimeIndex) -> pd.DataFrame:
    """Carry each fiscal year-end value forward over the following months (Section 3).

    A December balance sheet applies from that December through the next November.
    This is retrospective, not a statement about the filing's publication date.
    """
    bs = balance_sheet.copy()
    bs.index = pd.to_datetime(bs["fiscal_year"].astype(int).astype(str) + "-12-31")
    cols = [c for c in bs.columns if c.endswith("_musd") or c.startswith("shares_")]
    bs = bs[cols].astype(float)
    return bs.sort_index().reindex(months, method="ffill")


def balance_sheet_decomposition(equity_mv: pd.Series, r_equity: pd.Series, rf: pd.Series,
                                book: pd.DataFrame, public: pd.DataFrame,
                                float_musd: pd.Series | None = None) -> pd.DataFrame:
    """Monthly market-value balance sheet, leverage and private returns (Sections 3-4, App. B).

    equity_mv: Berkshire market equity in $ millions at month-end.
    r_equity: Berkshire stock return of the month; rf: risk-free return of the month.
    book: output of :func:`monthly_balance_sheet` ($ millions).
    public: output of :func:`public_portfolio` (public_mv in dollars).
    float_musd: insurance float in $ millions at month-end (carried forward), optional.

    Returns columns ta_mv, liab_mv, cash_mv, public_mv, private_mv, equity_mv, leverage
    (L = (TA^MV - Cash^MV)/Equity^MV), leverage_pp ((Private+Public)/Equity^MV), w_private,
    r_private (return of month t+1 on the month-t balance sheet, aligned at month t+1),
    alt_leverage ((Equity^MV + Debt + Float)/Equity^MV) when float is given.
    """
    idx = equity_mv.index
    df = pd.DataFrame(index=idx)
    df["equity_mv"] = equity_mv
    df["ta_mv"] = book["total_assets_musd"].reindex(idx) + equity_mv - book["shareholders_equity_musd"].reindex(idx)
    df["liab_mv"] = df["ta_mv"] - df["equity_mv"]
    df["cash_mv"] = book["cash_musd"].reindex(idx)
    df["public_mv"] = public["public_mv"].reindex(idx) / 1e6
    df["private_mv"] = df["ta_mv"] - df["public_mv"] - df["cash_mv"]
    df["leverage"] = (df["ta_mv"] - df["cash_mv"]) / df["equity_mv"]
    df["leverage_pp"] = (df["private_mv"] + df["public_mv"]) / df["equity_mv"]
    df["w_private"] = df["private_mv"] / (df["private_mv"] + df["public_mv"])
    lag = df.shift(freq=pd.offsets.MonthEnd()).reindex(idx)
    r_pub = public["r_public"].reindex(idx)
    rf_ = rf.reindex(idx)
    df["r_private"] = (rf_ * lag["liab_mv"] + r_equity.reindex(idx) * lag["equity_mv"]
                       - r_pub * lag["public_mv"] - rf_ * lag["cash_mv"]) / lag["private_mv"].where(lag["private_mv"] > 0)
    df["r_public"] = r_pub
    df["r_equity"] = r_equity.reindex(idx)
    df["rf"] = rf_
    if float_musd is not None:
        df["alt_leverage"] = (equity_mv + book["debt_musd"].reindex(idx)
                              + float_musd.reindex(idx)) / equity_mv
    return df


def decomposition_identity_error(dec: pd.DataFrame) -> pd.Series:
    """r^E - r^f - L_t [w_t (r^priv - r^f) + (1 - w_t)(r^pub - r^f)] with month-t weights."""
    lag = dec.shift(freq=pd.offsets.MonthEnd()).reindex(dec.index)
    rhs = lag["leverage_pp"] * (lag["w_private"] * (dec["r_private"] - dec["rf"])
                                + (1 - lag["w_private"]) * (dec["r_public"] - dec["rf"]))
    return (dec["r_equity"] - dec["rf"] - rhs).dropna()


def annual_to_monthly(values: pd.Series, months: pd.DatetimeIndex) -> pd.Series:
    """Year-indexed values (December 31 of each year) carried forward to month-ends."""
    s = pd.Series(values.to_numpy(dtype=float), index=pd.to_datetime(values.index.astype(int).astype(str) + "-12-31"))
    return s.sort_index().reindex(months, method="ffill")


def subperiod_excess_returns(excess: pd.Series, subperiods: tuple[tuple[int, int], ...]) -> dict[str, float]:
    """Annualized average excess return (12 x mean) within each calendar sub-period (Table 2)."""
    out = {}
    for first, last in subperiods:
        s = excess[(excess.index.year >= first) & (excess.index.year <= last)].dropna()
        out[f"{first}-{last}"] = float(12 * s.mean()) if len(s) else np.nan
    return out
