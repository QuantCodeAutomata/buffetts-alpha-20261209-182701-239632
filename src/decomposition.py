"""Berkshire's balance sheet, leverage and public/private decomposition (Sections 3-4, Appendix A).

Notation follows the paper: TA^MV = TA^BV + Equity^MV - Equity^BV, Liabilities^MV = TA^MV -
Equity^MV, Private^MV = TA^MV - Public^MV - Cash^MV, leverage L = (TA^MV - Cash^MV)/Equity^MV,
and the private return of Appendix A

    r^private_{t+1} = [r^f_{t+1} Liab^MV_t + r^Equity_{t+1} Equity^MV_t
                       - r^public_{t+1} Public^MV_t - r^f_{t+1} Cash^MV_t] / Private^MV_t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def public_portfolio(holdings: pd.DataFrame, stock_returns: pd.DataFrame) -> pd.DataFrame:
    """Monthly 13F mimicking portfolio of Section 4 (custom implementation, paper Section 4).

    holdings: rows of ``period`` (quarter-end Timestamp), ``ticker``, ``value_usd`` (13F value).
    stock_returns: monthly returns, month-end index, one column per ticker.

    For the three months after each 13F period the portfolio holds that period's stocks with
    weights proportional to the reported dollar values, rebalanced monthly to these constant
    weights; holdings are refreshed at the next 13F. Stocks without a return in a month are
    dropped from that month and the weights renormalized. Public^MV is the reported value of
    the priced holdings at each 13F date, evolved within the quarter with the portfolio return.

    Returns columns r_public, public_mv (dollars, end of month), covered_weight (share of the
    13F value with a return that month), n_stocks; month-end index.
    """
    required = {"period", "ticker", "value_usd"}
    if not required <= set(holdings.columns):
        raise ValueError(f"holdings need columns {required}")
    h = holdings.dropna(subset=["ticker"]).groupby(["period", "ticker"], as_index=False)["value_usd"].sum()
    periods = sorted(h["period"].unique())
    rows = []
    for i, period in enumerate(periods):
        period = pd.Timestamp(period)
        nxt = pd.Timestamp(periods[i + 1]) if i + 1 < len(periods) else period + pd.offsets.MonthEnd(3)
        months = stock_returns.index[(stock_returns.index > period) & (stock_returns.index <= nxt)]
        values = h[h["period"] == period].set_index("ticker")["value_usd"]
        total_value = values.sum()
        priced = values[values.index.isin(stock_returns.columns)]
        mv = None
        for month in months:
            r = stock_returns.loc[month, priced.index].dropna()
            if r.empty:
                continue
            w = priced[r.index] / priced[r.index].sum()
            r_pub = float((w * r).sum())
            if mv is None:
                mv = float(priced[r.index].sum())
            mv *= 1.0 + r_pub
            rows.append({"date": month, "r_public": r_pub, "public_mv": mv,
                         "covered_weight": float(priced[r.index].sum() / total_value),
                         "n_stocks": int(len(r))})
    out = pd.DataFrame(rows).set_index("date").sort_index()
    if out.index.duplicated().any():
        raise ValueError("overlapping 13F periods produced duplicate months")
    return out


def monthly_balance_sheet(balance_sheet: pd.DataFrame, months: pd.DatetimeIndex) -> pd.DataFrame:
    """Carry each fiscal year-end value forward over the following months (Section 3).

    The value of fiscal year y (December 31, y) applies to month-ends after December y up to
    December y+1. The paper does not specify how annual book values are made monthly.
    """
    bs = balance_sheet.copy()
    bs.index = pd.to_datetime(bs["fiscal_year"].astype(int).astype(str) + "-12-31")
    cols = [c for c in bs.columns if c.endswith("_musd") or c == "shares_a_equiv"]
    bs = bs[cols].astype(float)
    return bs.reindex(bs.index.union(months)).sort_index().ffill().reindex(months)


def balance_sheet_decomposition(equity_mv: pd.Series, r_equity: pd.Series, rf: pd.Series,
                                book: pd.DataFrame, public: pd.DataFrame,
                                float_musd: pd.Series | None = None) -> pd.DataFrame:
    """Monthly market-value balance sheet, leverage and private returns (Sections 3-4, App. A).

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
    lag = df.shift(1)
    r_pub = public["r_public"].reindex(idx)
    rf_ = rf.reindex(idx)
    df["r_private"] = (rf_ * lag["liab_mv"] + r_equity.reindex(idx) * lag["equity_mv"]
                       - r_pub * lag["public_mv"] - rf_ * lag["cash_mv"]) / lag["private_mv"]
    df["r_public"] = r_pub
    df["r_equity"] = r_equity.reindex(idx)
    df["rf"] = rf_
    if float_musd is not None:
        df["alt_leverage"] = (equity_mv + book["debt_musd"].reindex(idx)
                              + float_musd.reindex(idx)) / equity_mv
    return df


def decomposition_identity_error(dec: pd.DataFrame) -> pd.Series:
    """r^E - r^f - L_t [w_t (r^priv - r^f) + (1 - w_t)(r^pub - r^f)] with month-t weights."""
    lag = dec.shift(1)
    rhs = lag["leverage_pp"] * (lag["w_private"] * (dec["r_private"] - dec["rf"])
                                + (1 - lag["w_private"]) * (dec["r_public"] - dec["rf"]))
    return (dec["r_equity"] - dec["rf"] - rhs).dropna()


def annual_to_monthly(values: pd.Series, months: pd.DatetimeIndex) -> pd.Series:
    """Year-indexed values (December 31 of each year) carried forward to month-ends."""
    s = pd.Series(values.to_numpy(dtype=float), index=pd.to_datetime(values.index.astype(int).astype(str) + "-12-31"))
    s = s.dropna()
    return s.reindex(s.index.union(months)).sort_index().ffill().reindex(months)


def subperiod_excess_returns(excess: pd.Series, subperiods: tuple[tuple[int, int], ...]) -> dict[str, float]:
    """Annualized average excess return (12 x mean) within each calendar sub-period (Table 2)."""
    out = {}
    for first, last in subperiods:
        s = excess[(excess.index.year >= first) & (excess.index.year <= last)].dropna()
        out[f"{first}-{last}"] = float(12 * s.mean()) if len(s) else np.nan
    return out
