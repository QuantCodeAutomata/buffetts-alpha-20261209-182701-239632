"""Shared assembly of the monthly Berkshire data set used by every experiment.

Calls the loaders of ``data/data_loader.py`` once and builds: Berkshire's stock return and
market equity, the factor returns, the 13F public-stock portfolio, the monthly book balance
sheet and the public/private decomposition (Sections 2-4 and Appendix B).
"""

from __future__ import annotations

import pandas as pd

from data.data_loader import (load_balance_sheet_history, load_float_history,
                              load_limex_pre2003_brk_closes, load_monthly_returns, load_ohlcv,
                              load_paper_factors, load_public_holdings)
from src import config
from src.decomposition import (annual_to_monthly, balance_sheet_decomposition,
                               monthly_balance_sheet, public_portfolio)


def load_factors() -> pd.DataFrame:
    """Monthly factors matching Section 1 of the paper (Ken French MKT/SMB/HML/UMD/RF + AQR BAB/QMJ)."""
    f = load_paper_factors()
    f = f.reindex(pd.date_range(config.PAPER_START, config.PAPER_END, freq="ME"))
    if f[list(config.STYLE_FACTORS) + ["RF"]].isna().any().any():
        raise ValueError("missing factor returns inside the paper sample")
    return f


def berkshire_prices() -> tuple[pd.DataFrame, dict]:
    """Month-end closes of BRK.A and BRK.B (post-2003 Massive, pre-2003 Limex internal DB)."""
    bars, meta = load_ohlcv(list(config.BRK_TICKERS), config.MASSIVE_PRICE_START, config.PAPER_END,
                            identity_date=config.PRICE_IDENTITY_DATE)
    closes = bars.pivot_table(index="date", columns="ticker", values="close", aggfunc="last")
    month_end = closes.groupby(closes.index.to_period("M")).last()
    month_end.index = month_end.index.to_timestamp("M")
    pre_me = load_limex_pre2003_brk_closes()
    if not pre_me.empty:
        pre_me = pre_me[pre_me.index < month_end.index.min()]
        month_end = pd.concat([pre_me, month_end]).sort_index()
        month_end = month_end[~month_end.index.duplicated(keep="last")]
    return month_end, meta


def value_weighted_brk(closes: pd.DataFrame, returns: pd.DataFrame,
                       balance_sheet: pd.DataFrame) -> pd.Series:
    """Use the preceding calendar month's market caps; fall back to A before B is measurable."""
    book = monthly_balance_sheet(balance_sheet, closes.index)
    mc_a = closes["BRK.A"] * book["shares_a"]
    mc_b = closes["BRK.B"] * book["shares_b_post_split"]
    weight_a = (mc_a / (mc_a + mc_b)).where((mc_a > 0) & (mc_b > 0))
    weight_a = weight_a.shift(freq=pd.offsets.MonthEnd()).reindex(returns.index)
    combined = weight_a * returns["BRK.A"] + (1 - weight_a) * returns["BRK.B"]
    return combined.where(weight_a.notna(), returns["BRK.A"]).rename("BRK")


def berkshire_returns(
    closes: pd.DataFrame | None = None,
    balance_sheet: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Monthly returns of BRK.A, BRK.B and lagged-market-cap value-weighted ``BRK`` (Appendix A).

    Before Class B was introduced (April 1996) or whenever Class A/B share counts are
    unavailable, ``BRK`` equals the Class A return; thereafter where both classes
    and their lagged market capitalizations are observed, ``BRK`` value-weights Class A and
    Class B by lagged market cap (post-split Class B shares x split-adjusted BRK.B price).
    """
    rets, meta = load_monthly_returns(list(config.BRK_TICKERS), config.PRICE_START,
                                      config.PAPER_END, config.PRICE_IDENTITY_DATE,
                                      allow_pre2003_backfill=True)
    rets = rets.copy()
    if closes is None:
        closes, _ = berkshire_prices()
    if balance_sheet is None:
        balance_sheet = load_balance_sheet_history()
    rets["BRK"] = value_weighted_brk(closes, rets, balance_sheet)
    return rets, meta


def build_dataset() -> dict[str, object]:
    """All monthly Berkshire series (dict).

    Keys: factors (DataFrame), brk (Series, Berkshire excess return), brk_returns (DataFrame),
    rf (Series), equity_mv (Series, $ millions), public (DataFrame of
    :func:`public_portfolio`), decomposition (DataFrame of :func:`balance_sheet_decomposition`),
    balance_sheet (annual DataFrame), float_history (annual DataFrame), holdings (mapped 13F),
    stock_meta (load metadata of the 13F stocks), brk_meta.
    """
    factors = load_factors()
    rf = factors["RF"]
    closes, _ = berkshire_prices()
    bs = load_balance_sheet_history()
    brk_returns, brk_meta = berkshire_returns(closes=closes, balance_sheet=bs)
    brk_returns = brk_returns[brk_returns.index <= pd.Timestamp(config.PAPER_END)]
    brk_excess = (brk_returns["BRK"] - rf.reindex(brk_returns.index)).dropna()

    months = closes.index[closes.index <= pd.Timestamp(config.PAPER_END)]
    book = monthly_balance_sheet(bs, months)
    mc_ab = (closes["BRK.A"].reindex(months) * book["shares_a"]
             + closes["BRK.B"].reindex(months) * book["shares_b_post_split"]) / 1e6
    mc_eq = closes["BRK.A"].reindex(months) * book["shares_a_equiv"] / 1e6
    equity_mv = mc_ab.where(mc_ab.notna() & (book["shares_b_post_split"] > 0), mc_eq)

    holdings = load_public_holdings(
        config.PAPER_END,
        letter_start_year=config.PRE_1999_LETTER_HOLDINGS_START,
        letter_end_year=config.PRE_1999_LETTER_HOLDINGS_END,
    )
    holdings = holdings[holdings["period"] <= pd.Timestamp(config.PAPER_END)].copy()
    holdings["security_key"] = holdings.apply(
        lambda r: f"{r['ticker']}@{r['identity_date']}" if pd.notna(r["ticker"]) else None, axis=1
    )
    first_13f_start = (holdings["period"].min() - pd.offsets.MonthEnd(2)).strftime("%Y-%m-%d")
    stock_frames, stock_meta = [], {"sources": {}, "failed": {}}
    for identity_date, group in holdings.dropna(subset=["ticker"]).groupby("identity_date"):
        tks = sorted(group["ticker"].unique())
        r, m = load_monthly_returns(tks, first_13f_start, config.PAPER_END, identity_date,
                                    allow_pre2003_backfill=True)
        if not r.empty:
            r = r.rename(columns={c: f"{c}@{identity_date}" for c in r.columns})
            stock_frames.append(r)
        stock_meta["sources"].update(m["sources"])
        stock_meta["failed"].update(m["failed"])
    stock_returns = pd.concat(stock_frames, axis=1)
    stock_returns = stock_returns.loc[:, ~stock_returns.columns.duplicated()]
    public = public_portfolio(holdings, stock_returns)

    fh = load_float_history()
    float_monthly = annual_to_monthly(fh.set_index("year")["float_musd"], months)
    dec = balance_sheet_decomposition(equity_mv, brk_returns["BRK"], rf, book, public, float_monthly)
    return {"factors": factors, "rf": rf, "brk": brk_excess, "brk_returns": brk_returns,
            "equity_mv": equity_mv, "public": public, "decomposition": dec,
            "balance_sheet": bs, "float_history": fh, "holdings": holdings,
            "stock_meta": stock_meta, "brk_meta": brk_meta}


def series_excess(ds: dict[str, object]) -> dict[str, pd.Series]:
    """The three Buffett excess-return series of Tables 2 and 4 on their usable months."""
    rf = ds["rf"]
    pub = ds["public"]["r_public"].dropna()
    priv = ds["decomposition"]["r_private"].dropna()
    priv = priv.iloc[config.PRIVATE_SKIP_MONTHS:]
    return {
        "berkshire": ds["brk"],
        "public": (pub - rf.reindex(pub.index)).dropna(),
        "private": (priv - rf.reindex(priv.index)).dropna(),
    }
