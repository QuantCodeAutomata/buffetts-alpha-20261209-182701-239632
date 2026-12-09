"""Shared assembly of the monthly Berkshire data set used by every experiment.

Calls the loaders of ``data/data_loader.py`` once and builds: Berkshire's stock return and
market equity, the factor returns, the 13F public-stock portfolio, the monthly book balance
sheet and the public/private decomposition (Sections 2-4 and Appendix A).
"""

from __future__ import annotations

import pandas as pd

from data.data_loader import (load_13f_holdings, load_aqr_factors, load_balance_sheet_history,
                              load_float_history, load_monthly_returns, load_ohlcv,
                              map_holdings_to_tickers)
from src import config
from src.decomposition import (annual_to_monthly, balance_sheet_decomposition,
                               monthly_balance_sheet, public_portfolio)


def load_factors() -> pd.DataFrame:
    """AQR monthly factors (MKT excess, SMB, HML, UMD, BAB, QMJ, RF) over the paper sample."""
    f = load_aqr_factors()
    f = f[(f.index >= pd.Timestamp(config.PAPER_START)) & (f.index <= pd.Timestamp(config.PAPER_END))]
    if f[list(config.STYLE_FACTORS) + ["RF"]].isna().any().any():
        raise ValueError("missing factor returns inside the paper sample")
    return f


def berkshire_prices() -> tuple[pd.DataFrame, dict]:
    """Month-end closes of BRK.A and BRK.B (Dataloader, Massive bars only) and load metadata."""
    bars, meta = load_ohlcv(list(config.BRK_TICKERS), config.PRICE_START, config.PAPER_END,
                            identity_date=config.PRICE_IDENTITY_DATE)
    closes = bars.pivot_table(index="date", columns="ticker", values="close", aggfunc="last")
    month_end = closes.groupby(closes.index.to_period("M")).last()
    month_end.index = month_end.index.to_timestamp("M")
    return month_end, meta


def berkshire_returns() -> tuple[pd.DataFrame, dict]:
    """Monthly returns of BRK.A and BRK.B and Berkshire's stock return ``BRK``.

    The paper value-weights classes A and B by lagged market capitalization (footnote 4); the
    class-specific share counts are not part of the loaded balance-sheet data, so ``BRK`` is the
    class A return (class B is an economically identical claim of 1/30, later 1/1500, of an A
    share); the A/B return correlation is reported by experiment 1.
    """
    rets, meta = load_monthly_returns(list(config.BRK_TICKERS), config.PRICE_START,
                                      config.PAPER_END, config.PRICE_IDENTITY_DATE)
    rets = rets.copy()
    rets["BRK"] = rets["BRK.A"]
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
    brk_returns, brk_meta = berkshire_returns()
    brk_returns = brk_returns[brk_returns.index <= pd.Timestamp(config.PAPER_END)]
    brk_excess = (brk_returns["BRK"] - rf.reindex(brk_returns.index)).dropna()

    closes, _ = berkshire_prices()
    bs = load_balance_sheet_history()
    months = closes.index
    book = monthly_balance_sheet(bs, months)
    equity_mv = closes["BRK.A"] * book["shares_a_equiv"] / 1e6

    holdings = map_holdings_to_tickers(load_13f_holdings(config.PAPER_END))
    holdings = holdings[holdings["period"] <= pd.Timestamp(config.PAPER_END)]
    stock_frames, stock_meta = [], {"sources": {}, "failed": {}}
    for identity_date, group in holdings.dropna(subset=["ticker"]).groupby("identity_date"):
        r, m = load_monthly_returns(sorted(group["ticker"].unique()), config.PRICE_START,
                                    config.PAPER_END, identity_date)
        if not r.empty:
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
    """The three Buffett excess-return series of Tables 2 and 4 on their usable months.

    Berkshire stock; the 13F public portfolio; the private holdings, whose first
    ``PRIVATE_SKIP_MONTHS`` months after the first available decomposition month are dropped
    (Appendix A drops the noisy first years of imputed private returns).
    """
    rf = ds["rf"]
    pub = ds["public"]["r_public"]
    priv = ds["decomposition"]["r_private"].dropna()
    priv = priv.iloc[config.PRIVATE_SKIP_MONTHS:]
    return {
        "berkshire": ds["brk"],
        "public": (pub - rf.reindex(pub.index)).dropna(),
        "private": (priv - rf.reindex(priv.index)).dropna(),
    }
