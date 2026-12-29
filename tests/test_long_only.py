"""Unit tests for the security-level long-only top-50 Buffett-style portfolio."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.data_loader import _reconstruct_sp500_membership
from src.long_only import (
    ACTIVE_FACTORS,
    _bab_weights,
    _ff2x3_weights,
    _prepare_annual_fundamentals,
    _run_top_n_portfolio,
    _smb_weights,
    compute_security_scores,
    long_only_in_sample,
    long_only_out_of_sample,
)


def _synthetic_panel(n_stocks: int = 120, n_months: int = 96):
    rng = np.random.default_rng(123)
    months = pd.date_range("1990-01-31", periods=n_months, freq="ME")
    tickers = [f"S{i:03d}" for i in range(n_stocks)]
    mkt = pd.Series(rng.normal(0.006, 0.04, n_months), index=months, name="MKT")
    rf = pd.Series(0.002, index=months, name="RF")

    betas = np.linspace(0.5, 1.5, n_stocks)
    alphas = np.linspace(0.004, -0.002, n_stocks)
    ret_mat = np.zeros((n_months, n_stocks))
    for j in range(n_stocks):
        ret_mat[:, j] = rf.values + alphas[j] + betas[j] * mkt.values + rng.normal(0.0, 0.03, n_months)
    returns = pd.DataFrame(ret_mat, index=months, columns=tickers)
    prices = 50.0 * (1.0 + returns).cumprod()

    f_rows = []
    for yr in range(1989, 1998):
        for j, tk in enumerate(tickers):
            quality_scale = 2.0 - j / n_stocks
            f_rows.append({
                "ticker": tk,
                "date": pd.Timestamp(f"{yr}-12-31"),
                "revenue": 1000.0,
                "gross_profit": 400.0 * quality_scale,
                "net_income": 120.0 * quality_scale,
                "ebit": 180.0 * quality_scale,
                "shares_out": 10.0 + 0.1 * j,
                "total_assets": 1000.0,
                "total_liabilities": 400.0 + 2.0 * j,
                "book_equity": 600.0 * quality_scale,
                "total_debt": 100.0 + 3.0 * j,
                "cash": 100.0,
                "current_assets": 300.0,
                "current_liabilities": 150.0,
                "retained_earnings": 300.0 * quality_scale,
                "ocf": 130.0 * quality_scale,
                "dividends_paid": -40.0 * quality_scale,
                "stock_repurchased": -20.0,
            })
    fundamentals = pd.DataFrame(f_rows)
    membership = {m: set(tickers) for m in months}
    factors = pd.DataFrame({
        "MKT": mkt,
        "SMB": rng.normal(0.001, 0.02, n_months),
        "HML": rng.normal(0.003, 0.02, n_months),
        "UMD": rng.normal(0.002, 0.03, n_months),
        "BAB": rng.normal(0.005, 0.02, n_months),
        "QMJ": rng.normal(0.004, 0.02, n_months),
        "RF": rf,
    }, index=months)
    target = (0.7 * factors["MKT"] + 0.3 * factors["HML"] + 0.3 * factors["BAB"]
              + 0.4 * factors["QMJ"] + rng.normal(0, 0.02, n_months))
    return returns, prices, fundamentals, membership, factors, pd.Series(target, index=months)


def test_long_only_scores_and_portfolios() -> None:
    returns, prices, fundamentals, membership, factors, target = _synthetic_panel()
    scores = compute_security_scores(returns, prices, fundamentals, membership, factors["MKT"], factors["RF"])
    assert set(scores.keys()) == set(ACTIVE_FACTORS)
    # 6-month accounting lag: 1989-12-31 statements become available at 1990-06-30, not 1990-03-31
    assert scores["HML"].loc["1990-03-31"].isna().all()
    assert scores["HML"].loc["1990-06-30"].notna().sum() == 120
    # MKT weights sum to 1 and HML long-short weights sum to 0
    assert scores["MKT"].loc["1990-06-30"].sum() == pytest.approx(1.0)
    assert scores["HML"].loc["1990-06-30"].sum() == pytest.approx(0.0, abs=1e-10)

    ins = long_only_in_sample(target, factors, scores, returns, factors["RF"])
    assert ins["leverage"] == pytest.approx(1.0)
    assert len(ins["returns"]) >= 60
    assert (ins["n_stocks"] == 50).all()

    oos = long_only_out_of_sample(target, factors, scores, returns, factors["RF"], min_months=60)
    assert oos["leverage"] == pytest.approx(1.0)
    assert len(oos["returns"]) == len(target) - 60
    assert oos["returns"].index.min() > target.index[59]
    assert oos["diagnostics"]["n_missing_returns"] == 0


def test_signed_weights_with_empty_cells_and_tied_breakpoints() -> None:
    me = pd.Series(np.arange(1.0, 101.0))
    # High signals only occur among big stocks, but low signals span both sizes.
    signal = me.copy()
    signal.iloc[50:65] = 1.0
    w = _ff2x3_weights(me, signal)
    assert w.clip(lower=0).sum() == pytest.approx(1)
    assert w.clip(upper=0).sum() == pytest.approx(-1)
    assert w.iloc[-1] > 0 > w.iloc[0]
    pd.testing.assert_series_equal(_ff2x3_weights(me, signal, high_long=False), -w)

    # With one common B/M value, there is only one size spread and no value spread.
    tied = pd.Series(1.0, index=me.index)
    smb = _smb_weights(me, tied)
    assert smb.iloc[:50].sum() == pytest.approx(1)
    assert smb.iloc[50:].sum() == pytest.approx(-1)
    assert (_ff2x3_weights(me, tied) == 0).all()
    assert (_smb_weights(tied, signal) == 0).all()


def test_bab_beta_neutral_even_for_low_beta_leg() -> None:
    beta = pd.Series([0.15] * 20 + [1.5] * 20 + [np.nan, np.inf])
    w = _bab_weights(beta)
    assert (w.iloc[-2:] == 0).all()
    assert w.iloc[:20].dot(beta.iloc[:20]) == pytest.approx(1)
    assert w.iloc[20:40].dot(beta.iloc[20:40]) == pytest.approx(-1)


def test_rank_only_eligible_members_and_keep_priced_names_without_returns() -> None:
    returns, prices, fund, membership, factors, _ = _synthetic_panel(n_months=48)
    dt = returns.index[-1]
    prices.loc[dt, "S000"] = np.nan
    returns = returns.drop(columns="S001")
    scores = compute_security_scores(returns, prices, fund, {dt: membership[dt]}, factors.MKT, factors.RF)
    subset = compute_security_scores(returns, prices, fund, {dt: membership[dt] - {"S000"}},
                                     factors.MKT, factors.RF)
    assert scores["MKT"].loc[dt, "S001"] > 0
    for factor in ACTIVE_FACTORS:
        assert np.isnan(scores[factor].loc[dt, "S000"])
        pd.testing.assert_frame_equal(scores[factor], subset[factor])
    beta = 0.4 + 0.6 * (returns.sub(factors.RF, axis=0).apply(
        lambda r: r.cov(factors.MKT)) / factors.MKT.var())
    bab = scores["BAB"].loc[dt]
    assert bab.abs().sum() > 0
    assert (bab * beta).sum() == pytest.approx(0, abs=1e-12)


def test_calendar_month_momentum_and_accounting_cutoff() -> None:
    returns, prices, fund, membership, factors, _ = _synthetic_panel(n_months=24)
    dt = pd.Timestamp("1991-05-31")
    mem = {dt: membership[dt]}
    base = compute_security_scores(returns, prices, fund, mem, factors.MKT, factors.RF)
    assert base["UMD"].loc[dt].abs().sum() > 0
    # The latest fiscal year is still within the reporting lag. UMD also skips month t.
    fund.loc[fund.date >= "1990-12-31", "shares_out"] = 1.0
    returns.loc[dt:] = 0.0
    altered = compute_security_scores(returns, prices, fund, mem, factors.MKT, factors.RF)
    for factor in ACTIVE_FACTORS:
        pd.testing.assert_frame_equal(base[factor], altered[factor])
    # Dropping an entire month must not pull an older return into the lookback.
    gap = returns.drop(index=pd.Timestamp("1991-02-28"))
    incomplete = compute_security_scores(gap, prices, fund, mem, factors.MKT, factors.RF)
    assert (incomplete["UMD"].loc[dt] == 0).all()


def test_annual_lookbacks_do_not_compress_missing_fiscal_years() -> None:
    _, _, fund, _, _, _ = _synthetic_panel(n_stocks=1)
    fund = fund[fund.date.dt.year.isin([1989, 1990, 1991, 1992, 1994, 1997])].copy()
    fund["net_income"] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    last = _prepare_annual_fundamentals(fund.iloc[::-1]).iloc[-1]
    assert last["d_roa"] == pytest.approx((60.0 - 40.0) / 1000.0)
    assert np.isnan(last["eiss"])  # no 1996 statement
    assert np.isnan(last["evol"])  # only two observations in 1993–1997


def test_signed_top_n_uses_exact_next_month_and_no_substitution() -> None:
    dt, nxt = pd.date_range("2000-01-31", periods=2, freq="ME")
    stocks = ["A", "B", "C", "D"]
    scores = {f: pd.DataFrame(0.0, index=[dt], columns=stocks) for f in ACTIVE_FACTORS}
    scores["MKT"].loc[dt] = 0.25
    scores["HML"].loc[dt] = [-0.6, -0.4, 0, 1]
    tilts = pd.DataFrame(0.0, index=[dt], columns=ACTIVE_FACTORS)
    tilts.loc[dt, "HML"] = -1.0
    returns = pd.DataFrame([[1.0] * 4, [np.nan, 0.11, 2.0, 3.0]],
                           index=[pd.Timestamp("2000-02-01"), nxt], columns=stocks)
    rf = pd.Series(0.01, index=returns.index)
    ret, counts = _run_top_n_portfolio(scores, tilts, returns, rf, top_n=2, min_stocks=4)
    assert ret.index.tolist() == [nxt]
    assert counts.loc[nxt] == 2
    assert ret.loc[nxt] == pytest.approx(0.05)
    gap, _ = _run_top_n_portfolio(scores, tilts, returns.iloc[:1], rf, top_n=2, min_stocks=4)
    assert gap.empty


def test_long_only_selection_has_no_next_month_look_ahead() -> None:
    returns, prices, fundamentals, membership, factors, target = _synthetic_panel(n_months=48)
    sig_dt, last_dt = returns.index[-2:]
    scores = compute_security_scores(returns, prices, fundamentals, {sig_dt: membership[sig_dt]},
                                     factors["MKT"], factors["RF"])
    base = long_only_in_sample(target, factors, scores, returns, factors["RF"])
    w_vec = pd.Series(base["tilts"])
    mat = pd.concat([scores[f].loc[sig_dt] for f in ACTIVE_FACTORS], axis=1)
    mat.columns = list(ACTIVE_FACTORS)
    top = mat.fillna(0.0).dot(w_vec).nlargest(50).index
    returns.loc[last_dt] = 3.0  # tempting substitutes, all outside the selected set
    returns.loc[last_dt, top] = np.nan
    returns.loc[last_dt, top[0]] = -1.0
    alt = long_only_in_sample(target, factors, scores, returns, factors["RF"])
    assert alt["returns"].loc[last_dt] == pytest.approx((-1.0 - factors.RF.loc[last_dt]) / 50)
    assert alt["n_stocks"].loc[last_dt] == 50
    assert alt["diagnostics"] == {
        "n_missing_returns": 49, "months_with_missing_returns": 1, "max_missing_returns": 49,
    }


def test_oos_uses_sorted_history_and_needs_no_future_target_or_factors() -> None:
    returns, prices, fund, membership, factors, target = _synthetic_panel(n_months=63)
    dates = returns.index[59:]
    scores = compute_security_scores(returns, prices, fund, {d: membership[d] for d in dates},
                                     factors.MKT, factors.RF)
    full = long_only_out_of_sample(target, factors, scores, returns, factors.RF)
    assert full["returns"].index.tolist() == dates[1:].tolist()
    for i in range(60, 63):
        # Only the first i observations exist at formation, in reverse chronological order.
        prefix = long_only_out_of_sample(target.iloc[:i][::-1], factors.iloc[:i][::-1], scores,
                                         returns.iloc[:i + 1], factors.RF)
        pd.testing.assert_series_equal(prefix["returns"], full["returns"].loc[:returns.index[i]])


def test_reconstruct_sp500_membership_point_in_time() -> None:
    curr = [{"symbol": "AAA"}, {"symbol": "BBB"}, {"symbol": "NEW"}]
    hist = [
        {"date": "2010-06-15", "symbol": "NEW", "removedTicker": "OLD"},
        {"date": "2000-01-10", "symbol": "BBB", "removedTicker": "ANCIENT"},
    ]
    months = pd.to_datetime(["1999-12-31", "2005-12-31", "2015-12-31"])
    by_m, ever = _reconstruct_sp500_membership(curr, hist, months)
    assert by_m[pd.Timestamp("2015-12-31")] == {"AAA", "BBB", "NEW"}
    assert by_m[pd.Timestamp("2005-12-31")] == {"AAA", "BBB", "OLD"}
    assert by_m[pd.Timestamp("1999-12-31")] == {"AAA", "OLD", "ANCIENT"}
    assert ever == {"AAA", "BBB", "NEW", "OLD", "ANCIENT"}
