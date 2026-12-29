"""Unit tests of the 13F portfolio, balance-sheet decomposition and float cost."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.decomposition import (balance_sheet_decomposition, decomposition_identity_error,
                               monthly_balance_sheet, public_portfolio, subperiod_excess_returns)
from src.float_cost import annual_cost_of_float, table3


def _returns() -> pd.DataFrame:
    idx = pd.date_range("2000-01-31", periods=9, freq="ME")
    return pd.DataFrame({"AAA": [0.01] * 9, "BBB": [0.03] * 9, "CCC": [np.nan] * 3 + [0.05] * 6}, idx)


def test_public_portfolio_constant_weights_and_quarterly_refresh() -> None:
    holdings = pd.DataFrame({
        "period": pd.to_datetime(["1999-12-31", "1999-12-31", "2000-03-31"]),
        "ticker": ["AAA", "BBB", "CCC"], "value_usd": [300.0, 100.0, 50.0]})
    out = public_portfolio(holdings, _returns())
    assert out.loc["1999-12-31", "public_mv"] == pytest.approx(400.0)
    assert out.loc["2000-01-31", "r_public"] == pytest.approx(0.015)
    assert out.loc["2000-02-29", "public_mv"] == pytest.approx(400 * 1.015 ** 2)
    assert out.loc["2000-03-31", "r_public"] == pytest.approx(0.015)
    assert out.loc["2000-03-31", "public_mv"] == pytest.approx(50.0)
    assert out.loc["2000-04-30", "r_public"] == pytest.approx(0.05)
    assert out.loc["2000-04-30", "public_mv"] == pytest.approx(50 * 1.05)
    assert (out["covered_weight"].dropna() <= 1).all()


def test_public_portfolio_uses_reported_period_total_mv() -> None:
    holdings = pd.DataFrame({
        "period": pd.to_datetime(["1999-12-31", "1999-12-31", "2000-03-31"]),
        "ticker": ["AAA", "UNPRICED", "BBB"],
        "value_usd": [300.0, 200.0, 400.0],
        "period_total_mv_usd": [1000.0, 1000.0, 800.0],
    })
    out = public_portfolio(holdings, _returns())
    assert out.loc["1999-12-31", "public_mv"] == pytest.approx(1000.0)
    assert out.loc["2000-01-31", "r_public"] == pytest.approx(0.01)
    assert out.loc["2000-01-31", "public_mv"] == pytest.approx(1000.0 * 1.01)
    assert out.loc["2000-01-31", "covered_weight"] == pytest.approx(0.30)
    assert out.loc["2000-03-31", "public_mv"] == pytest.approx(800.0)
    assert out.loc["2000-04-30", "public_mv"] == pytest.approx(800.0 * 1.03)


def _decomposition() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    idx = pd.date_range("2001-01-31", periods=36, freq="ME")
    bs = pd.DataFrame({"fiscal_year": [2000, 2001, 2002], "total_assets_musd": [100.0, 120, 140],
                       "shareholders_equity_musd": [60.0, 65, 70], "cash_musd": [10.0, 12, 8],
                       "debt_musd": [5.0, 5, 5]})
    book = monthly_balance_sheet(bs, idx)
    r_eq = pd.Series(rng.normal(0.01, 0.05, 36), idx)
    equity = 80 * (1 + r_eq).cumprod()
    public = pd.DataFrame({"r_public": rng.normal(0.01, 0.04, 36),
                           "public_mv": 30e6 * (1 + rng.normal(0, 0.02, 36))}, idx)
    rf = pd.Series(0.002, idx)
    return balance_sheet_decomposition(equity, r_eq, rf, book, public, pd.Series(20.0, idx))


def test_monthly_balance_sheet_uses_prior_fiscal_year() -> None:
    dec = _decomposition()
    row = dec.iloc[0]
    assert row["ta_mv"] == pytest.approx(100 + row["equity_mv"] - 60)
    assert row["cash_mv"] == 10.0
    assert dec.loc["2002-01-31", "cash_mv"] == 12.0


def test_decomposition_identity_holds_exactly() -> None:
    dec = _decomposition()
    err = decomposition_identity_error(dec)
    assert len(err) == 35
    assert err.abs().max() < 1e-12
    assert (dec["w_private"].between(0, 1)).all()
    np.testing.assert_allclose(dec["leverage"], dec["leverage_pp"])
    assert (dec["alt_leverage"] > 1).all()


def test_subperiod_excess_returns() -> None:
    idx = pd.date_range("2000-01-31", periods=24, freq="ME")
    s = pd.Series([0.01] * 12 + [0.02] * 12, idx)
    out = subperiod_excess_returns(s, ((2000, 2000), (2001, 2001), (2005, 2006)))
    assert out["2000-2000"] == pytest.approx(0.12)
    assert out["2001-2001"] == pytest.approx(0.24)
    assert np.isnan(out["2005-2006"])


def test_cost_of_float_and_table3() -> None:
    fh = pd.DataFrame({"year": [2000, 2001, 2002, 2003], "float_musd": [100.0, 100, 200, 200],
                       "underwriting_gain_musd": [0.0, -5.0, 3.0, 2.0]})
    cost = annual_cost_of_float(fh)
    assert list(cost.index) == [2001, 2002, 2003]
    assert cost.loc[2001, "cost_pct"] == pytest.approx(5.0)
    assert cost.loc[2002, "cost_pct"] == pytest.approx(-2.0)
    rates = pd.DataFrame({"tbill": [4.0, 3.0, 1.0]}, index=[2001, 2002, 2003])
    t3 = table3(cost, rates, ((2001, 2002),), (2001, 2003))
    assert t3.loc["2001-2002", "frac_negative"] == pytest.approx(0.5)
    assert t3.loc["2001-2002", "spread_tbill"] == pytest.approx(((5 - 4) + (-2 - 3)) / 2)
    assert t3.loc["2001-2003", "n_years"] == 3


def test_cost_of_float_reported_truncated_column() -> None:
    fh = pd.DataFrame({
        "year": [1995, 1996, 2006],
        "float_musd": [3800.0, 6700.0, 50887.0],
        "avg_float_musd": [3607.2, 5250.0, 50087.0],
        "underwriting_gain_musd": [19.6, 200.0, 3838.0],
        "reported_cost_pct": [0.0, 0.0, -7.54],
        "is_negative": [True, True, True],
    })
    cost = annual_cost_of_float(fh)
    assert cost.loc[1995, "cost_pct"] == pytest.approx(0.0)
    assert bool(cost.loc[1995, "negative"]) is True
    assert cost.loc[2006, "cost_pct"] == pytest.approx(-7.54)


def test_float_estimates_use_average_balance_and_never_bridge_missing_years() -> None:
    fh = pd.DataFrame({"year": [2002, 2003, 2005], "reported_cost_pct": [0, np.nan, np.nan],
                       "float_musd": [100, 300, 500], "underwriting_gain_musd": [1, 10, 20]})
    cost = annual_cost_of_float(fh)
    assert cost["cost_pct"].to_dict() == {2002: 0, 2003: -5}


def test_unmapped_filing_stops_prior_holdings_but_preserves_next_report() -> None:
    h = pd.DataFrame({"period": pd.date_range("1999-12-31", periods=3, freq="QE"),
                      "ticker": ["AAA", None, "BBB"], "value_usd": [100, 200, 300]})
    public = public_portfolio(h, _returns())
    assert public.loc["2000-04":"2000-06", "r_public"].isna().all()
    assert public.loc["2000-04-30", "covered_weight"] == 0
    assert public.loc["2000-06-30", "public_mv"] == 300
    assert public.loc["2000-07-31", "r_public"] == pytest.approx(0.03)


def test_annual_fields_and_private_returns_do_not_bridge_missing_observations() -> None:
    idx = pd.to_datetime(["2000-12-31", "2001-02-28", "2001-12-31"])
    bs = pd.DataFrame({"fiscal_year": [2000, 2001], "total_assets_musd": [100, 100],
                       "shareholders_equity_musd": [60, 60], "cash_musd": [1, np.nan]})
    book = monthly_balance_sheet(bs, idx)
    assert pd.isna(book["cash_musd"].iloc[-1])
    pub = pd.DataFrame({"r_public": 0.01, "public_mv": 10e6}, index=idx)
    dec = balance_sheet_decomposition(pd.Series(80, idx), pd.Series(0.03, idx),
                                      pd.Series(0.001, idx), book, pub)
    assert dec["r_private"].isna().all()
