"""Unit tests of the data-preparation helpers (no network access)."""

from types import SimpleNamespace

import pandas as pd
import pytest

from data import data_loader as loader
from data.data_loader import UnapprovedSourceError, _download, monthly_returns_from_bars


def _bars(closes: dict[str, float], ticker: str = "AAA") -> pd.DataFrame:
    dates = pd.to_datetime(list(closes))
    return pd.DataFrame({"date": dates, "ticker": ticker, "close": list(closes.values())})


def test_monthly_returns_use_last_close_of_each_month() -> None:
    bars = _bars({"2016-01-15": 90.0, "2016-01-29": 100.0, "2016-02-29": 110.0, "2016-03-31": 99.0})
    returns = monthly_returns_from_bars(bars)
    assert returns["AAA"].dropna().round(6).tolist() == [0.1, -0.1]


def test_missing_month_is_not_filled() -> None:
    bars = _bars({"2016-01-29": 100.0, "2016-03-31": 120.0})
    returns = monthly_returns_from_bars(bars)
    assert returns["AAA"].isna().all()


def test_empty_bars_give_empty_frame() -> None:
    assert monthly_returns_from_bars(pd.DataFrame()).empty


@pytest.mark.parametrize("bad", [0, -1, float("inf")])
def test_invalid_month_end_price_breaks_both_returns(bad) -> None:
    bars = _bars({"2016-01-29": 100, "2016-02-29": bad, "2016-03-31": 110})
    assert monthly_returns_from_bars(bars)["AAA"].isna().all()


def test_wide_bars_cannot_assign_one_price_series_to_two_symbols() -> None:
    wide = pd.DataFrame({"timestamp": ["2016-02-01T05:00:00Z"], **dict.fromkeys(loader.FIELDS, 10)})
    with pytest.raises(loader.DataloaderError):
        loader._tidy(wide, [{"ticker": "AAA"}, {"ticker": "BBB"}])
    assert loader._tidy(wide, [{"ticker": "AAA"}])["close"].tolist() == [10]


@pytest.fixture
def price_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "CACHE_DIR", tmp_path / "bars")
    monkeypatch.setattr(loader, "MASSIVE_DIRECT_CACHE_DIR", tmp_path / "direct")
    monkeypatch.setattr(loader, "MONTHLY_CACHE_DIR", tmp_path / "monthly")
    monkeypatch.setattr(loader, "load_dotenv", lambda: None)
    monkeypatch.delenv("DATALOADER_API_KEY", raising=False)
    monkeypatch.setenv("MASSIVE_API_KEY", "synthetic")
    monkeypatch.setattr(loader.requests.Session, "request", lambda *a, **kw: pytest.fail("network"))


def _response(rows, status=200, next_url=None):
    return SimpleNamespace(status_code=status, headers={},
                           json=lambda: {"results": rows, "next_url": next_url})


def _daily_prices():
    return [{"t": pd.Timestamp(day, tz="America/New_York").value // 1_000_000,
             "o": price, "h": price, "l": price, "c": price}
            for day, price in [("2016-01-29", 100), ("2016-02-29", 110)]]


def test_total_returns_reinvest_all_same_day_cash_at_ex_close() -> None:
    bars = _bars({"2016-01-29": 100, "2016-02-05": 80, "2016-02-10": 90, "2016-02-29": 99})
    bars["open"] = bars["low"] = bars["high"] = bars["close"]
    bars["volume"] = 25
    loader._reinvest_dividends(bars, [
        {"ex_dividend_date": "2016-02-10", "cash_amount": 9, "split_adjusted_cash_amount": 4.5},
        {"ex_dividend_date": "2016-02-05", "cash_amount": 12, "split_adjusted_cash_amount": 6},
        {"ex_dividend_date": "2016-02-05", "cash_amount": 4, "split_adjusted_cash_amount": 2},
    ])
    expected = (80 + 6 + 2) / 100 * (90 + 4.5) / 80 * 99 / 90 - 1
    assert monthly_returns_from_bars(bars)["AAA"].iloc[0] == pytest.approx(expected)
    assert bars["close"].iloc[-1] == 99
    assert bars["close"].equals(bars["open"])
    assert (bars["volume"] == 25).all()


def test_peer_and_holdings_use_same_split_adjusted_cash(price_cache, monkeypatch) -> None:
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        if url.endswith("dividends"):
            return _response([{"ex_dividend_date": "2016-02-29", "cash_amount": 4,
                               "split_adjusted_cash_amount": 2}])
        return _response(_daily_prices())

    monkeypatch.setattr(loader._HTTP_SESSION, "get", get)
    start, end = "2016-01-01", "2016-02-29"
    universe = pd.DataFrame({"ticker": ["AAA"], "identity_date": [end]})
    for _ in range(2):
        peer, _ = loader.load_universe_monthly_returns(universe, start, end)
        holdings, _ = loader.load_monthly_returns(["AAA"], start, end, end)
        assert peer["AAA"].iloc[0] == pytest.approx(0.12)
        assert holdings["AAA"].iloc[0] == pytest.approx(0.12)
    assert len(calls) == 2
    assert calls[1].endswith("/stocks/v1/dividends")


@pytest.mark.parametrize("extra", [{}, {"currency": "CAD", "split_adjusted_cash_amount": 2},
                                   {"ex_dividend_date": "2016-02-15", "split_adjusted_cash_amount": 2}])
def test_unusable_cash_event_invalidates_only_affected_month(price_cache, monkeypatch, extra) -> None:
    dividend = {"ex_dividend_date": "2016-02-29", "cash_amount": 4, **extra}
    third = dict(_daily_prices()[-1], t=pd.Timestamp("2016-03-31", tz="America/New_York").value // 1_000_000)
    responses = iter([_response([*_daily_prices(), third]), _response([dividend])])
    monkeypatch.setattr(loader._HTTP_SESSION, "get", lambda *a, **kw: next(responses))
    for _ in range(2):
        bars, _ = loader._massive_direct_bars_one("AAA", "2016-01-01", "2016-03-31")
        ret = monthly_returns_from_bars(bars)["AAA"]
        assert pd.isna(ret.iloc[0]) and ret.iloc[1] == 0.0


def test_switching_local_extracts_invalidates_monthly_cache(price_cache, monkeypatch, tmp_path) -> None:
    for i in (1, 2):
        root = tmp_path / str(i)
        root.mkdir()
        monkeypatch.setenv("LIMEX_DB_DIR", str(root))
        panel = pd.DataFrame({"AAA": [i / 10]}, index=[pd.Timestamp("2000-02-29")])
        panel.to_csv(root / "pre2003_holdings_returns.csv.gz")
        returns, _ = loader.load_monthly_returns(["AAA"], "2000-01-01", "2000-02-29", "2000-02-29")
        assert returns["AAA"].iloc[0] == i / 10


def test_direct_and_monthly_loads_reuse_raw_caches_without_keys(price_cache, monkeypatch) -> None:
    responses = iter([_response(_daily_prices()), _response([])])
    monkeypatch.setattr(loader._HTTP_SESSION, "get", lambda *a, **kw: next(responses))
    args = ["2016-01-01", "2016-02-29"]
    loader.load_ohlcv(["NA"], *args, identity_date=args[-1])
    monkeypatch.delenv("MASSIVE_API_KEY")
    bars, _ = loader._massive_direct_bars_one("NA", *args)
    assert bars["ticker"].tolist() == ["NA", "NA"]
    monkeypatch.setattr(loader, "_massive_direct_bars_one", lambda *a: pytest.fail("raw cache miss"))
    returns, _ = loader.load_monthly_returns(["NA"], *args, args[-1])
    assert returns["NA"].iloc[0] == pytest.approx(0.1)


def test_incomplete_dividends_do_not_poison_caches(price_cache, monkeypatch) -> None:
    dividend = {"dividend_type": "CD", "ex_dividend_date": "2016-02-29", "cash_amount": 1}
    responses = iter([_response(_daily_prices()), _response([dividend], next_url="page2"),
                      _response([], status=403), _response(_daily_prices()), _response([])])
    monkeypatch.setattr(loader._HTTP_SESSION, "get", lambda *a, **kw: next(responses))
    args = (["AAA"], "2016-01-01", "2016-02-29", "2016-02-29")
    returns, meta = loader.load_monthly_returns(*args)
    assert returns.empty and "AAA" in meta["failed"]
    returns, meta = loader.load_monthly_returns(*args)
    assert not meta["failed"]
    assert returns["AAA"].iloc[0] == pytest.approx(0.1)


def test_failed_ticker_retried_even_when_other_bars_succeed(price_cache, monkeypatch) -> None:
    def direct(ticker, *args):
        if ticker == "BBB":
            return pd.DataFrame(), {"ticker": ticker, "error": {"message": "Massive aggs HTTP 503"}}
        return _bars({"2016-01-29": 100, "2016-02-29": 110}), {"ticker": ticker, "data_source": "massive"}

    monkeypatch.setattr(loader, "_massive_direct_bars_one", direct)
    _, meta = loader.load_monthly_returns(["AAA", "BBB"], "2016-01-01", "2016-02-29", "2016-02-29")
    assert "BBB" in meta["failed"]
    assert not list(loader.CACHE_DIR.glob("*.csv.gz"))
    assert not list(loader.MONTHLY_CACHE_DIR.glob("*.csv.gz"))


def test_pre_cutoff_window_uses_only_local_returns_and_respects_end(price_cache, monkeypatch) -> None:
    panel = pd.DataFrame({"AAA": [0.1, 0.2, 0.3]}, index=pd.date_range("2000-01-31", periods=3, freq="ME"))
    monkeypatch.setattr(loader, "load_limex_pre2003_returns", lambda tickers: panel)
    monkeypatch.setattr(loader, "load_ohlcv", lambda *a, **kw: pytest.fail("inverted price window"))
    returns, meta = loader.load_monthly_returns(["AAA"], "2000-02-01", "2000-03-10", "2000-03-10")
    assert returns["AAA"].tolist() == [0.2]
    assert meta == {"sources": {"AAA": "limex_db"}, "failed": {}}


def test_no_partial_last_month_on_fresh_or_cached_load(price_cache, monkeypatch) -> None:
    bars = _bars({"2016-01-29": 100, "2016-02-29": 110, "2016-03-10": 95})
    meta = {"ticker_details": [{"ticker": "AAA", "data_source": "massive"}], "failed": {}}
    monkeypatch.setattr(loader, "load_ohlcv", lambda *a, **kw: (bars, meta))
    for _ in range(2):
        returns, _ = loader.load_monthly_returns(["AAA"], "2016-01-01", "2016-03-10", "2016-03-10")
        assert returns.index.tolist() == [pd.Timestamp("2016-02-29")]


def test_massive_missing_option_flag_is_not_an_option(monkeypatch) -> None:
    row = dict(period="2016-03-31", filing_date="2016-05-01", form_type="13F-HR", accession_number="a",
               market_value=100, issuer_name="AAA", title_of_class="COM", cusip="037833100",
               shares_or_principal_amount=10, shares_or_principal_type="SH")
    monkeypatch.setattr(loader, "_f13_massive_get_all", lambda *a: [row, dict(row, put_call="CALL")])
    period = pd.Timestamp(row["period"])
    rows = loader._combine_period(loader._massive_period_filings(period)[period])
    assert loader._aggregate(rows, period, "massive_13f")["value_usd"].tolist() == [100_000]


def test_empty_massive_common_equity_quarter_falls_back_to_edgar(monkeypatch) -> None:
    period = pd.Timestamp("2016-03-31")
    row = dict(issuer="AAA", title_of_class="COM", cusip_raw="037833100", shares=10,
               value_k=100, sh_prn="SH", put_call=None)
    filing = {"form": "13F-HR", "rows": [row]}
    massive = {period: [dict(filing, rows=[dict(row, put_call="CALL")])]}
    monkeypatch.setattr(loader, "_massive_period_filings", lambda end: massive)
    monkeypatch.setattr(loader, "_edgar_filings", lambda: pd.DataFrame({"period": [period]}))
    monkeypatch.setattr(loader, "_edgar_period_filings", lambda *a: [filing])
    assert loader.load_13f_holdings()["source"].tolist() == ["edgar_13f"]


def test_pre_13f_holdings_stop_at_requested_date(monkeypatch) -> None:
    letters = pd.DataFrame({"period": pd.to_datetime(["1990-12-31", "1991-12-31"]), "value_usd": [1, 2]})
    monkeypatch.setattr(loader, "load_letter_common_stock_holdings", lambda *a: letters)
    monkeypatch.setattr(loader, "load_13f_holdings", lambda *a: pytest.fail("no 13F yet"))
    assert loader.load_public_holdings("1991-06-30")["value_usd"].tolist() == [1]


def test_repeated_filing_page_does_not_cache_partial_data(price_cache, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(loader, "F13_CACHE_DIR", tmp_path / "13f")
    response = _response([{"ticker": "AAA"}], next_url=loader.MASSIVE_ROOT + "/test")
    monkeypatch.setattr(loader, "_get", lambda *a, **kw: response)
    with pytest.raises(loader.Holdings13FError, match="repeated page"):
        loader._f13_massive_get_all("/test", {})
    assert not list(loader.F13_CACHE_DIR.glob("*.json"))


def test_unapproved_host_is_rejected_before_any_request() -> None:
    with pytest.raises(UnapprovedSourceError):
        _download("https://example.com/unapproved/report.pdf")


def test_reinvest_dividends_deduplicates_identical_rows_but_keeps_distinct_same_day() -> None:
    bars = pd.DataFrame({
        "date": pd.to_datetime(["2009-05-14", "2009-05-15", "2009-05-18"]),
        "open": [100.0, 100.0, 100.0],
        "high": [100.0, 100.0, 100.0],
        "low": [100.0, 100.0, 100.0],
        "close": [100.0, 100.0, 100.0],
    })
    divs = [
        # Two duplicate Massive records with different internal IDs
        {"id": "dup1", "ex_dividend_date": "2009-05-15", "record_date": "2009-05-19",
         "pay_date": "2009-06-10", "currency": "USD", "distribution_type": "recurring",
         "cash_amount": 1.0, "split_adjusted_cash_amount": 1.0},
        {"id": "dup2", "ex_dividend_date": "2009-05-15", "record_date": "2009-05-19",
         "pay_date": "2009-06-10", "currency": "USD", "distribution_type": "recurring",
         "cash_amount": 1.0, "split_adjusted_cash_amount": 1.0},
        # Distinct special dividend on the exact same ex-date (must be summed)
        {"id": "spec1", "ex_dividend_date": "2009-05-15", "record_date": "2009-05-19",
         "pay_date": "2009-06-10", "currency": "USD", "distribution_type": "special",
         "cash_amount": 2.0, "split_adjusted_cash_amount": 2.0},
    ]
    loader._reinvest_dividends(bars, divs)
    # Gross return across 2009-05-14 -> 2009-05-15 should be (100 + 1 + 2) / 100 = 1.03, not 1.04
    assert bars["close"].iloc[1] / bars["close"].iloc[0] == pytest.approx(1.03)
