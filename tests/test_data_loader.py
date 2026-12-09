"""Unit tests of the data-preparation helpers (no network access)."""

import pandas as pd
import pytest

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


def test_unapproved_host_is_rejected_before_any_request() -> None:
    with pytest.raises(UnapprovedSourceError):
        _download("https://www.berkshirehathaway.com/letters/2016ltr.pdf")
