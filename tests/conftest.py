"""Shared pytest configuration: the market_data marker and a cached reduced real-data slice."""

from __future__ import annotations

import os

import pandas as pd
import pytest
from dotenv import load_dotenv

from data.data_loader import load_aqr_factors, load_monthly_returns

SLICE_TICKERS = ["BRK.A", "BRK.B", "KO", "AXP"]  # Berkshire classes and two long-held 13F stocks
SLICE_START, SLICE_END = "2014-01-01", "2016-12-31"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: tests that load a reduced slice of real market data")


@pytest.fixture(scope="session")
def market_slice(request: pytest.FixtureRequest) -> dict[str, pd.DataFrame]:
    """Monthly returns of a few names and the AQR factors over 2014-2016, cached between runs."""
    load_dotenv()
    if not os.environ.get("DATALOADER_API_KEY") or not os.environ.get("MASSIVE_API_KEY"):
        pytest.skip("DATALOADER_API_KEY / MASSIVE_API_KEY not set: real-data slice unavailable")
    cache = request.config.cache.mkdir("buffett_market_slice")
    ret_path, fac_path = cache / "returns.csv", cache / "factors.csv"
    if ret_path.exists() and fac_path.exists():
        returns = pd.read_csv(ret_path, index_col=0, parse_dates=True)
        factors = pd.read_csv(fac_path, index_col=0, parse_dates=True)
    else:
        returns, meta = load_monthly_returns(SLICE_TICKERS, SLICE_START, SLICE_END, SLICE_END)
        assert set(meta["sources"].values()) == {"massive"}
        factors = load_aqr_factors()
        factors = factors[(factors.index >= pd.Timestamp(SLICE_START)) & (factors.index <= pd.Timestamp(SLICE_END))]
        returns.to_csv(ret_path)
        factors.to_csv(fac_path)
    return {"returns": returns, "factors": factors}
