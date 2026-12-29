"""Shared pytest configuration: the market_data marker and a cached reduced real-data slice."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import pytest
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.data_loader import load_monthly_returns, load_paper_factors

SLICE_TICKERS = ["BRK.A", "BRK.B", "KO", "AXP"]
SLICE_START, SLICE_END = "2014-01-01", "2016-12-31"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: tests that load a reduced slice of real market data")


@pytest.fixture(scope="session")
def market_slice() -> dict[str, pd.DataFrame]:
    """Monthly returns of a few names and the paper factors over 2014-2016, cached between runs."""
    load_dotenv()
    if not os.environ.get("MASSIVE_API_KEY"):
        pytest.skip("MASSIVE_API_KEY not set: real-data slice unavailable")
    # Reuse the loader's versioned caches, not a second copy in the test tree.
    returns, meta = load_monthly_returns(SLICE_TICKERS, SLICE_START, SLICE_END, SLICE_END)
    assert meta["sources"] == dict.fromkeys(SLICE_TICKERS, "massive")
    factors = load_paper_factors().loc[SLICE_START:SLICE_END]
    return {"returns": returns, "factors": factors}
