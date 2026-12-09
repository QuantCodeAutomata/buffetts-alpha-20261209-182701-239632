"""Workflow tests on a reduced slice of real data (marked market_data)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.performance import annualized_stats, factor_regression
from src.style import style_in_sample, style_out_of_sample

pytestmark = pytest.mark.market_data
NAMES = ("MKT", "SMB", "HML", "UMD", "BAB", "QMJ")


def _brk_excess(market_slice: dict[str, pd.DataFrame]) -> tuple[pd.Series, pd.DataFrame]:
    r, f = market_slice["returns"], market_slice["factors"]
    return (r["BRK.A"] - f["RF"].reindex(r.index)).dropna(), f


def test_slice_is_monthly_and_inside_window(market_slice) -> None:
    r = market_slice["returns"]
    assert r.index.is_monotonic_increasing and r.index.is_month_end.all()
    assert r.index.min() >= pd.Timestamp("2014-01-31") and r.index.max() <= pd.Timestamp("2016-12-31")
    assert (r.abs() < 0.5).all().all()


def test_class_a_and_b_track_the_same_claim(market_slice) -> None:
    r = market_slice["returns"][["BRK.A", "BRK.B"]].dropna()
    assert r.corr().iloc[0, 1] > 0.95


def test_berkshire_beta_positive_and_below_market_scale(market_slice) -> None:
    y, f = _brk_excess(market_slice)
    stats = annualized_stats(y, f["MKT"])
    assert 0.2 < stats["beta"] < 1.5
    assert stats["idio_vol"] < stats["volatility"]


def test_factor_regression_uses_every_month(market_slice) -> None:
    y, f = _brk_excess(market_slice)
    out = factor_regression(y, f, NAMES)
    assert out["n_obs"] == len(y.index.intersection(f.index))
    assert np.isfinite([out[f"beta_{n}"] for n in NAMES]).all()


def test_style_out_of_sample_no_look_ahead_on_real_slice(market_slice) -> None:
    y, f = _brk_excess(market_slice)
    oos = style_out_of_sample(y, f, NAMES, min_months=12)
    assert oos["excess"].index.min() > y.index[11]
    perturbed = y.copy()
    perturbed.iloc[-1] += 1.0  # changing the last return must not change earlier forecasts
    oos2 = style_out_of_sample(perturbed, f, NAMES, min_months=12)
    pd.testing.assert_series_equal(oos["excess"], oos2["excess"])
    ins = style_in_sample(y, f, NAMES)
    assert ins["leverage"] > 0
