"""Unit tests of src/performance.py on synthetic monthly returns."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.performance import (annualized_stats, cross_section_ratios, cumulative_growth,
                             factor_regression, max_drawdown, optimal_market_combination,
                             period_return, universe_summary)


def _months(n: int) -> pd.DatetimeIndex:
    return pd.date_range("1980-01-31", periods=n, freq="ME")


def test_annualized_stats_matches_paper_definitions() -> None:
    rng = np.random.default_rng(0)
    idx = _months(480)
    mkt = pd.Series(rng.normal(0.006, 0.045, 480), idx)
    eps = pd.Series(rng.normal(0.0, 0.05, 480), idx)
    y = 0.01 + 0.7 * mkt + eps
    st = annualized_stats(y, mkt)
    assert st["avg_excess"] == pytest.approx(12 * y.mean())
    assert st["volatility"] == pytest.approx(np.sqrt(12) * y.std(ddof=1))
    assert st["sharpe"] == pytest.approx(st["avg_excess"] / st["volatility"])
    assert st["beta"] == pytest.approx(0.7, abs=0.1)
    assert st["alpha"] == pytest.approx(0.12, abs=0.05)
    assert st["information_ratio"] == pytest.approx(st["alpha"] / st["idio_vol"])
    assert st["idio_vol"] < st["volatility"]


def test_market_on_itself_has_unit_beta_and_zero_idio() -> None:
    mkt = pd.Series(np.random.default_rng(1).normal(0.005, 0.04, 120), _months(120))
    st = annualized_stats(mkt, mkt)
    assert st["beta"] == pytest.approx(1.0)
    assert st["idio_vol"] == pytest.approx(0.0, abs=1e-12)


def test_annualized_stats_rejects_too_short_series() -> None:
    with pytest.raises(ValueError):
        annualized_stats(pd.Series([0.01, 0.02], _months(2)), pd.Series([0.0, 0.01], _months(2)))


def test_factor_regression_recovers_loadings() -> None:
    rng = np.random.default_rng(2)
    idx = _months(600)
    f = pd.DataFrame(rng.normal(0, 0.03, (600, 3)), idx, columns=["MKT", "SMB", "HML"])
    y = 0.002 + f @ np.array([0.9, -0.3, 0.4]) + rng.normal(0, 0.005, 600)
    out = factor_regression(y, f, ("MKT", "SMB", "HML"))
    assert out["alpha"] == pytest.approx(0.024, abs=0.005)
    assert out["beta_SMB"] == pytest.approx(-0.3, abs=0.03)
    assert out["beta_HML"] == pytest.approx(0.4, abs=0.03)
    assert out["t_alpha"] > 2
    assert out["n_obs"] == 600
    assert 0 < out["adj_r2"] <= 1


def test_cumulative_growth_and_period_return() -> None:
    r = pd.Series([0.1, -0.5, 1.0], _months(3))
    assert cumulative_growth(r).iloc[-1] == pytest.approx(1.1)
    assert period_return(r, "1980-01-31", "1980-03-31") == pytest.approx(0.0)
    with pytest.raises(ValueError):
        period_return(r, "1990-01-31", "1990-03-31")


def test_max_drawdown_finds_peak_and_trough() -> None:
    r = pd.Series([0.1, 0.1, -0.2, -0.25, 0.3], _months(5))
    dd = max_drawdown(r)
    assert dd["max_drawdown"] == pytest.approx(0.8 * 0.75 - 1)
    assert dd["peak"] == "1980-02-29"
    assert dd["trough"] == "1980-04-30"


def test_optimal_combination_consistent_with_treynor_black() -> None:
    rng = np.random.default_rng(3)
    idx = _months(2000)
    mkt = pd.Series(rng.normal(0.006, 0.044, 2000), idx)
    asset = 0.008 + 0.7 * mkt + pd.Series(rng.normal(0, 0.05, 2000), idx)
    res = optimal_market_combination(asset, mkt, 1001)
    assert 0 < res["optimal_weight"] < 1
    assert res["optimal_sharpe"] >= res["market_sharpe"]
    assert res["optimal_sharpe"] == pytest.approx(res["treynor_black_sharpe"], abs=0.03)


def test_cross_section_ratios_min_history_and_values() -> None:
    rng = np.random.default_rng(4)
    idx = _months(100)
    mkt = pd.Series(rng.normal(0.005, 0.04, 100), idx)
    panel = pd.DataFrame({"a": 0.5 * mkt + rng.normal(0.002, 0.02, 100),
                          "b": rng.normal(0, 0.05, 100)}, idx)
    panel.iloc[:80, 1] = np.nan
    out = cross_section_ratios(panel, mkt, min_months=30)
    assert list(out.index) == ["a"]
    st = annualized_stats(panel["a"], mkt)
    assert out.loc["a", "sharpe"] == pytest.approx(st["sharpe"])
    assert out.loc["a", "information_ratio"] == pytest.approx(st["information_ratio"])


def test_universe_summary_rank_and_percentile() -> None:
    vals = pd.Series(np.arange(1, 101) / 100.0)
    s = universe_summary(vals, 1.0)
    assert s["rank"] == 1 and s["percentile"] == 100.0 and s["n"] == 100
    s = universe_summary(vals, 0.5)
    assert s["rank"] == 51 and s["percentile"] == pytest.approx(50.0)
    with pytest.raises(ValueError):
        universe_summary(pd.Series(dtype=float), 0.1)
