"""Unit tests of the systematic Buffett-style portfolios (src/style.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.performance import annualized_stats
from src.style import (style_given_loadings, style_in_sample, style_out_of_sample,
                       two_way_regressions)

NAMES = ("MKT", "SMB", "HML", "UMD", "BAB", "QMJ")


@pytest.fixture()
def synthetic() -> tuple[pd.Series, pd.DataFrame]:
    rng = np.random.default_rng(7)
    n = 300
    idx = pd.date_range("1980-01-31", periods=n, freq="ME")
    f = pd.DataFrame(rng.normal(0.004, 0.03, (n, 6)), idx, columns=list(NAMES))
    y = 0.7 * f["MKT"] + 0.4 * f["HML"] + 0.3 * f["BAB"] + 0.3 * f["QMJ"] + rng.normal(0, 0.04, n)
    return pd.Series(y, idx), f


def test_in_sample_style_matches_beta_and_idio_vol(synthetic) -> None:
    y, f = synthetic
    res = style_in_sample(y, f, NAMES)
    st_y = annualized_stats(y, f["MKT"])
    st_s = annualized_stats(res["excess"], f["MKT"])
    # Section 6: exact match of beta, idiosyncratic volatility and total volatility by OLS orthogonality
    assert res["beta"] == pytest.approx(st_y["beta"])
    assert st_s["beta"] == pytest.approx(st_y["beta"], rel=1e-9)
    assert st_s["idio_vol"] == pytest.approx(st_y["idio_vol"], rel=1e-9)
    assert st_s["volatility"] == pytest.approx(st_y["volatility"], rel=1e-9)
    assert res["active_scale"] == pytest.approx(res["sigma_I"] / res["sigma_A"])
    scaled = res["loadings"] * res["active_scale"]
    expected_lev = abs(res["beta"] + scaled["MKT"]) + scaled.drop("MKT").abs().sum()
    assert res["leverage"] == pytest.approx(expected_lev)
    assert res["loadings"]["HML"] > 0 and res["loadings"]["BAB"] > 0


def test_out_of_sample_has_no_look_ahead(synthetic) -> None:
    y, f = synthetic
    base = style_out_of_sample(y, f, NAMES, 60)["excess"]
    assert base.index[0] == y.index[60]
    y2 = y.copy()
    y2.iloc[200:] = y2.iloc[200:] * 5 + 0.1
    alt = style_out_of_sample(y2, f, NAMES, 60)["excess"]
    pd.testing.assert_series_equal(base.iloc[:140], alt.iloc[:140])
    assert not np.allclose(base.iloc[141:], alt.iloc[141:])


def test_out_of_sample_last_point_equals_in_sample_estimate(synthetic) -> None:
    y, f = synthetic
    f_ext = pd.concat([f, f.iloc[[-1]].set_axis([f.index[-1] + pd.offsets.MonthEnd(1)])])
    oos = style_out_of_sample(y, f_ext, NAMES, 60)
    ins = style_in_sample(y, f, NAMES)
    t1 = f_ext.index[-1]
    expected = ins["beta"] * f_ext.loc[t1, "MKT"] + float(
        f_ext.loc[t1, list(NAMES)] @ ins["loadings"]) * ins["active_scale"]
    assert oos["excess"].loc[t1] == pytest.approx(expected)
    assert oos["leverage"].loc[t1] == pytest.approx(ins["leverage"])
    assert oos["active_scale"].loc[t1] == pytest.approx(ins["active_scale"])


def test_two_way_regressions_identical_series(synthetic) -> None:
    y, f = synthetic
    out = two_way_regressions(y, y, f["MKT"])
    assert out["correlation"] == pytest.approx(1.0)
    assert out["loading_actual_on_style"] == pytest.approx(1.0)
    assert out["alpha_actual_on_style"] == pytest.approx(0.0, abs=1e-10)


def test_style_given_loadings_matches_estimated_style(synthetic) -> None:
    y, f = synthetic
    names = tuple(f.columns.drop("RF")) if "RF" in f.columns else tuple(f.columns)
    est = style_in_sample(y, f, names)
    total = est["loadings"].copy()
    total["MKT"] += est["beta"]
    given = style_given_loadings(f, names, est["beta"], total, est["sigma_I"] * np.sqrt(12.0))
    pd.testing.assert_series_equal(given.reindex(est["excess"].index), est["excess"],
                                   check_names=False, rtol=1e-8)


def test_style_given_loadings_rejects_bad_input(synthetic) -> None:
    _, f = synthetic
    names = tuple(c for c in f.columns if c != "RF")
    with pytest.raises(ValueError):
        style_given_loadings(f, names, 0.5, pd.Series(0.1, index=names), 0.0)
    with pytest.raises(ValueError):
        style_given_loadings(f, names, 0.5, pd.Series(0.1, index=names[:-1]), 0.2)


def test_oos_uses_calendar_months_even_when_input_is_reversed(synthetic) -> None:
    y, f = synthetic
    f = f.iloc[:65].drop(f.index[60])
    out = style_out_of_sample(y[::-1], f[::-1], NAMES, 60)
    assert out["excess"].index.tolist() == y.index[62:65].tolist()
    with pytest.raises(ValueError, match="unique"):
        style_out_of_sample(pd.concat([y, y]), f, NAMES, 60)
    with pytest.raises(ValueError, match="active volatility"):
        style_in_sample(y * 0, f, NAMES)


def test_published_loading_check_rescales_each_sample_separately(synthetic) -> None:
    from exp.exp6_style_in_sample import paper_loading_check
    _, f = synthetic
    starts = dict.fromkeys(("berkshire", "public", "private"), "1990-01")
    before = paper_loading_check(f, starts)
    f.loc[:"1983-12"] *= 10
    after = paper_loading_check(f, starts)
    pd.testing.assert_series_equal(before["avg_excess_replication_window"], after["avg_excess_replication_window"])
    assert before.loc["private", "sharpe_paper_window"] == after.loc["private", "sharpe_paper_window"]
    assert before.loc["public", "sharpe_paper_window"] != after.loc["public", "sharpe_paper_window"]
