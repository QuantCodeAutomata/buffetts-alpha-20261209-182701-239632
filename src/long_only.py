"""Security-level long-only top-50 Buffett-style portfolios (Section 6, Table 2, Table C1).

Following Section 6 (p. 47) and Appendix C (p. 53) of Frazzini, Kabiller and Pedersen (2018),
at the end of each calendar month t we construct the security-level portfolio weights of the
six factor portfolios (value-weighted MKT, Fama-French 2x3 value-weighted SMB, HML, UMD, QMJ,
and Frazzini-Pedersen rank-weighted beta-scaled BAB) using strictly time-t information (6-month
accounting reporting lag, trailing monthly returns). Each security's active-tilt weight is

    w^{Active}_{i,t} = m_t w^{MKT}_{i,t} + s_t w^{SMB}_{i,t} + h_t w^{HML}_{i,t}
                     + u_t w^{UMD}_{i,t} + b_t w^{BAB}_{i,t} + q_t w^{QMJ}_{i,t},

where (m, s, h, u, b, q) are the active factor loadings from the beta-adjusted regression of
Section 6 (full-sample for Table 2, expanding-window real-time for Table C1). The unleveraged
long-only portfolio sorts all eligible stocks at month-end t by w^{Active}_{i,t} and holds the
top 50 stocks equal-weighted over month t+1. Only the expanding-window strategy also estimates
its loadings causally. The reporting lag approximates availability, not filing or revision dates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.style import _style_estimates

ACTIVE_FACTORS = config.STYLE_FACTORS


def _rank_z(s: pd.Series) -> pd.Series:
    """Cross-sectional rank z-score z(rank(x)) of Asness, Frazzini and Pedersen (2019)."""
    valid = s.replace([np.inf, -np.inf], np.nan).dropna()
    if len(valid) < 5:
        return pd.Series(np.nan, index=s.index)
    r = valid.rank(method="average")
    sd = float(r.std(ddof=1))
    if not np.isfinite(sd) or sd == 0.0:
        return pd.Series(np.nan, index=s.index)
    out = pd.Series(np.nan, index=s.index)
    out.loc[valid.index] = (r - float(r.mean())) / sd
    return out


def _prepare_annual_fundamentals(fundamentals: pd.DataFrame) -> pd.DataFrame:
    """Compute annual raw Profitability, Growth, Safety, Payout & Book Equity metrics per firm."""
    if fundamentals.empty:
        return pd.DataFrame()
    df = fundamentals.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    ta = df["total_assets"].where(df["total_assets"] > 0)
    be = df["book_equity"].where(df["book_equity"] > 0)
    rev = df["revenue"].where(df["revenue"] > 0)

    df["gpoa"] = df["gross_profit"] / ta
    df["roe"] = df["net_income"] / be
    df["roa"] = df["net_income"] / ta
    df["cfoa"] = df["ocf"] / ta
    df["gmar"] = df["gross_profit"] / rev
    df["acc"] = -(df["net_income"] - df["ocf"]) / ta

    df["lev"] = -df["total_debt"].fillna(0.0) / ta
    df["ebit_ta"] = df["ebit"] / ta
    df["re_ta"] = df["retained_earnings"] / ta

    payout_num = df["dividends_paid"].fillna(0.0).abs() + df["stock_repurchased"].fillna(0.0).abs()
    df["payout_ratio"] = payout_num / np.maximum(df["net_income"].fillna(0.0), 0.01 * ta)

    # Match prior fiscal year-ends by year: a missing statement must not extend
    # the growth, stability or issuance lookbacks by another year.
    growth = ["gpoa", "roe", "roa", "cfoa", "gmar"]
    year = df["date"].dt.year
    annual = df.assign(year=year).drop_duplicates(["ticker", "year"], keep="last")
    annual = annual.set_index(["ticker", "year"])[growth + ["shares_out"]]
    prior = {}
    for lag in range(1, 6):
        keys = pd.MultiIndex.from_arrays([df["ticker"], year - lag])
        prior[lag] = annual.reindex(keys).set_axis(df.index)
    for col in growth:
        d5 = df[col] - prior[5][col]
        d3 = df[col] - prior[3][col]
        df[f"d_{col}"] = d5.combine_first(d3)
    roe = pd.concat([df["roe"], *(prior[i]["roe"] for i in range(1, 5))], axis=1)
    df["evol"] = -roe.std(axis=1).where(roe.count(axis=1) >= 3)
    sh = df["shares_out"].where(df["shares_out"] > 0)
    prev_sh = prior[1]["shares_out"]
    df["eiss"] = -(sh / prev_sh.where(prev_sh > 0) - 1.0)

    # Assumed availability date (fiscal year-end + reporting lag).
    df["avail_date"] = df["date"] + pd.DateOffset(months=config.ACCOUNTING_LAG_MONTHS)
    return df


def _two_by_three_weights(me_s: pd.Series, sig_s: pd.Series, *, size_spread: bool) -> pd.Series:
    """Average nonempty value-weighted cells within each leg; never trade just one leg."""
    df = pd.DataFrame({"me": me_s, "sig": sig_s}).replace([np.inf, -np.inf], np.nan).dropna()
    df = df[df["me"] > 0]
    out = pd.Series(0.0, index=me_s.index)
    if len(df) < 30:
        return out
    med_me = df["me"].median()
    q30, q70 = df["sig"].quantile(0.30), df["sig"].quantile(0.70)
    small = df["me"] <= med_me
    big = ~small
    # A tie at both cuts belongs to the middle, not simultaneously to both tails.
    hi = df["sig"] >= q70 if q30 < q70 else df["sig"] > q70
    lo = df["sig"] <= q30 if q30 < q70 else df["sig"] < q30
    if size_spread:
        long, short = small, big
        buckets = (lo, ~(lo | hi), hi)
    else:
        long, short = hi, lo
        buckets = (small, big)
    if not long.any() or not short.any():
        return out
    for leg, sign in ((long, 1.0), (short, -1.0)):
        cells = [df.loc[leg & bucket, "me"] for bucket in buckets]
        cells = [cell for cell in cells if not cell.empty]
        for cell in cells:
            out.loc[cell.index] = sign * (cell / cell.sum()) / len(cells)
    return out


def _ff2x3_weights(me_s: pd.Series, sig_s: pd.Series, *, high_long: bool = True) -> pd.Series:
    """Fama-French 2x3 value-weighted long-short factor weights (sum long = +1, sum short = -1)."""
    w = _two_by_three_weights(me_s, sig_s, size_spread=False)
    return w if high_long else -w


def _smb_weights(me_s: pd.Series, bm_s: pd.Series) -> pd.Series:
    """Fama-French 2x3 value-weighted SMB portfolio weights (Small minus Big across B/M terciles)."""
    return _two_by_three_weights(me_s, bm_s, size_spread=True)


def _bab_weights(beta_s: pd.Series) -> pd.Series:
    """Frazzini-Pedersen (2014) BAB portfolio weights: w_L / beta_L - w_H / beta_H."""
    b = beta_s[np.isfinite(beta_s) & (beta_s > 0.1)]
    out = pd.Series(0.0, index=beta_s.index)
    if len(b) < 30:
        return out
    r = b.rank(method="average")
    r_bar = float(r.mean())
    lo_mask = r < r_bar
    hi_mask = r > r_bar
    w_l = r_bar - r[lo_mask]
    w_h = r[hi_mask] - r_bar
    if w_l.sum() > 0 and w_h.sum() > 0:
        # Each leg must contribute exactly one unit of beta in magnitude.
        out.loc[w_l.index] = w_l / w_l.dot(b[lo_mask])
        out.loc[w_h.index] = -w_h / w_h.dot(b[hi_mask])
    return out


def compute_security_scores(
    returns: pd.DataFrame,
    prices: pd.DataFrame,
    fundamentals: pd.DataFrame,
    membership: dict[pd.Timestamp, set[str]],
    market_excess: pd.Series,
    rf: pd.Series,
) -> dict[str, pd.DataFrame]:
    """Monthly security-level factor portfolio weights (MKT, SMB, HML, UMD, BAB, QMJ) at month-end t.

    Each matrix has month-end index ``t`` (signal formation date) and columns = tickers;
    entries are non-NaN only for point-in-time index members priced at month ``t``.
    """
    months = pd.DatetimeIndex(sorted(membership.keys()))
    # A priced member need not have a return history (or any subsequent observation).
    # Insert missing calendar months so rolling windows cannot reach too far back.
    tickers = sorted(prices.columns)
    ret = returns.reindex(index=returns.index.union(months), columns=tickers).sort_index().asfreq("ME")
    ret = ret.where(np.isfinite(ret))
    px = prices.reindex(columns=tickers).sort_index()
    mkt = market_excess.reindex(ret.index)
    rf_al = rf.reindex(ret.index)
    exc = ret.sub(rf_al, axis=0)

    # 1. Trailing 12-to-2 month momentum (UMD) at each month-end t
    window = config.MOMENTUM_LOOKBACK_MONTHS - config.MOMENTUM_SKIP_MONTHS
    gross = (1.0 + ret).shift(config.MOMENTUM_SKIP_MONTHS)
    mom_raw = gross.rolling(window).apply(np.prod, raw=True) - 1.0

    # 2. Rolling 60-month shrunk market beta (BAB, Frazzini-Pedersen 2014)
    w_beta = config.BETA_WINDOW_MONTHS
    m_min = config.BETA_MIN_MONTHS
    mkt_mat = pd.DataFrame(
        np.broadcast_to(mkt.to_numpy()[:, None], exc.shape),
        index=exc.index,
        columns=exc.columns,
    )
    valid_mask = exc.notna() & mkt_mat.notna()
    ex_v = exc.where(valid_mask)
    mk_v = mkt_mat.where(valid_mask)
    cnt = valid_mask.rolling(w_beta, min_periods=m_min).sum()
    mean_y = ex_v.rolling(w_beta, min_periods=m_min).mean()
    mean_x = mk_v.rolling(w_beta, min_periods=m_min).mean()
    mean_xy = (ex_v * mk_v).rolling(w_beta, min_periods=m_min).mean()
    mean_x2 = (mk_v * mk_v).rolling(w_beta, min_periods=m_min).mean()
    var_x = (mean_x2 - mean_x * mean_x).where(lambda v: v > 1e-10)
    beta_ols = ((mean_xy - mean_x * mean_y) / var_x).where(cnt >= m_min).clip(-2.0, 5.0)
    beta_shrunk = config.BETA_SHRINKAGE_WEIGHT * beta_ols + (1.0 - config.BETA_SHRINKAGE_WEIGHT) * 1.0

    # 3. Prepare lagged annual fundamentals for fast point-in-time month-end lookup
    fund = _prepare_annual_fundamentals(fundamentals)
    fund_by_tk = {tk: g.sort_values("avail_date") for tk, g in fund.groupby("ticker")} if not fund.empty else {}

    weight_tables = {f: pd.DataFrame(np.nan, index=months, columns=tickers, dtype=float) for f in ACTIVE_FACTORS}

    for dt in months:
        mem = sorted(membership[dt] & set(tickers))
        if not dt.is_month_end or len(mem) < config.LONG_ONLY_MIN_STOCKS or dt not in px.index:
            continue
        px_row = px.loc[dt, mem]

        # Latest available annual statement per member (avail_date <= dt and not older than 24m)
        min_fy_dt = dt - pd.DateOffset(months=24 + config.ACCOUNTING_LAG_MONTHS)
        recs: dict[str, pd.Series] = {}
        for tk in mem:
            g = fund_by_tk.get(tk)
            if g is None or g.empty:
                continue
            avail = g["avail_date"].to_numpy()
            pos = int(np.searchsorted(avail, np.datetime64(dt), side="right")) - 1
            if pos >= 0 and g["date"].iloc[pos] >= min_fy_dt:
                recs[tk] = g.iloc[pos]
        if len(recs) < config.LONG_ONLY_MIN_STOCKS:
            continue
        f_cs = pd.DataFrame.from_dict(recs, orient="index").reindex(mem)

        # Restrict the cross-section *before* ranking and scaling BAB or QMJ.
        me = px_row.where(px_row > 0) * f_cs["shares_out"]
        me = me[np.isfinite(me) & (me > 0)]
        if len(me) < config.LONG_ONLY_MIN_STOCKS:
            continue
        eligible = me.index
        f_cs = f_cs.loc[eligible]
        bm = f_cs["book_equity"].where(lambda s: s > 0) / me
        mom_row = mom_raw.loc[dt, eligible]
        beta_row = beta_shrunk.loc[dt, eligible]

        # QMJ = z(z(Profitability) + z(Growth) + z(Safety) + z(Payout))
        prof_parts = pd.concat([_rank_z(f_cs[c]) for c in ("gpoa", "roe", "roa", "cfoa", "gmar", "acc")], axis=1)
        z_prof = _rank_z(prof_parts.mean(axis=1))

        grow_parts = pd.concat([_rank_z(f_cs[f"d_{c}"]) for c in ("gpoa", "roe", "roa", "cfoa", "gmar")], axis=1)
        z_grow = _rank_z(grow_parts.mean(axis=1))

        safe_parts = pd.concat([
            _rank_z(-beta_row),
            _rank_z(f_cs["lev"]),
            _rank_z(f_cs["ebit_ta"]),
            _rank_z(f_cs["re_ta"]),
            _rank_z(f_cs["evol"]),
        ], axis=1)
        z_safe = _rank_z(safe_parts.mean(axis=1))

        pay_parts = pd.concat([_rank_z(f_cs["payout_ratio"]), _rank_z(f_cs["eiss"])], axis=1)
        z_pay = _rank_z(pay_parts.mean(axis=1))

        qmj_score = _rank_z(pd.concat([z_prof, z_grow, z_safe, z_pay], axis=1).mean(axis=1))

        weight_tables["MKT"].loc[dt, eligible] = me / me.sum()
        weight_tables["SMB"].loc[dt, eligible] = _smb_weights(me, bm)
        weight_tables["HML"].loc[dt, eligible] = _ff2x3_weights(me, bm)
        weight_tables["UMD"].loc[dt, eligible] = _ff2x3_weights(me, mom_row)
        weight_tables["BAB"].loc[dt, eligible] = _bab_weights(beta_row)
        weight_tables["QMJ"].loc[dt, eligible] = _ff2x3_weights(me, qmj_score)

    return weight_tables


def _run_top_n_portfolio(
    score_tables: dict[str, pd.DataFrame],
    tilts_by_month: pd.DataFrame,
    returns: pd.DataFrame,
    rf: pd.Series,
    *,
    top_n: int = config.LONG_ONLY_TOP_N,
    min_stocks: int = config.LONG_ONLY_MIN_STOCKS,
    diagnostics: dict[str, int] | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Rank signed active weights and hold the selected names at fixed 1/N weights.

    For an otherwise observed month, proxy a missing holding return by RF (zero excess).
    This is a data convention, not a delisting payoff. Count affected positions separately
    from ``n_stocks``, which records the number selected at formation.
    """
    out_dates: list[pd.Timestamp] = []
    out_rets: list[float] = []
    missing: list[int] = []

    for dt in tilts_by_month.index.sort_values():
        if not dt.is_month_end or dt not in score_tables["MKT"].index:
            continue
        w_vec = tilts_by_month.loc[dt, list(ACTIVE_FACTORS)]
        if not np.isfinite(w_vec).all() or float(w_vec.abs().sum()) == 0.0:
            continue

        mat = pd.concat([score_tables[f].loc[dt] for f in ACTIVE_FACTORS], axis=1)
        mat.columns = list(ACTIVE_FACTORS)
        mat = mat.dropna(subset=["MKT"])
        if len(mat) < max(min_stocks, top_n):
            continue
        active_w = mat.fillna(0.0).dot(w_vec)
        top = active_w.nlargest(top_n).index

        nxt = dt + pd.offsets.MonthEnd(1)
        if nxt not in returns.index or nxt not in rf.index or not np.isfinite(rf.loc[nxt]):
            continue
        realized = returns.loc[nxt].reindex(top)
        excess = realized - rf.loc[nxt]
        observed = np.isfinite(excess)
        missing.append(top_n - int(observed.sum()))
        out_dates.append(nxt)
        out_rets.append(float(excess.where(observed, 0.0).sum()) / top_n)

    if diagnostics is not None:
        diagnostics.update(
            n_missing_returns=sum(missing),
            months_with_missing_returns=sum(n > 0 for n in missing),
            max_missing_returns=max(missing, default=0),
        )
    s_ret = pd.Series(out_rets, index=pd.DatetimeIndex(out_dates), name="long_only_excess", dtype=float)
    s_n = pd.Series(top_n, index=s_ret.index, name="n_stocks")
    return s_ret, s_n


def long_only_in_sample(
    target_excess: pd.Series,
    factors: pd.DataFrame,
    score_tables: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    rf: pd.Series,
) -> dict[str, object]:
    """In-sample long-only top-50 Buffett-style portfolio (Table 2, Section 6)."""
    est = _style_estimates(target_excess, factors, config.STYLE_FACTORS)
    tilts = est["loadings"]  # exact active loadings (m, s, h, u, b, q) of r^Active
    start_m = target_excess.index.min() - pd.offsets.MonthEnd(1)
    end_m = target_excess.index.max() - pd.offsets.MonthEnd(1)
    sig_months = score_tables["MKT"].index[
        (score_tables["MKT"].index >= start_m) & (score_tables["MKT"].index <= end_m)
    ]
    tilts_df = pd.DataFrame([tilts.to_dict()] * len(sig_months), index=sig_months)
    diagnostics = {}
    ser, counts = _run_top_n_portfolio(score_tables, tilts_df, returns, rf, diagnostics=diagnostics)
    return {
        "returns": ser,
        "n_stocks": counts,
        "diagnostics": diagnostics,
        "tilts": {k: float(v) for k, v in tilts.items()},
        "leverage": 1.0,
    }


def long_only_out_of_sample(
    target_excess: pd.Series,
    factors: pd.DataFrame,
    score_tables: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    rf: pd.Series,
    *,
    min_months: int = config.OOS_MIN_MONTHS,
) -> dict[str, object]:
    """Real-time expanding-window long-only top-50 Buffett-style portfolio (Table C1, Appendix C)."""
    data = pd.concat(
        [target_excess.rename("y"), factors[list(config.STYLE_FACTORS)]],
        axis=1,
        join="inner",
    ).dropna().sort_index()
    tilt_rows: dict[pd.Timestamp, dict[str, float]] = {}
    # The last observed target/factor month can itself form a portfolio. Its next
    # return need not coincide with another complete target/factor observation.
    for i in range(min_months, len(data) + 1):
        hist = data.iloc[:i]
        sig_date = hist.index[-1]
        if sig_date not in score_tables["MKT"].index:
            continue
        est = _style_estimates(hist["y"], hist[list(config.STYLE_FACTORS)], config.STYLE_FACTORS)
        tilt_rows[sig_date] = {k: float(v) for k, v in est["loadings"].items()}
    tilts_df = pd.DataFrame.from_dict(tilt_rows, orient="index").sort_index()
    diagnostics = {}
    ser, counts = _run_top_n_portfolio(score_tables, tilts_df, returns, rf, diagnostics=diagnostics)
    return {
        "returns": ser,
        "n_stocks": counts,
        "diagnostics": diagnostics,
        "tilts_last": tilt_rows[ser.index[-1] - pd.offsets.MonthEnd(1)] if not ser.empty else {},
        "leverage": 1.0,
    }
