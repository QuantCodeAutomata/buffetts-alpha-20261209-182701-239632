"""Experiment 6: in-sample systematic Buffett-style portfolios (Section 6, Tables 2 and 5, Figure 3).

Run: python -m exp.exp6_style_in_sample
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_sp500_long_only_panel
from src import config
from src.decomposition import subperiod_excess_returns
from src.long_only import compute_security_scores, long_only_in_sample
from src.performance import annualized_stats
from src.pipeline import build_dataset, series_excess
from src.style import style_given_loadings, style_in_sample, two_way_regressions

RESULTS = Path(__file__).resolve().parents[1] / "results"

PAPER_STYLE = {  # beta, avg excess, vol, idio vol, Sharpe, IR, leverage; Table 2 (long-short)
    "berkshire": (0.69, 0.285, 0.235, 0.211, 1.21, 1.11, 5.09),
    "public": (0.77, 0.190, 0.162, 0.112, 1.17, 1.13, 2.99),
    "private": (0.29, 0.181, 0.206, 0.201, 0.88, 0.78, 4.14),
}
PAPER_LONG_ONLY = {  # beta, avg excess, vol, idio vol, Sharpe, IR, leverage; Table 2 (long-only top 50)
    "berkshire": (0.85, 0.084, 0.137, 0.044, 0.61, 0.45, 1.00),
    "public": (0.86, 0.086, 0.138, 0.045, 0.62, 0.38, 1.00),
    "private": (0.87, 0.083, 0.143, 0.051, 0.58, 0.25, 1.00),
}
PAPER_TABLE5 = {  # correlation, alpha actual-on-style (t), alpha style-on-actual (t); Table 5
    "berkshire": (0.48, 0.054, 1.64, 0.187, 5.85),
    "public": (0.73, 0.003, 0.17, 0.102, 5.99),
    "private": (0.26, 0.035, 0.98, 0.142, 4.10),
}
PAPER_T4_LOADINGS = {  # MKT, SMB, HML, UMD, BAB, QMJ loadings; Table 4, column 4 of each series
    "berkshire": (0.95, -0.13, 0.40, -0.05, 0.27, 0.47),
    "public": (0.95, -0.05, 0.25, -0.09, 0.15, 0.37),
    "private": (0.42, -0.23, 0.22, -0.05, 0.14, 0.07),
}


def paper_loading_check(factors: pd.DataFrame, own_start: dict[str, str]) -> pd.DataFrame:
    """Hold the published loadings fixed, but match residual risk within each window."""
    starts = {"berkshire": config.PAPER_START, "public": config.PUBLIC_START_PAPER,
              "private": config.PRIVATE_START_PAPER}
    rows = {}
    for name, p in PAPER_STYLE.items():
        row = {"paper_window_start": starts[name][:7]}
        for label, start in (("paper_window", starts[name]), ("replication_window", own_start[name])):
            s = style_given_loadings(factors.loc[start:config.PAPER_END], config.STYLE_FACTORS, p[0],
                                     pd.Series(PAPER_T4_LOADINGS[name], index=config.STYLE_FACTORS), p[3])
            row[f"sharpe_{label}"] = float(s.mean() / s.std(ddof=1) * np.sqrt(12.0))
            row[f"avg_excess_{label}"] = float(12.0 * s.mean())
        row["replication_window_start"] = own_start[name]
        row["paper_sharpe"] = p[4]
        rows[name] = row
    return pd.DataFrame(rows).T


def figure3(name: str, actual: pd.Series, style: pd.Series, market: pd.Series, rf: pd.Series) -> None:
    """Cumulative log total return of the series, its style portfolio and the volatility-matched market."""
    data = pd.concat([actual.rename("a"), style.rename("s"), market.rename("m")],
                     axis=1, join="inner").dropna().sort_index()
    lev_m = data["a"].std() / data["m"].std()
    r = rf.reindex(data.index)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for col, label in (("a", f"Actual ({name})"), ("s", "Buffett-style portfolio"),
                       ("m", f"Market levered to same volatility (x{lev_m:.2f})")):
        ex = data[col] * (lev_m if col == "m" else 1.0)
        ax.plot(data.index, np.log1p(ex + r).cumsum(), label=label)
    ax.set_xlabel("Month")
    ax.set_ylabel("Cumulative log return")
    ax.set_title(f"Figure 3: {name} versus systematic Buffett-style portfolio")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / f"exp6_figure3_{name}.png", dpi=120)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    ds = build_dataset()
    factors = ds["factors"]
    mkt = factors["MKT"]
    rows, t5 = {}, {}
    for name, ex in series_excess(ds).items():
        res = style_in_sample(ex, factors, config.STYLE_FACTORS)
        st = annualized_stats(res["excess"], mkt)
        p = PAPER_STYLE[name]
        rows[name] = {"start": f"{ex.index[0]:%Y-%m}", "end": f"{ex.index[-1]:%Y-%m}", **st,
                      "leverage": res["leverage"], "active_scale": res["active_scale"],
                      **{f"load_{k}": float(v) for k, v in res["loadings"].items()},
                      **subperiod_excess_returns(res["excess"], config.SUBPERIODS_5Y),
                      "paper_beta": p[0], "paper_avg_excess": p[1], "paper_volatility": p[2],
                      "paper_idio_vol": p[3], "paper_sharpe": p[4], "paper_ir": p[5],
                      "paper_leverage": p[6]}
        q = PAPER_TABLE5[name]
        t5[name] = {**two_way_regressions(ex, res["excess"], mkt), "paper_correlation": q[0],
                    "paper_alpha_actual_on_style": q[1], "paper_t_actual_on_style": q[2],
                    "paper_alpha_style_on_actual": q[3], "paper_t_style_on_actual": q[4]}
        figure3(name, ex, res["excess"], mkt, ds["rf"])
    check = paper_loading_check(factors, {k: v["start"] for k, v in rows.items()})
    check.to_csv(RESULTS / "exp6_paper_loading_check.csv")
    print(check.to_string())
    t2 = pd.DataFrame(rows).T
    t2.to_csv(RESULTS / "exp6_table2_style_in_sample.csv")
    t5 = pd.DataFrame(t5).T
    t5.to_csv(RESULTS / "exp6_table5_two_way.csv")
    print(t2.drop(columns=["start", "end"]).astype(float).round(3).T.to_string())
    print(t5.astype(float).round(3).T.to_string())

    # Long-only top-50 unleveraged Buffett-style portfolios (Section 6, Table 2 right panel)
    panel = load_sp500_long_only_panel(config.LONG_ONLY_START, config.PAPER_END)
    scores = compute_security_scores(
        panel["returns"], panel["prices"], panel["fundamentals"],
        panel["membership"], mkt, ds["rf"],
    )
    lo_rows = {}
    for name, ex in series_excess(ds).items():
        lo = long_only_in_sample(ex, factors, scores, panel["returns"], ds["rf"])
        r_lo = lo["returns"]
        st_lo = annualized_stats(r_lo, mkt)
        p = PAPER_LONG_ONLY[name]
        lo_rows[name] = {
            "start": f"{r_lo.index[0]:%Y-%m}", "end": f"{r_lo.index[-1]:%Y-%m}",
            **st_lo, "leverage": lo["leverage"],
            "avg_n_stocks": float(lo["n_stocks"].mean()),
            **lo["diagnostics"],
            **subperiod_excess_returns(r_lo, config.SUBPERIODS_5Y),
            "paper_beta": p[0], "paper_avg_excess": p[1], "paper_volatility": p[2],
            "paper_idio_vol": p[3], "paper_sharpe": p[4], "paper_ir": p[5],
            "paper_leverage": p[6],
        }
    t2_lo = pd.DataFrame(lo_rows).T
    t2_lo.to_csv(RESULTS / "exp6_table2_long_only_in_sample.csv")
    print("\nTable 2 Long-Only Top-50 (in-sample):")
    print(t2_lo.drop(columns=["start", "end"]).astype(float).round(3).T.to_string())


if __name__ == "__main__":
    main()
