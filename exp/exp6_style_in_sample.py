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

from src import config
from src.decomposition import subperiod_excess_returns
from src.performance import annualized_stats
from src.pipeline import build_dataset, series_excess
from src.style import style_given_loadings, style_in_sample, two_way_regressions

RESULTS = Path(__file__).resolve().parents[1] / "results"

PAPER_STYLE = {  # beta, avg excess, vol, idio vol, Sharpe, IR, leverage; Table 2 (long-short)
    "berkshire": (0.69, 0.285, 0.235, 0.211, 1.21, 1.11, 5.09),
    "public": (0.77, 0.190, 0.162, 0.112, 1.17, 1.13, 2.99),
    "private": (0.29, 0.181, 0.206, 0.201, 0.88, 0.78, 4.14),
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
    """Sharpe ratio of the style portfolio built from the reported loadings (Tables 2 and 4).

    Evaluated over the paper's 1976-2017 window and over the months of each series in this
    replication, it separates the factor data and portfolio construction from the loadings
    estimated on the Buffett series.
    """
    rows = {}
    for name, p in PAPER_STYLE.items():
        style = style_given_loadings(factors, config.STYLE_FACTORS, p[0],
                                     pd.Series(PAPER_T4_LOADINGS[name], index=config.STYLE_FACTORS), p[3])
        row = {}
        for label, start in (("paper_window", config.PAPER_START), ("replication_window", own_start[name])):
            s = style[style.index >= pd.Timestamp(start)]
            row[f"sharpe_{label}"] = float(s.mean() / s.std(ddof=1) * np.sqrt(12.0))
            row[f"avg_excess_{label}"] = float(12.0 * s.mean())
        row["replication_window_start"] = own_start[name]
        row["paper_sharpe"] = p[4]
        rows[name] = row
    return pd.DataFrame(rows).T


def figure3(name: str, actual: pd.Series, style: pd.Series, market: pd.Series, rf: pd.Series) -> None:
    """Cumulative log total return of the series, its style portfolio and the volatility-matched market."""
    data = pd.concat([actual.rename("a"), style.rename("s"), market.rename("m")], axis=1).dropna()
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
                      "leverage": res["leverage"],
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


if __name__ == "__main__":
    main()
