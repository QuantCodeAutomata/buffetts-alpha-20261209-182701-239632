"""Experiment 7: expanding-window Buffett-style simulations (Appendix C, Table C1).

Run: python -m exp.exp7_style_out_of_sample
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from data.data_loader import load_sp500_long_only_panel
from src import config
from src.decomposition import subperiod_excess_returns
from src.long_only import compute_security_scores, long_only_out_of_sample
from src.performance import annualized_stats
from src.pipeline import build_dataset, series_excess
from src.style import style_in_sample, style_out_of_sample, two_way_regressions

RESULTS = Path(__file__).resolve().parents[1] / "results"

PAPER_C1 = {  # beta, avg excess, vol, idio vol, Sharpe, IR, average leverage; Table C1 (long-short)
    "berkshire": (0.64, 0.399, 0.296, 0.280, 1.35, 1.24, 6.93),
    "public": (0.68, 0.193, 0.184, 0.152, 1.05, 0.90, 3.84),
    "private": (0.29, 0.208, 0.275, 0.272, 0.75, 0.68, 6.03),
}
PAPER_C1_LONG_ONLY = {  # beta, avg excess, vol, idio vol, Sharpe, IR, leverage; Table C1 (long-only top 50)
    "berkshire": (0.83, 0.096, 0.134, 0.044, 0.72, 0.65, 1.00),
    "public": (0.83, 0.093, 0.135, 0.045, 0.69, 0.55, 1.00),
    "private": (0.93, 0.086, 0.148, 0.057, 0.58, 0.24, 1.00),
}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    ds = build_dataset()
    factors = ds["factors"]
    mkt = factors["MKT"]
    rows = {}
    for name, ex in series_excess(ds).items():
        oos = style_out_of_sample(ex, factors, config.STYLE_FACTORS, config.OOS_MIN_MONTHS)
        if oos["excess"].empty:
            raise ValueError(f"{name}: fewer than {config.OOS_MIN_MONTHS} months for real-time estimates")
        style_oos = oos["excess"]
        st = annualized_stats(style_oos, mkt)
        ins = style_in_sample(ex, factors, config.STYLE_FACTORS)["excess"].reindex(style_oos.index)
        ins_st = annualized_stats(ins, mkt)
        act_st = annualized_stats(ex.reindex(style_oos.index), mkt)
        tw = two_way_regressions(ex, style_oos, mkt)
        p = PAPER_C1[name]
        rows[name] = {"start": f"{style_oos.index[0]:%Y-%m}", "end": f"{style_oos.index[-1]:%Y-%m}",
                      **st, "leverage": float(oos["leverage"].mean()),
                      "active_scale": float(oos["active_scale"].mean()),
                      "in_sample_sharpe_same_months": ins_st["sharpe"],
                      "actual_sharpe_same_months": act_st["sharpe"],
                      "corr_with_actual": tw["correlation"],
                      "alpha_actual_on_oos_style": tw["alpha_actual_on_style"],
                      "t_alpha_actual_on_oos_style": tw["t_alpha_actual_on_style"],
                      **subperiod_excess_returns(style_oos, config.SUBPERIODS_5Y),
                      "paper_beta": p[0], "paper_avg_excess": p[1], "paper_volatility": p[2],
                      "paper_idio_vol": p[3], "paper_sharpe": p[4], "paper_ir": p[5],
                      "paper_leverage": p[6]}
    c1 = pd.DataFrame(rows).T
    c1.to_csv(RESULTS / "exp7_tableC1_style_out_of_sample.csv")
    print(c1.drop(columns=["start", "end"]).astype(float).round(3).T.to_string())

    # Out-of-sample long-only top-50 unleveraged Buffett-style portfolios (Appendix C, Table C1 right panel)
    panel = load_sp500_long_only_panel(config.LONG_ONLY_START, config.PAPER_END)
    scores = compute_security_scores(
        panel["returns"], panel["prices"], panel["fundamentals"],
        panel["membership"], mkt, ds["rf"],
    )
    lo_rows = {}
    for name, ex in series_excess(ds).items():
        lo = long_only_out_of_sample(ex, factors, scores, panel["returns"], ds["rf"],
                                     min_months=config.OOS_MIN_MONTHS)
        r_lo = lo["returns"]
        st_lo = annualized_stats(r_lo, mkt)
        p = PAPER_C1_LONG_ONLY[name]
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
    c1_lo = pd.DataFrame(lo_rows).T
    c1_lo.to_csv(RESULTS / "exp7_tableC1_long_only_out_of_sample.csv")
    print("\nTable C1 Long-Only Top-50 (out-of-sample):")
    print(c1_lo.drop(columns=["start", "end"]).astype(float).round(3).T.to_string())


if __name__ == "__main__":
    main()
