"""Experiment 4: public stocks (13F) versus private companies (Section 4, Appendix B, Table 2).

Run: python -m exp.exp4_decomposition
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.decomposition import decomposition_identity_error, subperiod_excess_returns
from src.performance import annualized_stats
from src.pipeline import build_dataset, series_excess

RESULTS = Path(__file__).resolve().parents[1] / "results"

PAPER_TABLE2 = {  # beta, avg excess, volatility, idio vol, Sharpe, IR; Table 2
    "berkshire": (0.69, 0.186, 0.235, 0.211, 0.79, 0.64),
    "public": (0.77, 0.120, 0.162, 0.112, 0.74, 0.51),
    "private": (0.29, 0.093, 0.206, 0.201, 0.45, 0.35),
    "market": (1.00, 0.075, 0.153, 0.0, 0.49, None),
}


def table2_rows(series: dict[str, pd.Series], market: pd.Series) -> pd.DataFrame:
    """Table 2 statistics plus sub-period excess returns, one row per series."""
    rows = {}
    for name, ex in series.items():
        st = annualized_stats(ex, market)
        rows[name] = {"start": f"{ex.index[0]:%Y-%m}", "end": f"{ex.index[-1]:%Y-%m}", **st,
                      **subperiod_excess_returns(ex, config.SUBPERIODS_5Y)}
    return pd.DataFrame(rows).T


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    ds = build_dataset()
    dec = ds["decomposition"]
    ex = series_excess(ds)
    mkt = ds["factors"]["MKT"]
    series = {**ex, "market": mkt}
    t2 = table2_rows(series, mkt)
    t2.loc["market", ["alpha", "idio_vol", "information_ratio"]] = float("nan")
    t2["leverage_avg"] = [float(dec["leverage"].mean()), 1.0, 1.0, 1.0]
    for i, col in enumerate(("paper_beta", "paper_avg_excess", "paper_volatility", "paper_idio_vol",
                             "paper_sharpe", "paper_ir")):
        t2[col] = [PAPER_TABLE2[n][i] for n in t2.index]
    t2.to_csv(RESULTS / "exp4_table2_decomposition.csv")
    print(t2.drop(columns=["start", "end"]).astype(float).round(3).T.to_string())

    err = decomposition_identity_error(dec)
    w = dec["w_private"].dropna()
    pub = ds["public"].dropna(subset=["covered_weight"])
    letter_months = pub.index.year <= config.PRE_1999_LETTER_HOLDINGS_END + 1
    summary = {
        "decomposition_months": [f"{w.index[0]:%Y-%m}", f"{w.index[-1]:%Y-%m}"],
        "avg_w_private": float(w.mean()), "w_private_first": float(w.iloc[0]),
        "w_private_last": float(w.iloc[-1]),
        "avg_leverage_public_private": float(dec["leverage_pp"].mean()),
        "identity_max_abs_error": float(err.abs().max()),
        "public_portfolio_months": [f"{pub.index[0]:%Y-%m}", f"{pub.index[-1]:%Y-%m}"],
        "avg_holdings_coverage": float(pub["covered_weight"].mean()),
        "min_holdings_coverage": float(pub["covered_weight"].min()),
        "avg_letter_coverage": float(pub.loc[letter_months, "covered_weight"].mean()),
        "avg_13f_coverage": float(pub.loc[~letter_months, "covered_weight"].mean()),
        "months_without_public_return": int(pub["r_public"].isna().sum()),
        "avg_n_stocks": float(pub["n_stocks"].mean()),
        "max_abs_private_return": float(dec["r_private"].abs().max()),
        "paper_avg_w_private": 0.65, "paper_w_private_2017": 0.78,
    }
    (RESULTS / "exp4_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(w.index, 100 * w.values, label="Private / (Private + Public)")
    ax.axhline(65, color="grey", ls="--", label="Paper average 1980-2017 (65%)")
    ax.set_ylim(0, 100)
    ax.set_xlabel("Month")
    ax.set_ylabel("Weight of private holdings (%)")
    ax.set_title("Berkshire Hathaway: private companies versus public stocks")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exp4_private_weight.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
