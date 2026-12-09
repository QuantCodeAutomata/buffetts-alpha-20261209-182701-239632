"""Experiment 1: Buffett's track record versus all U.S. stocks (Section 2, Table 1, Figures 1-2).

Run: python -m exp.exp1_track_record
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_point_in_time_universe, load_universe_monthly_returns
from src import config
from src.performance import (annualized_stats, cross_section_ratios, cumulative_growth,
                             max_drawdown, optimal_market_combination, period_return,
                             universe_summary)
from src.pipeline import berkshire_returns, load_factors

RESULTS = Path(__file__).resolve().parents[1] / "results"

PAPER_BRK = {"avg_excess": 0.186, "volatility": 0.235, "sharpe": 0.79, "beta": 0.69,
             "information_ratio": 0.64}
PAPER_MKT = {"avg_excess": 0.075, "volatility": 0.153, "sharpe": 0.49}


def stock_universes(panel: pd.DataFrame, months: pd.DatetimeIndex) -> dict[str, list[str]]:
    """Table 1 stock universes on the realized sample window (column lists)."""
    first, last = months[0], months[-1]
    n_obs = panel.notna().sum()
    alive_first = panel.loc[first].notna() if first in panel.index else pd.Series(False, panel.columns)
    alive_last = panel.loc[last].notna() if last in panel.index else pd.Series(False, panel.columns)
    out = {"all stocks": list(panel.columns),
           f"alive in {first:%Y-%m} and {last:%Y-%m}": list(panel.columns[alive_first & alive_last])}
    for years in config.MIN_HISTORY_YEARS_RUN:
        out[f">= {years}-year history"] = list(n_obs.index[n_obs >= 12 * years])
    return out


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    factors = load_factors()
    mkt, rf = factors["MKT"], factors["RF"]
    brk_r, brk_meta = berkshire_returns()
    brk = (brk_r["BRK"] - rf.reindex(brk_r.index)).dropna()
    months = brk.index
    print(f"Berkshire sample {months[0]:%Y-%m}..{months[-1]:%Y-%m}, {len(months)} months")

    # Berkshire and market statistics (Section 2)
    rows = {"Berkshire": annualized_stats(brk, mkt), "Market": annualized_stats(mkt.reindex(months), mkt)}
    stats = pd.DataFrame(rows).T
    stats["paper_avg_excess"] = [PAPER_BRK["avg_excess"], PAPER_MKT["avg_excess"]]
    stats["paper_volatility"] = [PAPER_BRK["volatility"], PAPER_MKT["volatility"]]
    stats["paper_sharpe"] = [PAPER_BRK["sharpe"], PAPER_MKT["sharpe"]]
    stats.to_csv(RESULTS / "exp1_berkshire_market_stats.csv")
    print(stats.round(3).to_string())

    total = brk_r["BRK"].reindex(months)
    growth = float(cumulative_growth(total).iloc[-1])
    mkt_total = (mkt + rf).reindex(months)
    dd = max_drawdown(total)
    combo = optimal_market_combination(brk, mkt.reindex(months), config.OPTIMAL_WEIGHT_GRID)
    ab_corr = float(brk_r[["BRK.A", "BRK.B"]].dropna().corr().iloc[0, 1])
    peak, trough = dd["peak"], dd["trough"]
    summary = {
        "sample_start": f"{months[0]:%Y-%m}", "sample_end": f"{months[-1]:%Y-%m}",
        "n_months": int(len(months)),
        "growth_of_1_berkshire": growth,
        "growth_of_1_market": float(cumulative_growth(mkt_total).iloc[-1]),
        "berkshire_max_drawdown": dd["max_drawdown"], "drawdown_peak": peak, "drawdown_trough": trough,
        "market_return_same_window": period_return(mkt_total, peak, trough),
        "sharpe_ratio_berkshire_over_market": float(rows["Berkshire"]["sharpe"] / rows["Market"]["sharpe"]),
        **combo,
        "corr_class_a_b_returns": ab_corr,
        "paper_growth_of_1": 3685.0, "paper_drawdown": -0.44, "paper_market_same_window": 0.32,
        "paper_optimal_weight": 0.72, "paper_optimal_sharpe": 0.81,
        "berkshire_sources": brk_meta["sources"],
    }
    (RESULTS / "exp1_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # Cross-section of U.S. common stocks (Table 1, Panel B)
    universe = load_point_in_time_universe(list(config.UNIVERSE_SNAPSHOT_DATES))
    panel, meta = load_universe_monthly_returns(universe, config.PRICE_START, config.PAPER_END)
    panel = panel.reindex(months)
    panel = panel.drop(columns=[c for c in config.BRK_TICKERS if c in panel.columns])
    print(f"universe rows {len(universe)}, loaded {panel.notna().any().sum()} stocks, failed {len(meta['failed'])}")
    excess = panel.sub(rf.reindex(months), axis=0)
    ratios = cross_section_ratios(excess, mkt, config.MIN_MONTHS_FOR_RATIOS)
    own = rows["Berkshire"]
    table = []
    universes = stock_universes(panel, months)
    for name, cols in universes.items():
        sub = ratios.reindex([c for c in cols if c in ratios.index]).dropna()
        for metric, key in (("Sharpe ratio", "sharpe"), ("Information ratio", "information_ratio")):
            values = pd.concat([sub[key], pd.Series({"BRK": own[key]})])
            table.append({"universe": name, "metric": metric, **universe_summary(values, own[key])})
    t1 = pd.DataFrame(table)
    t1.to_csv(RESULTS / "exp1_table1_stocks.csv", index=False)
    print(t1.round(3).to_string())
    coverage = {"universe_rows": int(len(universe)),
                "snapshots": universe.groupby("identity_date").size().to_dict(),
                "stocks_with_returns": int(panel.notna().any().sum()),
                "stocks_with_ratios": int(len(ratios)), "failed_tickers": int(len(meta["failed"])),
                "non_massive_sources": int(sum(v != "massive" for v in meta["sources"].values()))}
    (RESULTS / "exp1_universe_coverage.json").write_text(json.dumps(coverage, indent=2))

    # Figure 1 analogue: IR histogram of stocks with the longest available history
    longest = list(universes)[-1]
    ir = ratios.reindex([c for c in universes[longest] if c in ratios.index])["information_ratio"].dropna()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(ir.clip(-1.5, 1.5), bins=np.linspace(-1.5, 1.5, 61), color="steelblue", alpha=0.8,
            label=f"U.S. common stocks, {longest} (n={len(ir)})")
    ax.axvline(own["information_ratio"], color="red", lw=2,
               label=f"Berkshire Hathaway IR = {own['information_ratio']:.2f}")
    ax.set_xlabel("Annualized Information ratio (market-adjusted)")
    ax.set_ylabel("Number of stocks")
    ax.set_title(f"Information ratios of U.S. common stocks, {months[0]:%Y-%m} to {months[-1]:%Y-%m}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exp1_figure1_stock_ir_histogram.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
