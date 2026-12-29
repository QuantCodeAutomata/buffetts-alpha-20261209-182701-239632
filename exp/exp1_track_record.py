"""Experiment 1: Buffett's track record versus all U.S. stocks and mutual funds (Section 2, Table 1, Figures 1-2).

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

from data.data_loader import (load_annual_berkshire_letter_returns, load_point_in_time_universe,
                              load_universe_monthly_returns, load_us_equity_mutual_fund_returns,
                              load_us_equity_mutual_funds)
from src import config
from src.performance import (annualized_stats, cross_section_ratios, cumulative_growth,
                             max_drawdown, optimal_market_combination, period_return,
                             universe_summary)
from src.pipeline import berkshire_returns, load_factors

RESULTS = Path(__file__).resolve().parents[1] / "results"

PAPER_BRK = {"avg_excess": 0.186, "volatility": 0.235, "sharpe": 0.79, "beta": 0.69,
             "information_ratio": 0.64}
PAPER_MKT = {"avg_excess": 0.075, "volatility": 0.153, "sharpe": 0.49}


def build_universes(panel: pd.DataFrame, months: pd.DatetimeIndex, label: str,
                    min_years: tuple[int, ...]) -> dict[str, list[str]]:
    """Table 1 universes on the realized sample window (column lists)."""
    first, last = months[0], months[-1]
    n_obs = panel.notna().sum()
    alive_first = panel.loc[first].notna() if first in panel.index else pd.Series(False, panel.columns)
    alive_last = panel.loc[last].notna() if last in panel.index else pd.Series(False, panel.columns)
    out = {
        f"all {label}": list(panel.columns),
        f"alive in {first:%Y-%m} and {last:%Y-%m}": list(panel.columns[alive_first & alive_last]),
        f"alive in {first:%Y-%m} with >= 10-year history": list(
            panel.columns[alive_first & (n_obs >= 12 * 10)]
        ),
    }
    for years in min_years:
        out[f">= {years}-year history"] = list(n_obs.index[n_obs >= 12 * years])
    return out


def _plot_ir_histogram(ir: pd.Series, brk_ir: float, title: str, label: str,
                       xlabel: str, ylabel: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(ir.clip(-1.5, 1.5), bins=np.linspace(-1.5, 1.5, 61), color="steelblue", alpha=0.8,
            label=f"{label} (n={len(ir)})")
    ax.axvline(brk_ir, color="red", lw=2,
               label=f"Berkshire Hathaway IR = {brk_ir:.2f}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    factors = load_factors()
    mkt, rf = factors["MKT"], factors["RF"]
    brk_r, brk_meta = berkshire_returns()
    brk = (brk_r["BRK"] - rf.reindex(brk_r.index)).dropna()
    months = brk.index
    print(f"Berkshire sample {months[0]:%Y-%m}..{months[-1]:%Y-%m}, {len(months)} months")

    rows = {
        "Berkshire": annualized_stats(brk, mkt),
        "Market": annualized_stats(mkt.reindex(months), mkt),
        "Market_1976_2017": annualized_stats(mkt, mkt),
    }
    stats = pd.DataFrame(rows).T
    stats["paper_avg_excess"] = [PAPER_BRK["avg_excess"], PAPER_MKT["avg_excess"], PAPER_MKT["avg_excess"]]
    stats["paper_volatility"] = [PAPER_BRK["volatility"], PAPER_MKT["volatility"], PAPER_MKT["volatility"]]
    stats["paper_sharpe"] = [PAPER_BRK["sharpe"], PAPER_MKT["sharpe"], PAPER_MKT["sharpe"]]
    stats.to_csv(RESULTS / "exp1_berkshire_market_stats.csv")
    print(stats.round(3).to_string())

    total = brk_r["BRK"].reindex(months)
    growth = float(cumulative_growth(total).iloc[-1])
    mkt_total = (mkt + rf).reindex(months)
    dd = max_drawdown(total)
    combo = optimal_market_combination(brk, mkt.reindex(months), config.OPTIMAL_WEIGHT_GRID)
    ab_corr = float(brk_r[["BRK.A", "BRK.B"]].dropna().corr().iloc[0, 1])
    peak, trough = dd["peak"], dd["trough"]
    dd98_brk = period_return(total, config.DRAWDOWN_EPISODE[0], config.DRAWDOWN_EPISODE[1])
    dd98_mkt = period_return(mkt_total, config.DRAWDOWN_EPISODE[0], config.DRAWDOWN_EPISODE[1])
    ann_letter = load_annual_berkshire_letter_returns()
    growth_1977_1979_annual = float((1.0 + ann_letter.loc[1977:1979, "brk_market_return"]).prod())
    growth_1977_2016_annual = float((1.0 + ann_letter.loc[1977:2016, "brk_market_return"]).prod())
    growth_1976_2016_annual = float((1.0 + ann_letter.loc[1976:2016, "brk_market_return"]).prod())
    summary = {
        "sample_start": f"{months[0]:%Y-%m}", "sample_end": f"{months[-1]:%Y-%m}",
        "n_months": int(len(months)),
        "growth_of_1_berkshire": growth,
        "growth_of_1_berkshire_1977_2016_annual_letter": growth_1977_2016_annual,
        "growth_of_1_berkshire_1976_2016_annual_letter": growth_1976_2016_annual,
        "growth_of_1_berkshire_1977_1979_annual_letter": growth_1977_1979_annual,
        "growth_of_1_market": float(cumulative_growth(mkt_total).iloc[-1]),
        "berkshire_max_drawdown": dd["max_drawdown"], "drawdown_peak": peak, "drawdown_trough": trough,
        "market_return_same_window": period_return(mkt_total, peak, trough),
        "drawdown_1998_2000_berkshire": dd98_brk,
        "drawdown_1998_2000_market": dd98_mkt,
        "sharpe_ratio_berkshire_over_market": float(rows["Berkshire"]["sharpe"] / rows["Market"]["sharpe"]),
        **combo,
        "corr_class_a_b_returns": ab_corr,
        "paper_growth_of_1": 3685.0, "paper_drawdown": -0.44, "paper_market_same_window": 0.32,
        "paper_optimal_weight": 0.72, "paper_optimal_sharpe": 0.81,
        "berkshire_sources": brk_meta["sources"],
    }
    (RESULTS / "exp1_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    own = rows["Berkshire"]

    # Cross-section of U.S. equity mutual funds (Table 1 Panels A & B, Figure 1)
    fund_roster = load_us_equity_mutual_funds()
    fund_panel, fund_meta = load_us_equity_mutual_fund_returns(config.PRICE_START, config.PAPER_END)
    fund_panel = fund_panel.reindex(factors.index)
    fund_panel = fund_panel.where((fund_panel >= -1) & (fund_panel <= config.MAX_ABS_MONTHLY_FUND_RETURN))
    funds_40y = int((fund_panel.count() >= 12 * max(config.MIN_HISTORY_YEARS_PAPER)).sum())
    fund_panel = fund_panel.reindex(months)
    print(f"mutual funds roster {len(fund_roster)}, loaded {fund_panel.notna().any().sum()} funds, "
          f"failed {fund_meta['failed']}")
    fund_excess = fund_panel.sub(rf.reindex(months), axis=0)
    fund_ratios = cross_section_ratios(fund_excess, mkt, config.MIN_MONTHS_FOR_RATIOS)
    fund_universes = build_universes(fund_panel, months, "mutual funds", config.MIN_HISTORY_YEARS_FUNDS)
    fund_table = []
    for name, cols in fund_universes.items():
        sub = fund_ratios.reindex([c for c in cols if c in fund_ratios.index]).dropna()
        for metric, key in (("Sharpe ratio", "sharpe"), ("Information ratio", "information_ratio")):
            values = pd.concat([sub[key], pd.Series({"BRK": own[key]})])
            fund_table.append({"universe": name, "metric": metric, **universe_summary(values, own[key])})
    t1_funds = pd.DataFrame(fund_table)
    t1_funds.to_csv(RESULTS / "exp1_table1_funds.csv", index=False)
    print(t1_funds.round(3).to_string())

    f_hist_key = ">= 30-year history"
    f_ir = fund_ratios.reindex([c for c in fund_universes[f_hist_key] if c in fund_ratios.index])[
        "information_ratio"
    ].dropna()
    _plot_ir_histogram(
        f_ir, own["information_ratio"],
        f"Fund information ratios: 30-year proxy, {months[0]:%Y-%m} to {months[-1]:%Y-%m}",
        f"U.S. equity mutual funds, {f_hist_key}",
        "Annualized Information ratio (market-adjusted)", "Number of funds",
        RESULTS / "exp1_figure1_mutual_fund_ir_histogram.png",
    )

    # Cross-section of U.S. common stocks (Table 1 Panels A & B, Figure 2)
    universe = load_point_in_time_universe(list(config.UNIVERSE_SNAPSHOT_DATES))
    panel, meta = load_universe_monthly_returns(
        universe, config.PRICE_START, config.PAPER_END, allow_pre2003_backfill=True
    )
    panel = panel.reindex(factors.index)
    panel = panel.drop(columns=[c for c in config.BRK_TICKERS if c in panel.columns])
    panel = panel.where((panel >= -1) & (panel <= config.MAX_ABS_MONTHLY_STOCK_RETURN))
    stocks_40y = int((panel.count() >= 12 * max(config.MIN_HISTORY_YEARS_PAPER)).sum())
    panel = panel.reindex(months)
    print(f"universe rows {len(universe)}, loaded {panel.notna().any().sum()} stocks, failed {len(meta['failed'])}")
    excess = panel.sub(rf.reindex(months), axis=0)
    ratios = cross_section_ratios(excess, mkt, config.MIN_MONTHS_FOR_RATIOS)
    table = []
    universes = build_universes(panel, months, "stocks", config.MIN_HISTORY_YEARS_RUN)
    for name, cols in universes.items():
        sub = ratios.reindex([c for c in cols if c in ratios.index]).dropna()
        for metric, key in (("Sharpe ratio", "sharpe"), ("Information ratio", "information_ratio")):
            values = pd.concat([sub[key], pd.Series({"BRK": own[key]})])
            table.append({"universe": name, "metric": metric, **universe_summary(values, own[key])})
    t1 = pd.DataFrame(table)
    t1.to_csv(RESULTS / "exp1_table1_stocks.csv", index=False)
    print(t1.round(3).to_string())
    coverage = {
        "universe_rows": int(len(universe)),
        "snapshots": universe.groupby("identity_date").size().to_dict(),
        "stocks_with_returns": int(panel.notna().any().sum()),
        "stocks_with_ratios": int(len(ratios)),
        "failed_tickers": int(len(meta["failed"])),
        "stocks_backfilled_pre2003": int(sum("limex_db" in str(v) for v in meta["sources"].values())),
        "mutual_funds_roster": int(len(fund_roster)),
        "mutual_funds_with_returns": int(fund_panel.notna().any().sum()),
        "mutual_funds_with_ratios": int(len(fund_ratios)),
        "funds_with_40_years_in_paper_window": funds_40y,
        "stocks_with_40_years_in_paper_window": stocks_40y,
    }
    (RESULTS / "exp1_universe_coverage.json").write_text(json.dumps(coverage, indent=2))

    s_hist_key = ">= 30-year history"
    s_ir = ratios.reindex([c for c in universes[s_hist_key] if c in ratios.index])[
        "information_ratio"
    ].dropna()
    _plot_ir_histogram(
        s_ir, own["information_ratio"],
        f"Stock information ratios: 30-year proxy, {months[0]:%Y-%m} to {months[-1]:%Y-%m}",
        f"U.S. common stocks, {s_hist_key}",
        "Annualized Information ratio (market-adjusted)", "Number of stocks",
        RESULTS / "exp1_figure2_stock_ir_histogram.png",
    )


if __name__ == "__main__":
    main()
