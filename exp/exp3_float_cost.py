"""Experiment 3: the cost of Buffett's leverage, Berkshire's insurance float (Section 3, Table 3).

Run: python -m exp.exp3_float_cost
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from data.data_loader import load_annual_rates, load_balance_sheet_history, load_float_history
from src import config
from src.float_cost import annual_cost_of_float, table3

RESULTS = Path(__file__).resolve().parents[1] / "results"

PAPER_TABLE3_FULL = {"frac_negative": 0.63, "avg_cost_pct": 1.72, "spread_tbill": -2.97,
                     "spread_fed_funds": -3.61, "spread_libor_1m": -3.42,
                     "spread_libor_6m": -3.64, "spread_treasury_10y": -4.71}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    fh = load_float_history()
    cost = annual_cost_of_float(fh)
    first, last = config.FLOAT_FULL_SAMPLE
    rates = load_annual_rates(first, last)
    rates = rates.rename(columns={"libor_1m": "proxy_1m", "libor_6m": "proxy_6m"})
    rates = rates.reindex(columns=["tbill", "fed_funds", "proxy_1m", "proxy_6m", "treasury_10y"])
    t3 = table3(cost, rates, config.FLOAT_SUBPERIODS, config.FLOAT_FULL_SAMPLE)
    t3.to_csv(RESULTS / "exp3_table3.csv")
    print(t3.round(2).to_string())

    bs = load_balance_sheet_history().set_index("fiscal_year")
    share = (fh.set_index("year")["float_musd"] / bs["total_liabilities_musd"]).dropna()
    full = t3.loc[f"{first}-{last}"]
    out = {
        "years_with_cost": [int(cost.index.min()), int(cost.index.max())],
        "n_years": int(full["n_years"]),
        "frac_negative": float(full["frac_negative"]), "avg_cost_pct": float(full["avg_cost_pct"]),
        **{k: float(v) if math.isfinite(v) else None for k, v in full.items() if k.startswith("spread_")},
        "benchmark_years": rates.reindex(cost.index).count().to_dict(),
        "float_share_of_liabilities_avg": float(share.mean()),
        "float_share_years": [int(share.index.min()), int(share.index.max())],
        "deferred_taxes_2011_musd": float(bs.loc[2011, "deferred_taxes_musd"]),
        "deferred_taxes_2011_ppe_musd": float(bs.loc[2011, "deferred_taxes_ppe_musd"]),
        "paper_full_sample": PAPER_TABLE3_FULL, "paper_float_share": 0.35,
        "paper_deferred_taxes_2011_musd": 28000.0,
    }
    (RESULTS / "exp3_summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
