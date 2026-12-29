"""Experiment 2: Buffett's leverage from Berkshire's balance sheet (Section 3, Table 2).

Run: python -m exp.exp2_leverage
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.pipeline import build_dataset, series_excess

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    ds = build_dataset()
    dec = ds["decomposition"]
    ex = series_excess(ds)
    mkt = ds["factors"]["MKT"]
    lev = dec["leverage"].dropna()
    alt = dec["alt_leverage"].dropna()
    brk, pub = ex["berkshire"], ex["public"]
    common = brk.index.intersection(pub.index)
    vol_brk = float(brk.reindex(common).std(ddof=1) * np.sqrt(config.MONTHS_PER_YEAR))
    vol_pub = float(pub.reindex(common).std(ddof=1) * np.sqrt(config.MONTHS_PER_YEAR))
    mkt_avg = float(mkt.reindex(brk.index).mean() * config.MONTHS_PER_YEAR)
    brk_avg = float(brk.mean() * config.MONTHS_PER_YEAR)
    out = {
        "sample_start": f"{lev.index[0]:%Y-%m}", "sample_end": f"{lev.index[-1]:%Y-%m}",
        "n_months": int(len(lev)),
        "avg_leverage": float(lev.mean()), "min_leverage": float(lev.min()), "max_leverage": float(lev.max()),
        "avg_leverage_pp": float(dec["leverage_pp"].dropna().mean()),
        "avg_alt_leverage": float(alt.mean()),
        "vol_berkshire": vol_brk, "vol_public_portfolio": vol_pub, "vol_ratio": vol_brk / vol_pub,
        "market_avg_excess": mkt_avg, "berkshire_avg_excess": brk_avg,
        "levered_market_excess": float(lev.mean() * mkt_avg),
        "paper_avg_leverage": config.PAPER_LEVERAGE, "paper_alt_leverage": config.PAPER_ALT_LEVERAGE,
        "paper_vol_ratio": 0.235 / 0.162, "paper_levered_market_excess": 0.127,
        "paper_berkshire_avg_excess": 0.186,
    }
    (RESULTS / "exp2_leverage.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(lev.index, lev.values, label="L = (TA$^{MV}$ - Cash) / Equity$^{MV}$")
    ax.plot(alt.index, alt.values, label="(Equity$^{MV}$ + Debt + Float) / Equity$^{MV}$")
    ax.axhline(config.PAPER_LEVERAGE, color="grey", ls="--", label="Paper average 1976-2017 (1.71)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Leverage (x)")
    ax.set_title("Berkshire Hathaway leverage from the market-value balance sheet")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exp2_leverage.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
