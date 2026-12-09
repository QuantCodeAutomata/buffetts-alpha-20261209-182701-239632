"""Experiment 5: Buffett's alpha and investment style, factor regressions (Section 5, Table 4).

Run: python -m exp.exp5_factor_regressions
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import config
from src.performance import factor_regression
from src.pipeline import build_dataset, series_excess

RESULTS = Path(__file__).resolve().parents[1] / "results"

PAPER_ALPHA = {  # annualized alpha (t-stat) per specification; Table 4
    "berkshire": ((0.134, 4.01), (0.110, 3.30), (0.085, 2.55), (0.054, 1.55)),
    "public": ((0.058, 3.09), (0.045, 2.46), (0.030, 1.62), (0.003, 0.16)),
    "private": ((0.070, 1.98), (0.049, 1.40), (0.039, 1.10), (0.035, 0.91)),
}


def table4(series: dict[str, pd.Series], factors: pd.DataFrame) -> pd.DataFrame:
    """One row per (series, specification) with alpha, loadings, t-statistics and adj. R2."""
    rows = []
    for name, ex in series.items():
        for k, spec in enumerate(config.FACTOR_SPECS, start=1):
            res = factor_regression(ex, factors, spec)
            rows.append({"series": name, "spec": k, "factors": "+".join(spec),
                         "start": f"{ex.index[0]:%Y-%m}", "end": f"{ex.index[-1]:%Y-%m}", **res,
                         "alpha_significant": abs(res["t_alpha"]) > config.SIGNIFICANCE_T,
                         "paper_alpha": PAPER_ALPHA[name][k - 1][0],
                         "paper_t_alpha": PAPER_ALPHA[name][k - 1][1]})
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    ds = build_dataset()
    t4 = table4(series_excess(ds), ds["factors"])
    t4.to_csv(RESULTS / "exp5_table4_factor_regressions.csv", index=False)
    cols = ["series", "spec", "n_obs", "alpha", "t_alpha", "paper_alpha", "paper_t_alpha",
            "beta_MKT", "beta_SMB", "beta_HML", "beta_UMD", "beta_BAB", "beta_QMJ", "adj_r2"]
    print(t4[cols].round(3).to_string())


if __name__ == "__main__":
    main()
