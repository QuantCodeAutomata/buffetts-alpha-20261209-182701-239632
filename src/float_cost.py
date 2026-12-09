"""Cost of Berkshire's insurance float (Section 3, Table 3), custom implementation.

The annual cost of float is the pre-tax underwriting loss divided by the average float of the
year (an underwriting profit is a negative cost), the definition Buffett uses in the annual
reports. Table 3 reports the fraction of years with a negative cost, the average cost and the
average spread of the cost over benchmark rates by sub-period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def annual_cost_of_float(float_history: pd.DataFrame) -> pd.DataFrame:
    """Cost of float in percent per year from year-end float and pre-tax underwriting results.

    float_history: columns year, float_musd, underwriting_gain_musd.
    Returns index year with columns avg_float_musd (mean of the start- and end-of-year float),
    cost_pct (= -100 x underwriting gain / average float) and negative (bool).
    """
    fh = float_history.set_index("year").sort_index()
    avg_float = (fh["float_musd"] + fh["float_musd"].shift(1)) / 2.0
    cost = -100.0 * fh["underwriting_gain_musd"] / avg_float
    out = pd.DataFrame({"avg_float_musd": avg_float, "cost_pct": cost}).dropna()
    out["negative"] = out["cost_pct"] < 0
    return out


def table3(cost: pd.DataFrame, rates: pd.DataFrame,
           subperiods: tuple[tuple[int, int], ...],
           full_sample: tuple[int, int]) -> pd.DataFrame:
    """Sub-period statistics of Table 3 (equal-weighted across years).

    cost: output of :func:`annual_cost_of_float`; rates: year-indexed benchmark rates in percent.
    Rows: one per sub-period plus the full sample; columns n_years, frac_negative, avg_cost_pct
    and spread_<rate> = average of (cost - rate) over the years where both are observed.
    """
    rows = []
    for first, last in tuple(subperiods) + (tuple(full_sample),):
        c = cost[(cost.index >= first) & (cost.index <= last)]
        row = {"period": f"{first}-{last}", "n_years": int(len(c)),
               "frac_negative": float(c["negative"].mean()) if len(c) else np.nan,
               "avg_cost_pct": float(c["cost_pct"].mean()) if len(c) else np.nan}
        for name in rates.columns:
            spread = (c["cost_pct"] - rates[name].reindex(c.index)).dropna()
            row[f"spread_{name}"] = float(spread.mean()) if len(spread) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("period")
