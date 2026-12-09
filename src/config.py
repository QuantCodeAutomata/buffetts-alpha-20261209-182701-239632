"""Experiment parameters for the replication of "Buffett's Alpha" (Frazzini, Kabiller and Pedersen).

All parameters are module-level constants. Each comment gives the meaning, the unit and
the source (paper section/table, or "not specified in the paper").
"""

# ---------------------------------------------------------------------------
# Common sample and data
# ---------------------------------------------------------------------------
PAPER_START = "1976-10-31"  # first month of Berkshire's return sample (month-end); Section 2, Table 1
PAPER_END = "2017-03-31"  # last month of every sample (month-end); Tables 1, 2, 4
PRICE_START = "2003-09-01"  # first daily bar requested from the Dataloader (Massive daily bars begin 2003-09-10); data availability
PRICE_IDENTITY_DATE = "2017-03-31"  # Dataloader identity_date for Berkshire and live names = sample end; Section 2
BRK_TICKERS = ("BRK.A", "BRK.B")  # Berkshire share classes A and B; Section 2, footnote 4
BRK_B_PER_A_BEFORE_2010 = 30.0  # class B shares per class A share before the January 2010 split; Berkshire 10-K
BRK_B_PER_A_AFTER_2010 = 1500.0  # class B shares per class A share after the 50-for-1 B split of January 2010; Berkshire 10-K
BRK_B_SPLIT_DATE = "2010-01-21"  # effective date of the class B 50-for-1 split; Berkshire 10-K
MONTHS_PER_YEAR = 12  # annualization: mean x 12, volatility x sqrt(12); Section 2 (Table 1 notes)

# ---------------------------------------------------------------------------
# Experiment 1: track record versus all U.S. stocks (Table 1, Figures 1-2)
# ---------------------------------------------------------------------------
UNIVERSE_SNAPSHOT_DATES = (  # point-in-time U.S. common-stock lists (Massive type CS); paper uses CRSP shrcd 10/11
    "2004-06-30", "2004-12-31", "2005-12-30", "2006-12-29", "2007-12-31", "2008-12-31",
    "2009-12-31", "2010-12-31", "2011-12-30", "2012-12-31", "2013-12-31", "2014-12-31",
    "2015-12-31", "2016-12-30", "2017-03-31",
)
MIN_HISTORY_YEARS_PAPER = (10, 30, 40)  # minimum-history filters of Table 1 (years)
MIN_HISTORY_YEARS_RUN = (10,)  # filters that fit inside the realized 2003-2017 price window
MIN_MONTHS_FOR_RATIOS = 36  # minimum monthly observations for a stock's Sharpe/Information ratio; not specified in the paper
DRAWDOWN_EPISODE = ("1998-06-30", "2000-02-29")  # Berkshire -44% vs market +32%; Section 2
OPTIMAL_WEIGHT_GRID = 2001  # grid points on w in [0, 1] for the Berkshire/market Sharpe maximization; Section 2

# ---------------------------------------------------------------------------
# Experiment 2: leverage (Section 3, Table 2)
# ---------------------------------------------------------------------------
PAPER_LEVERAGE = 1.71  # average L_t = (TA^MV - Cash^MV) / Equity^MV, 1976-2017; Table 2
PAPER_ALT_LEVERAGE = 1.4  # (Equity^MV + Debt + Float) / Equity^MV; Section 3
PAPER_MARKET_EXCESS = 0.075  # market average excess return, 1976-2017; Section 3

# ---------------------------------------------------------------------------
# Experiment 3: cost of float (Table 3)
# ---------------------------------------------------------------------------
FLOAT_SUBPERIODS = (  # sub-periods of Table 3 (first year, last year); "1995-2000" read as 1996-2000
    (1967, 1970), (1971, 1975), (1976, 1980), (1981, 1985), (1986, 1990), (1991, 1995),
    (1996, 2000), (2001, 2005), (2006, 2010), (2011, 2015), (2016, 2017),
)
FLOAT_FULL_SAMPLE = (1967, 2017)  # full sample of Table 3 (years)
FLOAT_FIRST_10K_YEAR = 1993  # first fiscal year whose 10-K is on EDGAR; data availability
FLOAT_LAST_YEAR = 2017  # last fiscal year of Table 3

# ---------------------------------------------------------------------------
# Experiment 4: public / private decomposition (Section 4, Appendix A, Table 2)
# ---------------------------------------------------------------------------
PUBLIC_START_PAPER = "1980-04-30"  # first month of the 13F portfolio return; Table 4
PRIVATE_START_PAPER = "1984-01-31"  # first month of private returns used (noisy early years dropped); Appendix A, Table 2
SUBPERIODS_5Y = (  # five-year sub-periods of Table 2 (first year, last year)
    (1976, 1980), (1981, 1985), (1986, 1990), (1991, 1995), (1996, 2000),
    (2001, 2005), (2006, 2010), (2011, 2015), (2016, 2017),
)

# ---------------------------------------------------------------------------
# Experiments 5-7: factor regressions and Buffett-style portfolios
# ---------------------------------------------------------------------------
FACTOR_SPECS = (  # nested regressions of Table 4
    ("MKT",),
    ("MKT", "SMB", "HML", "UMD"),
    ("MKT", "SMB", "HML", "UMD", "BAB"),
    ("MKT", "SMB", "HML", "UMD", "BAB", "QMJ"),
)
STYLE_FACTORS = ("MKT", "SMB", "HML", "UMD", "BAB", "QMJ")  # active-tilt factors; Section 6
OOS_MIN_MONTHS = 60  # minimum observations before real-time estimates; Appendix C
OOS_WINDOW = "expanding"  # "data up to month t"; window type not specified beyond the 60-month minimum (Appendix C)
SIGNIFICANCE_T = 1.96  # two-sided 5% critical value for t-statistics; Section 5
PRIVATE_SKIP_MONTHS = 0  # months of imputed private returns dropped at the start of the decomposition; the paper drops 1980-1983 because the private share was then small and the imputed returns noisy (Appendix A); the realized decomposition starts when private holdings already dominate
