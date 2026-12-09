# Results — "Buffett's Alpha"

Andrea Frazzini, David Kabiller and Lasse Heje Pedersen, "Buffett's Alpha", *Financial Analysts Journal* (2018).

All numbers below are read from the files in `results/` written by the experiment scripts
(`python -m exp.<name>`). Returns are monthly; averages are 12 x the monthly mean, volatilities
sqrt(12) x the monthly standard deviation, Sharpe ratio = average excess return / volatility,
beta and Information ratio from the OLS regression on the market excess return
(IR = 12 x intercept / (sqrt(12) x residual s.d.)), as in Section 2 and Table 2 of the paper.

**Realized sample.** The paper's return sample is October 1976 – March 2017. Daily bars for
Berkshire Hathaway (and for every other U.S. common stock) from the QuantX Dataloader with
Massive as the source begin on 2003-09-10, so every return-based statistic below covers
**October 2003 – March 2017** (162 months; 161 for the private series). This shorter window,
not a parameter choice, is the main reason most return-based numbers differ from the paper
(see "Deviations from the paper").

**Verdict rule.** "Reproduced": within 10% of the paper's value with the same sign (for values
near zero: within the paper's reported dispersion or rounding) and the paper's qualitative result
holds; "not reproduced": opposite sign, a difference above 50%, or the qualitative result fails;
otherwise "partially reproduced".

## Buffett's Track Record: Sharpe and Information Ratios versus All U.S. Stocks and Mutual Funds (Section 2, Table 1, Figure 1)

Files: `exp1_berkshire_market_stats.csv`, `exp1_summary.json`, `exp1_table1_stocks.csv`,
`exp1_universe_coverage.json`, `exp1_figure1_stock_ir_histogram.png`.
Berkshire's return is the lagged-market-cap value-weighted return of classes A and B (footnote 4).

| Metric | Replication (2003-10 – 2017-03) | Paper (1976-10 – 2017-03) | Verdict |
|---|---|---|---|
| Berkshire average excess return | 9.0% | 18.6% | not reproduced |
| Berkshire volatility | 15.9% | 23.5% | partially reproduced |
| Berkshire Sharpe ratio | 0.56 | 0.79 | partially reproduced |
| Berkshire market beta | 0.51 | 0.69 | partially reproduced |
| Berkshire Information ratio | 0.33 | 0.64 | partially reproduced |
| Market average excess return | 8.6% | 7.5% | partially reproduced |
| Market volatility | 14.5% | 15.3% | reproduced |
| Market Sharpe ratio | 0.59 | 0.49 | partially reproduced |
| Berkshire Sharpe / market Sharpe (paper: 1.6x, Berkshire above market) | 0.95 | 1.6 | not reproduced |
| Growth of $1 | 3.33 | > 3,685 | not reproduced |
| Sharpe-optimal weight on Berkshire (with market) | 44% | 72% | partially reproduced |
| Sharpe ratio of the optimal combination | 0.68 | 0.81 | partially reproduced |
| Treynor–Black check sqrt(SR_m^2 + IR^2) vs. numerical optimum | 0.6776 vs 0.6776 | 0.81 vs 0.81 | reproduced (identity holds) |
| Berkshire Sharpe-ratio percentile among all stocks | 80.0 (rank 1,132 of 5,649) | 93.8 (rank 1,454 of 23,257) | partially reproduced |
| Berkshire IR percentile among all stocks | 78.8 (rank 1,201 of 5,649) | top 7% | partially reproduced |
| Percentile among stocks alive at the start and end of the sample (SR / IR) | 81.2 / 80.1 (2,024 stocks) | — | — |
| Percentile among stocks with >= 10-year history (SR / IR) | 84.3 / 81.9 (2,941 stocks) | — | — |
| Highest SR and IR among stocks with >= 40-year history | not computable (13.5-year window) | Berkshire ranks first (1,111 stocks) | not reproduced |
| Berkshire maximum drawdown | -44.5% (2007-12 to 2009-02; market -48.8% over the same months) | -44% (1998-06 to 2000-02; market +32%) | the paper's episode lies outside the window; see "Not reproduced" |

Cross-section medians / 95th / 99th percentiles / maxima (all stocks with >= 36 monthly returns):
Sharpe ratio 0.31 / 0.90 / 1.34 / 2.24; Information ratio 0.08 / 0.68 / 1.09 / 1.91.
The stock universe is the union of Massive's point-in-time U.S. common-stock (type CS) lists on
15 dates between 2004-06-30 and 2017-03-31 (7,544 securities, including names delisted before
2017; 7,416 with returns, 5,648 with at least 36 months, ranked together with Berkshire).
Each security is requested with the last list date on which it appears as its identity date
(`exp1_universe_coverage.json` counts securities by that date: 4,559 still listed in March 2017).

Over 2003-2017 Berkshire's Sharpe ratio (0.56) is slightly below the market's (0.59), so the
paper's conclusion that Berkshire's Sharpe ratio is far above the market's rests on the pre-2003
part of the sample, which is not covered here. Within the window the return construction is
verified by Table 2's last sub-period (see the decomposition section): Berkshire's 2016-2017
average excess return is 19.3%, equal to the paper's 19.3%.

## Estimating Buffett's Leverage from Berkshire Hathaway's Balance Sheet (Section 3, Table 2)

Files: `exp2_leverage.json`, `exp2_leverage.png`. Book values are from Berkshire's 10-K
balance sheets (fiscal years 1989-2016), held constant between fiscal year-ends; market equity is
price x class-A-equivalent shares.

| Metric | Replication (2003-09 – 2017-03) | Paper | Verdict |
|---|---|---|---|
| Average leverage L = (TA^MV - Cash)/Equity^MV | 1.67 (range 1.38–2.09) | 1.71 | reproduced |
| Alternative (Equity^MV + Debt + Float)/Equity^MV | 1.51 | about 1.4 | reproduced |
| Volatility ratio Berkshire / 13F portfolio | 15.9% / 13.8% = 1.15 | 23.5% / 16.2% = 1.45 | partially reproduced |
| 1.7 x market average excess return | 14.4% | 12.7% | partially reproduced |
| Levered market below Berkshire's average excess return | no: 14.4% vs 9.0% | yes: 12.7% vs 18.6% | not reproduced |

## The Cost of Buffett's Leverage: Berkshire's Insurance Float (Section 3, Table 3)

Files: `exp3_table3.csv`, `exp3_summary.json`. Float is taken from the statements "float was
approximately $X" in the insurance discussion of the 10-Ks; the annual cost of float is
-(pre-tax underwriting gain) / average of the start- and end-of-year float, the definition
Berkshire's 10-Ks use. Years with float and underwriting data: 1991-2017 (27 years).
Benchmark rates are calendar-year averages in percent.

| Period | Years | Fraction negative (ours / paper) | Average cost % (ours / paper) | Verdict |
|---|---|---|---|---|
| 1967-1990 | 0 | — / see paper | — | not reproduced (no source documents) |
| 1991-1995 | 5 | 0.60 / — | 1.07 / — | — |
| 1996-2000 | 5 | 0.60 / — | -0.11 / — | — |
| 2001-2005 | 5 | 0.60 / — | 1.27 / — | — |
| 2006-2010 | 5 | 1.00 / 1.00 | -4.83 / -4.73 | reproduced |
| 2011-2015 | 5 | 1.00 / 1.00 | -2.44 / -2.37 | reproduced |
| 2016-2017 | 2 | 0.50 / 0.50 | 0.39 / 0.23 | not reproduced (cost differs by 0.16 pp, i.e. > 50%) |
| Full sample (ours 1991-2017, paper 1967-2017) | 27 | 0.74 / 0.63 | -0.90 / 1.72 | partially (fraction) / not reproduced (average, opposite sign) |

| Full-sample spread of float cost over | Replication (1991-2017) | Paper (1967-2017) | Verdict |
|---|---|---|---|
| T-bill (3-month constant-maturity yield) | -3.55 pp | -2.97 pp | partially reproduced |
| Fed funds | -3.68 pp | -3.61 pp | reproduced |
| 1-month LIBOR | not computed | -3.42 pp | not reproduced |
| 6-month LIBOR | not computed | -3.64 pp | not reproduced |
| 10-year Treasury | -5.41 pp | -4.71 pp | partially reproduced |
| Float / total liabilities (average 1992-2016) | 35.0% | 35% (36% in the introduction) | reproduced |
| Deferred income tax liabilities, 2011 | $37.8 bn (total deferred tax liability line) | $28 bn | partially reproduced |

The paper's full-sample average cost (1.72%) includes the high-cost early 1980s (10.95% in
1981-1985) that lie before the first 10-K available; over the overlapping 2006-2017 sub-periods
the cost of float matches the paper within 0.1 pp except for the two-year 2016-2017 block.

## Decomposing Berkshire's Returns: Public Stocks (13F) versus Private Companies (Section 4, Appendix A, Table 2)

Files: `exp4_table2_decomposition.csv`, `exp4_summary.json`, `exp4_private_weight.png`.
The public portfolio holds Berkshire's 13F common-stock positions (quarterly refresh, monthly
rebalancing to constant weights); private returns follow the residual formula of Appendix A.

| Metric | Replication | Paper | Verdict |
|---|---|---|---|
| Public: beta | 0.82 | 0.77 | reproduced |
| Public: average excess return | 7.8% | 12.0% | partially reproduced |
| Public: volatility | 13.8% | 16.2% | partially reproduced |
| Public: idiosyncratic volatility | 7.0% | 11.2% | partially reproduced |
| Public: Sharpe ratio | 0.56 | 0.74 | partially reproduced |
| Public: Information ratio | 0.10 | 0.51 | not reproduced |
| Private: beta | 0.17 | 0.29 | partially reproduced |
| Private: average excess return | 4.7% | 9.3% | partially reproduced |
| Private: volatility | 10.5% | 20.6% | partially reproduced |
| Private: idiosyncratic volatility | 10.3% | 20.1% | partially reproduced |
| Private: Sharpe ratio | 0.45 | 0.45 | reproduced |
| Private: Information ratio | 0.33 | 0.35 | reproduced |
| Public Sharpe above private Sharpe | yes (0.56 > 0.45) | yes (0.74 > 0.45) | reproduced |
| Both components' Sharpe above the market's | no (market 0.59) | yes (market 0.49) | not reproduced |
| Average private weight w | 0.81 | 0.65 (1980-2017) | partially reproduced |
| Private weight at the end of the sample (2017-03) | 0.79 | more than 0.78 | reproduced |
| Average (Private + Public)/Equity^MV | 1.67 | 1.71 | reproduced |
| Decomposition identity, max abs error | 5.6e-17 | identity | reproduced |
| 2016-2017 average excess return: Berkshire / public / private | 19.3% / 13.7% / 11.2% | 19.3% / 13.6% / 11.1% | reproduced |

Average 13F coverage of the mapped holdings: 99.4% of the reported value (minimum 83.5%),
37.9 stocks per month on average. Within the window the private share is already above 78%,
so the paper's rise from below 20% in the early 1980s is not observable.

## Buffett's Alpha and Investment Style: Factor Regressions with BAB and QMJ (Section 5, Table 4)

File: `exp5_table4_factor_regressions.csv` (plain OLS t-statistics; AQR factor data).
Observations: 162 / 162 / 161 (paper 486 / 444 / 399).

| Series, specification | Alpha (t), ours | Alpha (t), paper | Verdict |
|---|---|---|---|
| Berkshire, MKT | 4.6% (1.18) | 13.4% (4.01) | not reproduced |
| Berkshire, + SMB HML UMD | 5.1% (1.31) | 11.0% (3.30) | not reproduced |
| Berkshire, + BAB | 5.7% (1.41) | 8.5% (2.55) | partially reproduced |
| Berkshire, + QMJ | 3.6% (0.83) | 5.4% (1.55) | partially reproduced (insignificant in both) |
| Public, MKT | 0.7% (0.36) | 5.8% (3.09) | not reproduced |
| Public, + SMB HML UMD | 1.2% (0.71) | 4.5% (2.46) | not reproduced |
| Public, + BAB | 1.8% (1.07) | 3.0% (1.62) | partially reproduced |
| Public, + QMJ | 0.2% (0.12) | 0.3% (0.16) | reproduced (difference far below the paper's standard error of about 1.9 pp) |
| Private, MKT | 3.3% (1.18) | 7.0% (1.98) | not reproduced |
| Private, + SMB HML UMD | 3.5% (1.23) | 4.9% (1.40) | partially reproduced |
| Private, + BAB | 3.8% (1.27) | 3.9% (1.10) | reproduced |
| Private, + QMJ | 2.5% (0.80) | 3.5% (0.91) | partially reproduced (insignificant in both) |

Loadings in the full specification (ours / paper):

| Loading | Berkshire | Public | Private |
|---|---|---|---|
| MKT | 0.57 / 0.95 (partially) | 0.89 / 0.95 (reproduced) | 0.21 / 0.42 (not) |
| SMB | -0.09 / -0.13 (partially) | -0.31 / -0.05 (not) | 0.03 / -0.23 (not) |
| HML | 0.29 / 0.40 (partially) | 0.31 / 0.25 (partially) | 0.13 / 0.22 (partially) |
| UMD | -0.11 / -0.05 (not) | -0.13 / -0.09 (partially) | -0.05 / insignificant (insignificant in both) |
| BAB | -0.07 / 0.27 (not, sign) | -0.08 / 0.15 (not, sign) | -0.02 / 0.14 (not, sign) |
| QMJ | 0.30 / 0.47 (partially) | 0.23 / 0.37 (partially) | 0.18 / 0.07 (not) |
| Adjusted R^2 | 0.22 / 0.29 (partially) | 0.81 / 0.61 (partially) | 0.03 / 0.05–0.08 (not) |

Market betas in the one-factor specification: 0.51 / 0.82 / 0.17 against the paper's
0.69 / 0.77 / 0.30 (partially / reproduced / partially). The paper's qualitative conclusion that
the alpha of every series is statistically insignificant once BAB and QMJ are added holds, but
here the alphas are already insignificant in the market model, and the BAB loading is negative,
so the 2003-2017 window does not show the paper's low-risk tilt; the value (HML), quality (QMJ)
and large-cap (negative SMB) tilts carry the paper's signs for Berkshire and the public portfolio.

## A Systematic Buffett Strategy: In-Sample Mimicking Portfolios (Section 6, Tables 2 and 5, Figure 3)

Files: `exp6_table2_style_in_sample.csv`, `exp6_table5_two_way.csv`, `exp6_paper_loading_check.csv`,
`exp6_figure3_berkshire.png`, `exp6_figure3_public.png`, `exp6_figure3_private.png`.
Active loadings are from the full specification (MKT, SMB, HML, UMD, BAB, QMJ) of the regression
of r - r^f - beta^Buffett x MKT; the active return is rescaled to the series' idiosyncratic volatility.

| Long-short Buffett-style portfolio | Replication | Paper | Verdict |
|---|---|---|---|
| Berkshire-based: average excess return | 9.2% | 28.5% | not reproduced |
| Berkshire-based: Sharpe / IR | 0.58 / 0.34 | 1.21 / 1.11 | not reproduced |
| Berkshire-based: leverage sigma_I / sigma_rA | 4.72 | 5.09 | reproduced |
| Public-based: average excess return | 8.0% | 19.0% | not reproduced |
| Public-based: Sharpe / IR | 0.58 / 0.13 | 1.17 / 1.13 | not reproduced |
| Public-based: leverage | 1.82 | 2.99 | partially reproduced |
| Private-based: average excess return | 8.1% | 18.1% | not reproduced |
| Private-based: Sharpe / IR | 0.76 / 0.65 | 0.88 / 0.78 | partially reproduced |
| Private-based: leverage | 8.09 | 4.14 | not reproduced |
| Beta, total and idiosyncratic volatility | equal to the actual series by construction | equal by construction | reproduced |

Check of the construction with the paper's own loadings (Table 4, last column of each series)
applied to the AQR factors over 1976-2017 (`exp6_paper_loading_check.csv`):

| Style portfolio Sharpe ratio, paper loadings | Replication 1976-2017 | Same loadings, 2003-2017 | Paper | Verdict |
|---|---|---|---|---|
| Berkshire-based | 1.29 | 1.32 | 1.21 | reproduced |
| Public-based | 1.13 | 1.12 | 1.17 | reproduced |
| Private-based | 0.76 | 0.83 | 0.88 | partially reproduced |

Table 5 (ours / paper):

| Metric | Berkshire | Public | Private |
|---|---|---|---|
| Correlation actual vs. style | 0.38 / 0.48 (partially) | 0.88 / 0.73 (partially) | 0.17 / 0.26 (partially) |
| Alpha of actual on style + MKT (t) | 3.6% (0.93) / 5.4% (1.64) (partially; insignificant in both) | 0.2% (0.13) / 0.3% (0.17) (reproduced) | 2.5% (0.87) / 3.5% (0.98) (partially; insignificant in both) |
| Alpha of style on actual + MKT (t) | 3.9% (1.01) / 18.7% (5.85) (not) | 0.5% (0.31) / 10.2% (5.99) (not) | 6.2% (2.19) / 14.2% (4.10) (not) |

The match of the style portfolio is closest for the public portfolio, as in the paper. The
style portfolios do not dominate the actual series over 2003-2017 because the loadings estimated
on this window have a negative BAB tilt; with the paper's loadings the same construction gives
Sharpe ratios within 10% of Table 2 for Berkshire and the public portfolio (table above).

## Implementable (Out-of-Sample) Systematic Buffett-Style Strategies (Appendix C, Table C1)

File: `exp7_tableC1_style_out_of_sample.csv`. Expanding window, at least 60 months; first
out-of-sample month 2008-10 (2008-11 for private), against 1981 / 1985 / 1989 in the paper.

| Metric | Berkshire-based (ours / paper) | Public-based | Private-based |
|---|---|---|---|
| Average excess return | -0.7% / 39.9% (not) | 8.2% / 19.3% (not) | -4.7% / 20.8% (not) |
| Volatility | 19.5% / 29.6% (partially) | 17.5% / 18.4% (reproduced) | 12.2% / 27.5% (not) |
| Sharpe ratio | -0.03 / 1.35 (not) | 0.47 / 1.05 (not) | -0.39 / 0.75 (not) |
| Information ratio | -0.40 / 1.24 (not) | -0.29 / 0.90 (not) | -0.52 / 0.68 (not) |
| Beta | 0.56 / 0.64 (partially) | 0.94 / 0.68 (partially) | 0.11 / 0.29 (not) |
| Average leverage | 5.31 / 6.93 (partially) | 1.64 / 3.84 (not) | 11.72 / 6.03 (not) |

In-sample style Sharpe over the same months: 0.55 / 0.62 / 0.72; actual series: 0.53 / 0.62 / 0.45.
The paper's finding that the implementable portfolios perform like the in-sample ones is not
reproduced: with expanding estimation windows of 60 to 161 months the real-time loadings are unstable, and the
first real-time portfolio is formed in September 2008.

## Deviations from the paper

- **Data sources.** The paper uses CRSP (stocks, Berkshire, value-weighted market), the CRSP
  Mutual Fund Database, Compustat, Thomson 13F holdings and hand-collected annual-report data.
  Here: stock prices from the QuantX Dataloader (source Massive, dividend-adjusted daily closes,
  month-end to month-end returns; every loaded series has `data_source` = massive, no series came
  from another source); the U.S. common-stock universe from Massive reference data (type CS,
  point-in-time lists, delisted names included) instead of CRSP share codes 10/11; the market,
  SMB, HML, UMD, BAB, QMJ and the one-month T-bill rate from AQR's published data sets (the
  market factor is AQR's U.S. value-weighted market excess return instead of the CRSP
  value-weighted index); Berkshire's 13F holdings from SEC EDGAR filings (through 2013Q1) and
  Massive's 13F endpoint (later quarters), mapped from CUSIP to tickers; book total assets,
  equity, cash, debt and liabilities from Berkshire's 10-K balance sheets on EDGAR instead of
  Compustat; float and underwriting results from the 10-Ks; benchmark rates from Massive (Fed
  funds, 3-month and 10-year constant-maturity Treasury yields).
- **Sample period.** Massive daily bars start on 2003-09-10, so all return-based results cover
  2003-10 – 2017-03 instead of 1976-10 – 2017-03 (162 instead of 486 Berkshire months; the 13F
  portfolio 162 instead of 444 months; private holdings 161 instead of 399). The private series
  starts in 2003-11 and no initial months are dropped, because the paper's reason for dropping
  1980-1983 (a small private share and noisy imputed returns) does not apply when private
  holdings are already about 85% of assets (largest absolute monthly private return 10.6%).
  Float data cover 1991-2017 (first 10-K on EDGAR is for fiscal 1993; it reports float from 1990);
  balance-sheet data cover fiscal 1989-2016.
- **Cause of the return gaps (identified).** (i) Within the overlapping months the return
  construction reproduces the paper: 2016-2017 average excess returns of Berkshire, the public
  and the private portfolio are 19.3% / 13.7% / 11.2% against the paper's 19.3% / 13.6% / 11.1%.
  (ii) Applying the paper's Table 4 loadings to the AQR factors over 1976-2017 gives style
  Sharpe ratios of 1.29 / 1.13 / 0.76 against the paper's 1.21 / 1.17 / 0.88, so the factor data
  and the style construction are not the cause. (iii) The same paper loadings over 2003-2017 give
  1.32 / 1.12 / 0.83, so the factor premia of the window are not the cause either; the gap of the
  style portfolios comes from the loadings estimated on the 2003-2017 Buffett series (negative
  BAB tilt), i.e. from the shorter sample of Berkshire's returns.
- **Table 1 universe and filters.** The 30- and 40-year minimum-history filters and the
  "alive in 1976" subsets cannot be formed in a 13.5-year window; the 10-year filter and the
  "alive at the start and end of the sample" subset are reported. A stock enters the cross-section
  with at least 36 monthly returns (the paper does not specify a minimum). 59 tickers of the
  point-in-time lists returned no bars from the Dataloader (1% of the universe; they cannot move
  Berkshire's percentile by more than about one point).
- **Figure 1** shows stocks with at least a 10-year history (the paper: at least 40 years).
- **Leverage.** Annual book values are held constant until the next fiscal year-end (the paper
  does not specify the monthly interpolation). Cash is the sum of all "cash and cash equivalents"
  lines of the consolidated balance sheet; the 1985 and 1987 corrections fall outside the data.
  Debt is the sum of the "notes payable and other borrowings" lines (the paper does not define
  Debt). The volatility cross-check uses the replicated 13F portfolio.
- **Float cost.** Cost of float = -(pre-tax underwriting gain) / average float (the paper
  hand-collects Buffett's statements without giving a formula). Years before 1991 are missing.
  The T-bill benchmark is the 3-month constant-maturity Treasury yield (the paper does not specify
  the maturity). Sub-period "1995-2000" of Table 3 is read as 1996-2000. Averages are
  equal-weighted across years.
- **Deferred taxes 2011.** The 10-K line "income taxes, principally deferred" ($37.8 bn) is used;
  the paper's $28 bn refers to the part from accelerated depreciation, which is not separately
  extracted.
- **t-statistics** are plain OLS (the paper does not specify the standard-error method).
- **Style portfolio specification.** The active tilt uses all six factors including QMJ, as in
  the regression of Section 6 (the text also refers to column 3 of Table 4).
- **Out-of-sample window** is expanding from the first month of each series with a 60-month
  minimum (Appendix C gives only the minimum).

## Not reproduced

- **Mutual-fund comparisons (Table 1 Panel B, Figure 2).** They require the CRSP survivor-bias-free
  mutual fund database with the Kacperczyk, Sialm and Zheng (2008) screens; open-end mutual funds
  are not in the Massive reference data (a lookup of an open-end fund such as VFINX returns no
  security), so the fund universe cannot be built.
- **Results that need pre-2003 Berkshire prices**: growth of $1 from October 1976, the
  1998-06 – 2000-02 drawdown (-44% vs. market +32%), the 30- and 40-year history panels of Table 1,
  the 1976-2000 sub-period returns of Table 2 and Table C1, and the rise of the private share from
  below 20% in the early 1980s. Daily bars for Berkshire and other stocks from the data source
  begin in September 2003.
- **Table 3 for 1967-1990 and the LIBOR spreads.** Berkshire's annual reports before fiscal 1993
  are not on EDGAR, and no 1-month or 6-month LIBOR series is available from the data sources used.
- **Long-only top-50 Buffett-style portfolios (Table 2, Table C1).** They need security-level
  portfolio weights for each factor, including the Frazzini-Pedersen shrunk betas and the
  Asness-Frazzini-Pedersen quality composite built from a full Compustat panel; the paper does
  not specify how the weights are combined, and no point-in-time fundamental panel for the
  whole U.S. cross-section is available from the data sources used.
