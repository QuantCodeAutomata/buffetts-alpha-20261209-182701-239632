# Buffett’s Alpha: what we could reproduce

Andrea Frazzini, David Kabiller and Lasse Heje Pedersen,
[“Buffett’s Alpha,” *Financial Analysts Journal* 74(4), 35–55 (2018)](https://doi.org/10.2469/faj.v74.n4.3).

**Berkshire beat the market per unit of risk, and much of that advantage was associated
with its investment style.** In our data, a market-only model leaves 11.52% a year of
Berkshire’s return unexplained. Accounting for size, value, momentum, low market
sensitivity and quality reduces that estimate to 2.96%. The authors found a similar
decline, from 13.4% to 5.4%. Neither six-factor estimate is statistically distinguishable
from zero. That is not evidence that investment skill was absent.

The closest numerical checks are the cost of insurance float and Berkshire’s loss
during the dot-com boom. Two important limits remain: **we cannot test the paper’s
40-year ranking**, and **the long–short strategy based on estimated private holdings
loses money in our expanding-window test**, contrary to the paper.

## How to read the comparisons

All monthly samples end in March 2017. Comparisons of Berkshire with the market use
the same months unless noted. The paper used CRSP, Compustat and a longer holdings
history. Our [data sources](../README.md#data-sources) include local Limex market
database extracts, Massive, Berkshire reports, SEC filings, Kenneth French and AQR.

| Series | Paper: first month (observations) | Replication: first month (observations) |
|---|---:|---:|
| Market and factors | Oct 1976 (486) | Oct 1976 (486) |
| Berkshire stock | Oct 1976 (486) | Apr 1980 (444) |
| Public stocks | Apr 1980 (444) | Jan 1990 (327) |
| Private holdings, inferred | Jan 1984 (399) | Jan 1990 (327) |

“Excess return” means return above the one-month U.S. Treasury bill rate. We report
12 times the monthly arithmetic mean, not compound annual growth. Volatility is the
monthly sample standard deviation times √12. The Sharpe ratio divides average excess
return by volatility. The information ratio divides market-adjusted alpha by residual
volatility. Dollar growth and peak-to-trough losses use compounded **total** returns.

### Sample-window and data-source differences

Where our sample overlaps the paper’s clean data windows, the series and formulas match
tightly:

- **Berkshire sub-periods (`1986–2017`):** Every five-year annualized excess return matches
  Table 2 within **0.00–0.06 pp** (and within 0.39 pp in `1981–1985`). On the full 486-month
  window, the market matches the paper to two decimals (`7.52% / 15.28% / 0.49` vs. `7.5% /
  15.3% / 0.49`). In the SEC 13F era, overlapping public and private sub-periods also match
  closely (`2011–2015`: 9.94% / 5.03% vs. 9.9% / 5.0%; `2016–2017`: 13.59% / 11.28% vs.
  13.6% / 11.1%).
- **Exact identities and counterfactual:** The Treynor–Black identity (`0.787248 = 0.787248`)
  and the Appendix B decomposition identity (max abs. error `5.55 × 10⁻¹⁷`) hold to machine
  precision. Applying the paper’s published Table 4 loadings to our factor series over the
  original windows reproduces the paper’s style-portfolio Sharpe ratios (`1.27 / 1.23 / 0.78`
  vs. `1.21 / 1.17 / 0.88`).
- **The missing 42 months (`Oct 1976 – Mar 1980`) explain the Berkshire level & alpha gaps:**
  Omitting those 42 months (8.6% of the paper’s 486-month sample), when Berkshire’s implied
  annualized excess return was roughly **~37.2%/yr** (consistent with its 2017 shareholder
  letter: +46.8% in 1977, +14.5% in 1978, +102.5% in 1979), reduces Berkshire’s full-sample
  average excess return by **−1.76 pp** (`18.6% → 16.84%`) and CAPM alpha by **−1.88 pp**
  (`13.4% → 11.52%`). During those same 42 months, `MKT` averaged only **+0.59%/yr** and
  `QMJ` **−1.16%/yr**, while `SMB` (+14.95%) and `UMD` (+17.01%) — where Berkshire had
  negative loadings — surged; the six factors with the authors’ Table 4 loadings predicted
  just **+0.84%/yr** (an implied six-factor alpha near **+36%/yr**). Excluding them raises
  the factor-explained return on `1980–2017` from 13.20% (`18.6% − 5.4%`) to 13.88%
  (**+0.68 pp**), accounting for the entire **−2.44 pp** six-factor alpha gap
  (`−1.76 − 0.68 = −2.44 pp`). The five style factors absorb nearly the same alpha in both
  studies (**8.56 pp** here vs. **8.0 pp** in the paper), and with an annualized SE of
  **~3.47 pp**, 2.44 pp is roughly 0.7 standard errors. Historical revisions in Kenneth French
  and AQR factor files between 2017 and current downloads (plus two-decimal rounding of
  published loadings) contribute only ~0.26 pp, and Class A vs. value-weighted A+B weighting
  changes alpha by 0.05 pp.
- **Other source-driven gaps:** The untestable 40-year rank reflects Berkshire’s 444-month
  span (<480); the lower all-fund Sharpe percentile (`76.6%` vs. `97.0%`) reflects active-fund
  survivorship bias; the private-series noise and negative expanding-window private style
  result (`−12.16%` vs. `+20.8%`) stem from incomplete 1990–1998 shareholder-letter return
  coverage (`50.5%` vs. `93.9%` in the 1999–2017 13F era) entering the residual; and the
  higher long-only top-50 Sharpes (`0.73–0.85` vs. `0.61–0.72`) reflect the large-cap S&P 500
  proxy universe rather than CRSP/Compustat.

## 1. Track record and peer rankings — Table 1, Figures 1–2

| Measure | Berkshire, replication | Market, same months | Berkshire, paper | Market, paper |
|---|---:|---:|---:|---:|
| Annual excess return | 16.84% | 8.18% | 18.6% | 7.5% |
| Volatility | 22.33% | 15.24% | 23.5% | 15.3% |
| Sharpe ratio | 0.75 | 0.54 | 0.79 | 0.49 |
| Market beta | 0.65 | 1.00 | 0.69 | 1.00 |
| Information ratio | 0.58 | — | 0.64 | — |

Berkshire was more volatile overall but less sensitive to market swings. We weight
Classes A and B by prior month-end market value when both share counts and prices
are available, using Class A before that. Across the full 486 months, the market
alone had a Sharpe ratio of 0.49, matching the paper to two decimals.

- **The same episode:** from June 30, 1998 to February 29, 2000, Berkshire lost
  43.96% while the market gained 32.18% (paper: −44% and +32%). The largest
  month-end drawdown in our sample was a separate 44.92% loss from December 2007
  to February 2009.
- **Different starting dates:** $1 became $961.35 in Berkshire and $63.92 in the
  market from April 1980. We cannot verify the paper’s more than $3,685 from
  October 1976. Calendar-year returns in the 2017 shareholder letter cannot fill
  42 missing months or reproduce the two partial calendar years.
- **Best historical blend:** 63.55% Berkshire and the remainder in the market
  gave a Sharpe ratio of 0.787, consistent with the Treynor–Black calculation.
  The paper reports 72% and 0.81. These weights use hindsight.

| Comparison group | Entries including Berkshire | Berkshire Sharpe rank | Information ratio rank |
|---|---:|---:|---:|
| Stocks, ≥3 years | 6,166 | 401 | 367 |
| Stocks, ≥30 years | 669 | 6 | 7 |
| Funds, ≥3 years | 1,186 | 278 | 102 |
| Funds, ≥30 years | 106 | 5 | 4 |

Berkshire’s Sharpe ratio ranks in the 93.5th percentile among all eligible stocks,
close to the paper’s 93.8th. Among funds, however, it ranks in the 76.6th
percentile, well below the paper’s 97.0th. Stock
snapshots start in 2004, tickers can be reused, and the fund roster is subject to
survivorship bias. Returns above 500% for stocks or 200% for funds are screened
as possible data errors; losses down to −100% are retained. Even in the full paper
window only 362 other stocks and one fund have 480 observations in these data.
The histograms therefore use **30 years**, not the paper’s 40-year cutoff.

[Performance](exp1_berkshire_market_stats.csv) · [Growth and losses](exp1_summary.json) ·
[Coverage](exp1_universe_coverage.json) · [Stocks](exp1_table1_stocks.csv) · [Funds](exp1_table1_funds.csv) ·
[Stock histogram](exp1_figure2_stock_ir_histogram.png) · [Fund histogram](exp1_figure1_mutual_fund_ir_histogram.png)

## 2. Balance-sheet leverage — Section 3, Table 2

We estimate market assets by replacing book equity with market equity, subtract cash,
and divide by market equity. The result averaged **1.62×** across 445 month-ends
from March 1980 (range 1.20–2.93×), versus 1.71× in the paper. Counting only
equity, debt and insurance float in the numerator gives 1.38× versus about 1.4×.

At our average leverage, the market’s 8.18% excess return scales to 13.28%,
still below Berkshire’s 16.84%. This arithmetic illustration assumes borrowing at
the risk-free rate. It is not a trading simulation or a causal attribution.

We carry December accounts forward until the next annual observation. Early years
partly rely on compiled tables. We use the 1985 pro forma balance sheet and restated
1987 cash as specified in Appendix A. Fiscal year-end dates are not release dates.

[Calculations](exp2_leverage.json) · [Leverage chart](exp2_leverage.png)

## 3. Insurance float — Table 3

Insurers collect premiums before paying claims. Berkshire can invest the money
during that interval. An underwriting profit makes the economic cost of that
funding negative. That happened in **32 of 51 years**.

| 1967–2017, equally weighted years | Replication | Paper |
|---|---:|---:|
| Years with negative cost | 62.7% | 63% |
| Average annual cost | 1.71% | 1.72% |
| Cost minus Treasury bill rate | −2.98 pp | −2.97 pp |
| Cost minus federal funds rate | −3.62 pp | −3.61 pp |
| Cost minus 10-year Treasury yield | −4.73 pp | −4.71 pp |

We use the historical cost records through 1997 and treat 1998’s underwriting
profit as a zero cost in the truncated mean. As in Table 3, a “less than zero”
observation still counts as negative. From 1999 we divide underwriting loss by
the average of opening and closing float. A close full-period match masks some
differences: for 2016–2017 our average cost is 0.38% versus 0.23%.

The one- and six-month columns use Eurodollar deposit rates for 1986–2016 and
extend each 2016 spread over the three-month interbank rate into 2017. These are
**proxies, not observed LIBOR**. Float averaged 35.7% of liabilities across
1976–2016; annual average balances stand in for unavailable early year-end values.

[Subperiods](exp3_table3.csv) · [Benchmarks and coverage](exp3_summary.json)

## 4. Public stocks versus private businesses — Table 2, Appendix B

| Measure | Public, replication | Public, paper | Private, replication | Private, paper |
|---|---:|---:|---:|---:|
| Annual excess return | 10.91% | 12.0% | 5.58% | 9.3% |
| Volatility | 16.97% | 16.2% | 18.50% | 20.6% |
| Market beta | 0.80 | 0.77 | 0.18 | 0.29 |
| Sharpe ratio | 0.64 | 0.74 | 0.30 | 0.45 |

The public portfolio earned more per unit of risk than the inferred private
businesses. The magnitude of the private return is much less reliable.

For 1990–1998 we reset holdings annually from shareholder letters. From January
1999 we use quarterly 13F holdings. Each month we rebalance to the reported dollar
weights, renormalizing over priced positions. Priced returns cover **50.5%** of
reported value on average in the letter period and **93.9%** in the 13F period.
We use report dates, including later amendments, not dates on which an investor
could have traded. One 2000Q4 amendment’s line items exceed its cover total by
$27 million; we retain the itemized values.

Private returns are the residual needed to reconcile Berkshire’s equity return
with the previous month’s balance sheet, public return and risk-free financing.
The identity holds to within 6 × 10⁻¹⁷ by construction; errors in the public
portfolio also enter the residual. The estimated private share of noncash assets
averaged 71.5% and ended at 75.6%, versus 65% and about 78% in the paper.

[Decomposition](exp4_table2_decomposition.csv) · [Diagnostics](exp4_summary.json) ·
[Private weight](exp4_private_weight.png)

## 5. How much alpha remains? — Table 4

Alpha is the annualized intercept from a regression of monthly excess returns.
Each row adds factors to the previous one. Parentheses show ordinary least-squares
t-statistics. A value of roughly 2 in absolute terms is the conventional 5% threshold.

| Exposures included | Berkshire, replication | Berkshire, paper | Public, replication | Private, replication |
|---|---:|---:|---:|---:|
| Market only | 11.52% (3.46) | 13.4% (4.01) | 4.77% (2.03) | 4.19% (1.18) |
| + size, value and momentum | 8.92% (2.71) | 11.0% (3.30) | 3.70% (1.72) | 3.56% (1.00) |
| + low beta (BAB) | 6.30% (1.91) | 8.5% (2.55) | 2.62% (1.21) | 2.82% (0.78) |
| + quality (QMJ) | 2.96% (0.85) | 5.4% (1.55) | −0.02% (−0.01) | 3.08% (0.80) |

Berkshire’s six-factor loadings are positive for value (0.35), low beta (0.27)
and quality (0.46), close to the paper’s 0.40, 0.27 and 0.47. In our shorter
sample alpha falls below the significance threshold one step earlier, after BAB.
The public portfolio’s final alpha is near zero in both studies (paper: 0.3%).
For the private residual even the market-only alpha is insignificant here.

Explaining the **average** return is different from tracking monthly moves.
The six factors explain about 30% of Berkshire’s monthly variation on an adjusted
R² basis, versus 61% for the public portfolio and 6% for the private residual.

[All coefficients and t-statistics](exp5_table4_factor_regressions.csv)

## 6. Fitting the investment style — Tables 2 and 5, Figure 3

The long–short strategy combines market exposure with a portfolio of factor tilts.
We fit the tilts on the full sample and scale them to match the target’s volatility
after removing market exposure. Matching beta and volatility is therefore a design
feature, not independent evidence of predictive power.

| Target | Annual excess return | Sharpe | Paper Sharpe | Correlation with target | Paper correlation |
|---|---:|---:|---:|---:|---:|
| Berkshire | 28.25% | 1.27 | 1.21 | 0.50 | 0.48 |
| Public | 15.65% | 0.92 | 1.17 | 0.75 | 0.73 |
| Private | 6.14% | 0.33 | 0.88 | 0.25 | 0.26 |

After controlling for both the market and the fitted strategy, Berkshire’s annual
alpha was 2.96% (t = 0.91). Reversing the regression, the strategy earned 18.63%
(t = 5.94) beyond what the market and Berkshire explained, close to the paper’s
18.7%. The corresponding result for the private strategy was much weaker: 3.77%
versus 14.2%.

As a separate check, applying the authors’ rounded loadings to our factors and
rescaling within each original sample gives Sharpe ratios of 1.27, 1.23 and 0.78.
These are not the independently estimated portfolios above.

[Fitted portfolios](exp6_table2_style_in_sample.csv) · [Two-way regressions](exp6_table5_two_way.csv) ·
[Published loadings check](exp6_paper_loading_check.csv) · [Berkshire](exp6_figure3_berkshire.png) ·
[Public](exp6_figure3_public.png) · [Private](exp6_figure3_private.png)

## 7. Estimating weights one month at a time — Appendix C, Table C1

After at least 60 observations, we refit through each month-end and apply those
weights to the next calendar month. The paper starts its three tests in 1981,
1985 and 1989, respectively. All results below are before trading and shorting costs.

| Long–short target | First return | Annual excess return | Paper return | Sharpe | Paper Sharpe |
|---|---|---:|---:|---:|---:|
| Berkshire | Apr 1985 | 36.23% | 39.9% | 1.27 | 1.35 |
| Public | Jan 1995 | 18.22% | 19.3% | 0.89 | 1.05 |
| Private | Jan 1995 | −12.16% | 20.8% | −0.44 | 0.75 |

The Berkshire-based strategy earned a Sharpe ratio of 1.27 against 0.66 for
Berkshire over the same months, but averaged 7.36× in absolute factor weights.
This proxy for portfolio exposure is not a measurement of underlying securities
held gross, nor is it comparable to Berkshire’s 1.62× balance-sheet leverage.
The private-based strategy **fails to reproduce** the paper’s positive result.
Its initial estimates depend heavily on the poorly covered early holdings. We
retain those observations; the data cannot establish how much of the gap they explain.

### Long-only portfolios in both experiments

Each month we rank eligible stocks by estimated active portfolio weight and hold
the highest 50 at equal weights. The table compares Sharpe ratios.

| Target | Full-sample fit | Paper, Table 2 | Expanding fit | Paper, Table C1 |
|---|---:|---:|---:|---:|
| Berkshire | 0.73 | 0.61 | 0.76 | 0.72 |
| Public | 0.72 | 0.62 | 0.85 | 0.69 |
| Private | 0.63 | 0.58 | 0.53 | 0.58 |

These are approximations using reconstructed S&P 500 membership and security-level
factor weights, not the authors’ full universe. Both Berkshire tests start in
December 1986. For the public and private portfolios, the full-sample tests start
in January 1990 and the expanding tests in January 1995. Accounting inputs lag
fiscal year-end by six months. That rule cannot undo later data revisions or
publication delays.
Missing next-month returns keep their original 1/50 weight and earn the bill rate
as a proxy. This occurred once per expanding portfolio; it is not a measured
delisting payoff.

[Expanding long–short](exp7_tableC1_style_out_of_sample.csv) ·
[Full-sample long-only](exp6_table2_long_only_in_sample.csv) ·
[Expanding long-only](exp7_tableC1_long_only_out_of_sample.csv)
