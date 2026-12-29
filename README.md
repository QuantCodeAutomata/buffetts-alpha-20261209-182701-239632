# Buffett's Alpha — Replication

Paper: Andrea Frazzini, David Kabiller and Lasse Heje Pedersen, "Buffett's Alpha",
*Financial Analysts Journal*, 74(4): 35–55 (2018).

This directory tests the paper's conclusions using alternative data. Berkshire's monthly
returns begin in April 1980, 42 months after the paper's first observation. The original
40-year ranking cannot be tested. See [results and limitations](results/RESULTS.md).

| Experiment | Paper | Command |
|---|---|---|
| Berkshire's track record versus available U.S. stocks and mutual funds | Section 2, Table 1, Figures 1–2 | `python -m exp.exp1_track_record` |
| Buffett's leverage from Berkshire's balance sheet | Section 3, Table 2 | `python -m exp.exp2_leverage` |
| The cost of leverage: Berkshire's insurance float | Section 3, Table 3 | `python -m exp.exp3_float_cost` |
| Decomposing Berkshire: public stocks versus private companies | Section 4, Appendix B, Table 2 | `python -m exp.exp4_decomposition` |
| Factor regressions with BAB and QMJ | Section 5, Table 4 | `python -m exp.exp5_factor_regressions` |
| In-sample systematic Buffett-style portfolios (long-short & long-only top-50) | Section 6, Tables 2 and 5, Figure 3 | `python -m exp.exp6_style_in_sample` |
| Expanding-window simulations (long-short & long-only top-50) | Appendix C, Table C1 | `python -m exp.exp7_style_out_of_sample` |

## Data Sources

- **Post-2003 daily stock prices:** QuantX Dataloader (`POST /fetch-ohlcvs`, source Massive)
  with automatic direct Massive REST fallback (`MASSIVE_API_KEY`) for post-2003-09-10
  dividend-adjusted daily bars. The direct route reinvests split-adjusted cash at the
  ex-date close; returns spanning an unpriced distribution are treated as missing.
  Direct ticker queries cannot guarantee the historical identity of a reused symbol.
- **Supplemental historical market data (Limex internal database):** Pre-2003 monthly total
  returns and Berkshire closes (April 1980 – September 2003), the active U.S. domestic equity
  mutual-fund roster and returns (1976–2017), and the reconstructed S&P 500 panel with annual
  financial statements (1985–2017) for the Long-Only Top-50 Buffett-style portfolios are loaded
  from local extracts of the **Limex internal market database** stored under `data/limex_db/`
  (excluded from version control via `.gitignore`; override path with `LIMEX_DB_DIR`).
- **Official annual return cross-check (1965–2017):** Berkshire Hathaway's 2017 Annual
  Shareholder Letter (`www.berkshirehathaway.com/letters/2017ltr.pdf`, p. 1).
- **U.S. common-stock reference universe:** Point-in-time Massive type `CS` snapshots
  (15 dates, 2004–2017).
- **Consolidated balance sheets (FY1976–FY2016):** Compiled historical tables for FY1976–1984
  and parts of FY1989, archived annual reports and Form 10-Ks
  (FY1985 Note 18 pro forma balance sheet per Appendix A; FY1986 Annual Report
  balance sheet; FY1987* restated and FY1988 from the 1988 Form 10-K; FY1989–1991 from the
  1991 Form 10-K and segment schedules) combined with SEC EDGAR Form 10-K filings (FY1992–2016,
  including FY2016 U.S. Treasury Bills in cash and Note 15 FY2011 PP&E deferred tax liabilities).
- **Public equity holdings (1990–2017, 327 months):** Year-end Common Stock Investments tables
  parsed from `www.berkshirehathaway.com/letters/{1989..1997}.html` spliced with SEC EDGAR
  and Massive Form 13F filings (1998Q4–2017Q1, including EDGAR for 2014Q1).
- **Insurance float history (1967–2017, 51 years):** Berkshire Hathaway official shareholder
  letters and SEC EDGAR Form 10-Ks.
- **Factor returns (1976–2017):** Kenneth French Data Library (`MKT`, `SMB`, `HML`, `UMD`, `RF`)
  combined with AQR (`BAB`, `QMJ`), matching Section 1 of the paper.
- **Benchmark interest rates (1967–2017):** Annualized 1-month T-bill from Kenneth French (`RF`),
  Fed funds and 10-year Treasury yields from Massive economy endpoints, and 1986–2017 1M/6M
  Eurodollar proxies from FRED (`FRED_API_KEY`), extrapolated for 2017.

Runtime downloads are cached under `/tmp/buffett_cache`, outside the repository.

## Usage

Run from the repository root. The offline tests work without keys or extracts.
For all seven experiments, populate the local database directory first. Required
files are `pre2003_brk_closes.csv.gz`, `pre2003_holdings_returns.csv.gz`,
`pre2003_stock_universe_returns.csv.gz`, `us_equity_mutual_funds_roster.csv`,
`us_equity_mutual_funds_returns.csv.gz`, `us_equity_mutual_funds_meta.json`,
`sp500_long_only_{returns,prices,fundamentals}.csv.gz` and
`sp500_long_only_{membership,meta}.json` (braces denote separate files).

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in MASSIVE_API_KEY (plus optional DATALOADER_API_KEY, FRED_API_KEY)
python -m pytest -m "not market_data"   # unit tests (no network)
python -m pytest                        # all tests including real-data slice
bash reproduce.sh                       # tests and every experiment
```

## Layout

- `src/` — parameters (`config.py`), performance statistics (`performance.py`), public/private
  decomposition (`decomposition.py`), float cost (`float_cost.py`), long-short and security-level
  long-only top-50 Buffett-style portfolios (`style.py`, `long_only.py`), and shared dataset
  assembly (`pipeline.py`).
- `data/data_loader.py` — unified data-access layer (QuantX Dataloader / Massive, Limex
  internal database extracts in `data/limex_db/`, Ken French, AQR, FRED, SEC EDGAR, and
  primary Berkshire filings).
- `exp/` — one standalone script per experiment (`exp1`–`exp7`), writing aggregate outputs to `results/`.
- `tests/` — pytest suite.

---

Initially generated by [QuantCode Automata](https://qca.limex.pro), then audited and refined by the Limex research team.