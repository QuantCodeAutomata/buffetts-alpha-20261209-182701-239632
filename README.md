# Buffett's Alpha — replication

Paper: Andrea Frazzini, David Kabiller and Lasse Heje Pedersen, "Buffett's Alpha",
*Financial Analysts Journal* (2018).

The repository replicates the paper's analyses of Berkshire Hathaway:

| Experiment | Paper | Command |
|---|---|---|
| Buffett's track record: Sharpe and Information ratios versus all U.S. stocks | Section 2, Table 1, Figure 1 | `python -m exp.exp1_track_record` |
| Buffett's leverage from Berkshire's balance sheet | Section 3, Table 2 | `python -m exp.exp2_leverage` |
| The cost of leverage: Berkshire's insurance float | Section 3, Table 3 | `python -m exp.exp3_float_cost` |
| Decomposing Berkshire: public stocks (13F) versus private companies | Section 4, Appendix A, Table 2 | `python -m exp.exp4_decomposition` |
| Factor regressions with BAB and QMJ | Section 5, Table 4 | `python -m exp.exp5_factor_regressions` |
| In-sample systematic Buffett-style portfolios | Section 6, Tables 2 and 5, Figure 3 | `python -m exp.exp6_style_in_sample` |
| Implementable (out-of-sample) Buffett-style portfolios | Appendix C, Table C1 | `python -m exp.exp7_style_out_of_sample` |

Results, the comparison with the paper and all deviations are in `results/RESULTS.md`.

## Data

- Stock prices: QuantX Dataloader (`POST /fetch-ohlcvs`, source Massive, dividend-adjusted daily
  bars, converted to month-end returns). Daily bars begin in September 2003, so return-based
  results cover October 2003 – March 2017.
- U.S. common-stock universe, Berkshire's later 13F filings and benchmark interest rates: Massive REST.
- Berkshire's 13F filings, 10-K balance sheets, float and underwriting results: SEC EDGAR.
- Factor returns (MKT, SMB, HML, UMD, BAB, QMJ, RF): AQR's published data sets.

Downloads are cached under `/tmp/buffett_cache`, outside the repository.

## Usage

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY
python -m pytest -m "not market_data"   # unit tests (no network)
python -m pytest                        # also the market-data workflow tests
bash reproduce.sh                       # tests and every experiment
```

The first run of `python -m exp.exp1_track_record` downloads monthly returns for about 7,500
U.S. common stocks (roughly half an hour); the other experiments take seconds to a few minutes
once Berkshire's filings are cached.

## Layout

- `src/` — configuration (`config.py`), performance statistics, public/private decomposition,
  float cost, Buffett-style portfolios and the shared data assembly (`pipeline.py`).
- `data/data_loader.py` — all data access (Dataloader, Massive, EDGAR, AQR).
- `exp/` — one script per experiment; outputs go to `results/`.
- `tests/` — pytest suite.
