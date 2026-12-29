# Guide for contributors and coding agents

This repository replicates Frazzini, Kabiller and Pedersen, "Buffett's Alpha", *Financial
Analysts Journal* (2018): Berkshire Hathaway's track record (Table 1, Figures 1-2), leverage
(Section 3), cost of float (Table 3), public/private decomposition (Table 2, Appendix B),
factor regressions (Table 4), and in-sample and real-time Buffett-style portfolios
(Tables 2, 5, C1, Figure 3).

## Layout

- `src/config.py` — every experiment parameter (module-level constants with meaning, unit, source).
- `src/performance.py`, `src/decomposition.py`, `src/float_cost.py`, `src/style.py`,
  `src/long_only.py` — core methods.
- `src/pipeline.py` — shared assembly of Berkshire, 13F/letter holdings, balance-sheet and factor series.
- `data/data_loader.py` — the only data access: QuantX Dataloader (`/fetch-ohlcvs`, source Massive)
  with direct Massive REST fallback, Limex internal market database extracts (`data/limex_db/`,
  excluded from version control), Kenneth French Data Library, AQR factors, FRED benchmark rates,
  SEC EDGAR (13F, 10-K) and archived primary Berkshire Hathaway reports/letters.
- `exp/` — one script per experiment (`exp1`..`exp7`), writing to `results/`.
- `tests/` — pytest suite; `tests/conftest.py` registers the `market_data` marker and cached real-data fixture.
- `results/` — aggregate tables, static `.png` figures and `RESULTS.md`.

## Commands

```bash
pip install -r requirements.txt
cp .env.example .env   # MASSIVE_API_KEY (plus optional DATALOADER_API_KEY, FRED_API_KEY)
python -m pytest -m "not market_data"   # unit tests, no network
python -m pytest                        # all tests (market-data tests skip without keys)
python -m exp.exp1_track_record         # likewise exp2_leverage ... exp7_style_out_of_sample
bash reproduce.sh                       # tests and all experiments
```

## Conventions

- Parameters only in `src/config.py`; data only through `data/data_loader.py`; runtime caches
  only under `/tmp/buffett_cache` (never committed); Limex internal database extracts under
  `data/limex_db/` (gitignored).
- API keys only in an uncommitted `.env`; never in code, logs or results.
- `results/` holds aggregate tables and `.png` figures only — no date-indexed series, no `.html`.
- Unit tests use synthetic inputs; tests on real data are marked `market_data`.
- Rerunning an experiment overwrites its files in `results/`; check and update `results/RESULTS.md`
  against the new outputs.
