# Guide for contributors and coding agents

This repository replicates Frazzini, Kabiller and Pedersen, "Buffett's Alpha", *Financial
Analysts Journal* (2018): Berkshire Hathaway's track record (Table 1, Figure 1), leverage
(Section 3), cost of float (Table 3), public/private decomposition (Table 2, Appendix A),
factor regressions (Table 4), and in-sample and real-time Buffett-style portfolios
(Tables 2, 5, C1, Figure 3).

## Layout

- `src/config.py` — every experiment parameter (module-level constants with meaning, unit, source).
- `src/performance.py`, `src/decomposition.py`, `src/float_cost.py`, `src/style.py` — methods.
- `src/pipeline.py` — shared assembly of Berkshire, 13F, balance-sheet and factor series.
- `data/data_loader.py` — the only data access: QuantX Dataloader (`/fetch-ohlcvs`, source Massive,
  Yahoo backstop off), Massive REST (reference universe, 13F, rates), SEC EDGAR (13F, 10-K), AQR factors.
- `exp/` — one script per experiment, writing to `results/`.
- `tests/` — pytest suite; `tests/conftest.py` registers the `market_data` marker and the
  cached real-data slice fixture.
- `results/` — aggregate tables, static figures and `RESULTS.md`.

## Commands

```bash
pip install -r requirements.txt
cp .env.example .env                    # DATALOADER_API_KEY, MASSIVE_API_KEY
python -m pytest -m "not market_data"   # unit tests, no network
python -m pytest                        # all tests (market-data tests skip without keys)
python -m exp.exp1_track_record         # likewise exp2_leverage ... exp7_style_out_of_sample
bash reproduce.sh                       # tests and all experiments
```

Every experiment already runs in the paper's configuration; the sample is limited by the start of
the available daily price history (September 2003), not by a parameter.

## Conventions

- Parameters only in `src/config.py`; data only through `data/data_loader.py`; caches only under
  `/tmp/buffett_cache` (never in the repository).
- API keys only in an uncommitted `.env`; never in code, logs or results.
- `results/` holds aggregate tables and `.png` figures only — no date-indexed series, no `.html`.
- Unit tests use synthetic inputs; tests on real data are marked `market_data`.
- Rerunning an experiment overwrites its files in `results/`; the numbers and verdicts in
  `results/RESULTS.md` must then be checked against the new files and updated by hand.
