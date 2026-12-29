"""All market and accounting data of the replication of "Buffett's Alpha".

* Post-2003 OHLCV bars from the QuantX Dataloader REST API (source Massive) with
  direct Massive REST fallback;
* reference data (common-stock universe, CUSIP mapping, 13F filings, benchmark
  rates) from Massive REST;
* pre-2003 historical returns, U.S. equity mutual-fund panel and point-in-time
  S&P 500 fundamentals from the Limex internal market database (local store in
  ``data/limex_db/``, excluded from version control);
* MKT, SMB, HML, UMD and RF (1-month T-bill) from Kenneth French's Data Library,
  combined with BAB and QMJ from AQR's published data sets;
* 1986-2017 proxies for LIBOR using FRED Eurodollar and interbank rates;
* Berkshire Hathaway 13F holdings, Form 10-K balance sheets, annual shareholder
  letters and archived pre-1992 primary filings (SEC EDGAR, Berkshire Hathaway
  and archived original reports).
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import os
import re
import threading
import time
import urllib.parse
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from pypdf import PdfReader

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
MASSIVE_ROOT = "https://api.massive.com"
FRED_ROOT = "https://api.stlouisfed.org/fred/series/observations"
MASSIVE_PRICE_CUTOFF = "2003-09-10"
_REINVESTMENT_VERSION = "split_adj_ex_close_v1"
FIELDS = ("open", "high", "low", "close", "volume")
BATCH_SIZE = 15  # tickers per request; batches are split by ticker, never by date
MAX_PARALLEL = 4  # concurrent requests
RETRY_STATUSES = {429, 503, 504}

CACHE_DIR = Path("/tmp/buffett_cache/paper_rep_ohlcv")  # outside the repository, never committed
MASSIVE_DIRECT_CACHE_DIR = Path("/tmp/buffett_cache/massive_direct")
MONTHLY_CACHE_DIR = Path("/tmp/buffett_cache/paper_rep_monthly")
REFERENCE_CACHE_DIR = Path("/tmp/buffett_cache/paper_rep_reference")
FRENCH_CACHE_DIR = Path("/tmp/buffett_cache/french")
AQR_CACHE_DIR = Path("/tmp/buffett_cache/aqr")
F13_CACHE_DIR = Path("/tmp/buffett_cache/13f")
REPORTS_CACHE_DIR = Path("/tmp/buffett_cache/paper_rep_reports")

DEFAULT_LIMEX_DB_DIR = Path(__file__).resolve().parent / "limex_db"

_HTTP_SESSION = requests.Session()
_HTTP_ADAPTER = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
_HTTP_SESSION.mount("https://", _HTTP_ADAPTER)
_HTTP_SESSION.mount("http://", _HTTP_ADAPTER)


class DataloaderError(RuntimeError):
    """A failed Dataloader request, missing internal database extract, or empty load."""


class Holdings13FError(RuntimeError):
    """A failed download or a holdings table that fails validation."""


class UnapprovedSourceError(RuntimeError):
    """A document request to a host outside the approved data sources."""


class ReportExtractionError(RuntimeError):
    """A mandatory anchor or value could not be found in a source document."""


# ---------------------------------------------------------------------------
# Limex internal market database local store (gitignored directory)
# ---------------------------------------------------------------------------
_LIMEX_PRE2003_CACHE: dict[Path, tuple[int, pd.DataFrame]] = {}
_RETURN_FILES = ("pre2003_holdings_returns.csv.gz", "pre2003_stock_universe_returns.csv.gz")


def limex_db_dir() -> Path:
    """Directory holding extracts from the Limex internal market database."""
    load_dotenv()
    override = os.environ.get("LIMEX_DB_DIR", "").strip()
    return Path(override) if override else DEFAULT_LIMEX_DB_DIR


def _require_limex_file(filename: str) -> Path:
    path = limex_db_dir() / filename
    if not path.exists():
        raise DataloaderError(
            f"Limex internal database extract not found: {path}. "
            "Populate data/limex_db/ (or set LIMEX_DB_DIR) from the Limex internal database."
        )
    return path


def load_limex_pre2003_brk_closes() -> pd.DataFrame:
    """Pre-2003 month-end closes for BRK.A and BRK.B from the Limex internal database."""
    path = _require_limex_file("pre2003_brk_closes.csv.gz")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.sort_index()


def _extract_signature() -> list[tuple[str, int | None]]:
    """Invalidate derived monthly data when a local return extract changes."""
    root = limex_db_dir().resolve()
    return [(str(p), p.stat().st_mtime_ns if p.exists() else None) for p in (root / f for f in _RETURN_FILES)]


def _load_limex_pre2003_return_table(filename: str) -> pd.DataFrame:
    path = (limex_db_dir() / filename).resolve()
    if not path.exists():
        return pd.DataFrame()
    version = path.stat().st_mtime_ns
    if path not in _LIMEX_PRE2003_CACHE or _LIMEX_PRE2003_CACHE[path][0] != version:
        table = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
        _LIMEX_PRE2003_CACHE[path] = (version, table)
    return _LIMEX_PRE2003_CACHE[path][1]


def load_limex_pre2003_returns(tickers: list[str]) -> pd.DataFrame:
    """Pre-2003 monthly total returns for ``tickers`` from the Limex internal database."""
    want = list(dict.fromkeys(tickers))
    cols: dict[str, pd.Series] = {}
    for fname in _RETURN_FILES:
        tbl = _load_limex_pre2003_return_table(fname)
        if tbl.empty:
            continue
        for tk in want:
            if tk not in cols and tk in tbl.columns:
                s = tbl[tk].dropna()
                if not s.empty:
                    cols[tk] = tbl[tk]
    if not cols:
        return pd.DataFrame()
    return pd.DataFrame(cols).sort_index()


def load_us_equity_mutual_funds() -> pd.DataFrame:
    """Active domestic U.S. equity mutual-fund roster from the Limex internal database."""
    path = _require_limex_file("us_equity_mutual_funds_roster.csv")
    return pd.read_csv(path)


def load_us_equity_mutual_fund_returns(
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, dict]:
    """Monthly total returns of active U.S. equity mutual funds from the Limex internal database."""
    ret_path = _require_limex_file("us_equity_mutual_funds_returns.csv.gz")
    meta_path = _require_limex_file("us_equity_mutual_funds_meta.json")
    panel = pd.read_csv(ret_path, index_col=0, parse_dates=True).sort_index()
    panel = panel[(panel.index >= pd.Timestamp(start_date)) & (panel.index <= pd.Timestamp(end_date))]
    meta = json.loads(meta_path.read_text())
    return panel, meta


def load_sp500_long_only_panel(
    start_date: str = "1985-01-01",
    end_date: str = "2017-03-31",
) -> dict[str, object]:
    """Point-in-time S&P 500 returns, prices, membership and annual fundamentals (Limex internal DB).

    Provides the security-level monthly total returns, month-end split-adjusted closes,
    point-in-time constituent sets and annual financial statements (1985-2017) used to
    construct the unleveraged Long-Only Top-50 Buffett-style portfolios (Section 6,
    Table 2, Table C1).
    """
    ret_path = _require_limex_file("sp500_long_only_returns.csv.gz")
    px_path = _require_limex_file("sp500_long_only_prices.csv.gz")
    fund_path = _require_limex_file("sp500_long_only_fundamentals.csv.gz")
    mem_path = _require_limex_file("sp500_long_only_membership.json")
    meta_path = _require_limex_file("sp500_long_only_meta.json")

    returns = pd.read_csv(ret_path, index_col=0, parse_dates=True).sort_index()
    prices = pd.read_csv(px_path, index_col=0, parse_dates=True).sort_index()
    fundamentals = pd.read_csv(fund_path, parse_dates=["date"])
    raw_mem = json.loads(mem_path.read_text())
    start_ts, end_ts = pd.Timestamp(start_date), pd.Timestamp(end_date)
    membership = {
        pd.Timestamp(k): set(v)
        for k, v in raw_mem.items()
        if start_ts <= pd.Timestamp(k) <= end_ts
    }
    meta = json.loads(meta_path.read_text())
    meta["source"] = "limex_internal_db"
    return {
        "returns": returns[returns.index <= end_ts],
        "prices": prices[prices.index <= end_ts],
        "fundamentals": fundamentals[fundamentals["date"] <= end_ts],
        "membership": membership,
        "meta": meta,
    }


def _reconstruct_sp500_membership(
    curr_list: list[dict],
    hist_events: list[dict],
    months: pd.DatetimeIndex,
) -> tuple[dict[pd.Timestamp, set[str]], set[str]]:
    """Reconstruct month-end S&P 500 constituent sets backwards from current members + events."""
    events = sorted([e for e in hist_events if e.get("date")], key=lambda x: x["date"], reverse=True)
    members = {str(x["symbol"]).strip() for x in curr_list if x.get("symbol")}
    sorted_months = sorted(months, reverse=True)
    ev_i = 0
    by_month: dict[pd.Timestamp, set[str]] = {}
    ever_members: set[str] = set()
    for m in sorted_months:
        m_str = m.strftime("%Y-%m-%d")
        while ev_i < len(events) and events[ev_i]["date"] > m_str:
            ev = events[ev_i]
            added = str(ev.get("symbol") or ev.get("addedTicker") or "").strip()
            removed = str(ev.get("removedTicker") or "").strip()
            if added:
                members.discard(added)
            if removed:
                members.add(removed)
            ev_i += 1
        snap = set(members)
        by_month[m] = snap
        ever_members |= snap
    return by_month, ever_members


# ---------------------------------------------------------------------------
# QuantX Dataloader & Direct Massive REST OHLCV loaders (post-2003)
# ---------------------------------------------------------------------------
def _headers() -> dict[str, str]:
    load_dotenv()
    dataloader_key = os.environ.get("DATALOADER_API_KEY")
    massive_key = os.environ.get("MASSIVE_API_KEY")
    if not dataloader_key or not massive_key:
        raise DataloaderError("DATALOADER_API_KEY and MASSIVE_API_KEY must be set")
    return {
        "Authorization": f"Bearer {dataloader_key}",
        "X-Massive-Api-Key": massive_key,
    }


def _request(method: str, route: str, body: dict | None = None) -> dict:
    headers = _headers()
    if route != "/fetch-ohlcvs":
        del headers["X-Massive-Api-Key"]
    for attempt in range(3):
        # Market data: QuantX Dataloader — https://quantx.limex.pro/
        response = requests.request(
            method, API_ROOT + route, json=body, headers=headers, timeout=900
        )
        if response.status_code not in RETRY_STATUSES or attempt == 2:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
    if response.status_code != 200:
        try:
            error = response.json()
        except ValueError:
            error = {"error": response.text[:200]}
        raise DataloaderError(
            f"{route}: HTTP {response.status_code} {error.get('code', '')}: "
            f"{error.get('error', '')} {error.get('details', '')}"
        )
    return response.json()


def _bars_of(answer: dict, request: dict, batch: int) -> pd.DataFrame:
    result = answer["result"]
    if not result.get("data_stored"):
        return pd.DataFrame(result["ohlcv_df"]["rows"])
    export = _request("POST", "/save-dataframe", {
        "result_id": result["result_id"],
        "ticker": f"batch{batch}",
        "dataset_name": "ohlcv",
        "timeframe": request["timeframe"],
        "start_date": request["start_date"],
        "end_date": request["end_date"],
        "file_format": "csv",
        "data_kind": "ohlcv",
    })
    link = _request("GET", f"/artifacts/{export['result']['artifact_id']}/download")
    csv = requests.get(link["result"]["url"], timeout=600)
    csv.raise_for_status()
    return pd.read_csv(io.BytesIO(csv.content))


def _tidy(wide: pd.DataFrame, details: list[dict]) -> pd.DataFrame:
    if "timestamp" not in wide:
        raise DataloaderError("No timestamp column in the OHLCV answer")
    stamps = pd.to_datetime(wide["timestamp"], utc=True)
    frames = []
    loaded = [d for d in details if not d.get("error")]
    lower = {str(c).lower(): c for c in wide.columns}
    for detail in loaded:
        ticker, alias = detail["ticker"], detail.get("alias") or ""
        columns = {}
        for field in FIELDS:
            prefixes = [ticker, alias, ticker.replace(".", "_")]
            candidates = [f"{prefix}_{field}" for prefix in prefixes if prefix]
            if len(loaded) == 1:
                candidates.append(field)
            for name in candidates:
                if name in wide.columns or name.lower() in lower:
                    columns[name if name in wide.columns else lower[name.lower()]] = field
                    break
            else:
                raise DataloaderError(f"{ticker}: no {field} column in the answer "
                                      f"(columns {list(wide.columns)[:8]}...)")
        bars = wide[list(columns)].rename(columns=columns)
        bars.insert(0, "ticker", ticker)
        bars.insert(0, "timestamp", stamps)
        frames.append(bars.dropna(subset=["close"]))
    bars = pd.concat(frames, ignore_index=True)
    local = bars["timestamp"].dt.tz_convert("America/New_York")
    bars.insert(1, "date", local.dt.normalize().dt.tz_localize(None))
    return bars.sort_values(["ticker", "timestamp"], ignore_index=True)


def _load_batch(request: dict, batch: int) -> tuple[pd.DataFrame, list[dict], dict]:
    answer = _request("POST", "/fetch-ohlcvs", request)
    details = answer["result"].get("ticker_details") or []
    loaded = [d for d in details if not d.get("error")]
    wide = _bars_of(answer, request, batch) if loaded else pd.DataFrame()
    bars = _tidy(wide, details) if loaded else pd.DataFrame()
    notes = {
        "result_id": answer["result"].get("result_id") or answer.get("result_id"),
        "meta": answer.get("meta"),
        "normalization_warnings": answer.get("normalization_warnings"),
    }
    return bars, details, notes


def _read_cached_bars(path: Path) -> pd.DataFrame:
    # "NA" and "NULL" can be symbols, not missing cells.
    bars = pd.read_csv(path, parse_dates=["date"], dtype={"ticker": str},
                       keep_default_na=False, na_values=[""])
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
    return bars


def _reinvest_dividends(bars: pd.DataFrame, dividends: list[dict]) -> None:
    """Back-adjust OHLC in place, keeping the last price on its original split-adjusted basis.

    Reinvesting D at the ex-date close P buys D/P additional shares. Dividing
    *earlier* prices by 1 + D/P gives the exact gross return (P + D) / P_prev.
    Massive /stocks/v1/dividends includes later splits, even beyond the sample.
    """
    close = bars.set_index("date")["close"]
    cash = pd.Series(0.0, index=close.index)
    seen_events: set[tuple] = set()
    for dividend in dividends:
        ex = pd.to_datetime(dividend.get("ex_dividend_date"), errors="coerce")
        if pd.isna(ex):
            raise DataloaderError("Missing dividend ex-date")
        if ex <= close.index[0] or ex > close.index[-1]:
            continue  # No in-window return straddles this distribution.
        amount = pd.to_numeric(dividend.get("split_adjusted_cash_amount"), errors="coerce")
        if (dividend.get("currency", "USD") != "USD" or not np.isfinite(amount) or amount < 0
                or ex not in close or not np.isfinite(close.at[ex]) or close.at[ex] <= 0):
            # Mark the first price crossing this event. Do not discard years of
            # unrelated returns or assume a foreign-currency payment is in USD.
            if "unpriced_dividend" not in bars:
                bars["unpriced_dividend"] = False
            bars.loc[bars.index[close.index.searchsorted(ex)], "unpriced_dividend"] = True
            continue
        raw_cash = pd.to_numeric(dividend.get("cash_amount"), errors="coerce")
        event_key = (
            ex,
            dividend.get("record_date"),
            dividend.get("pay_date"),
            dividend.get("currency", "USD"),
            dividend.get("distribution_type"),
            round(float(raw_cash), 6) if np.isfinite(raw_cash) else None,
            round(float(amount), 6),
        )
        if event_key in seen_events:
            continue
        seen_events.add(event_key)
        cash.at[ex] += amount
    events = cash[cash > 0]
    ratios = 1.0 + events / close.loc[events.index]
    factors = ratios.reindex(close.index, fill_value=1.0).shift(-1, fill_value=1.0)
    mult = 1.0 / factors.iloc[::-1].cumprod().iloc[::-1].to_numpy()
    for col in ("open", "high", "low", "close"):
        bars[col] = bars[col].to_numpy() * mult


def _massive_direct_bars_one(
    ticker: str,
    start_date: str,
    end_date: str,
    adjust_dividends: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Fetch daily split- and dividend-adjusted bars for one ticker directly from Massive REST."""
    eff_start = max(start_date, MASSIVE_PRICE_CUTOFF)
    if eff_start > end_date:
        return pd.DataFrame(), {"ticker": ticker, "error": {"message": "window before Massive start"}}
    inputs = [ticker, eff_start, end_date, adjust_dividends]
    if adjust_dividends:
        inputs.append(_REINVESTMENT_VERSION)
    cache_key = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()[:16]
    MASSIVE_DIRECT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = MASSIVE_DIRECT_CACHE_DIR / f"{cache_key}.csv.gz"
    meta_path = MASSIVE_DIRECT_CACHE_DIR / f"{cache_key}.json"
    if cache_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("error"):
            return pd.DataFrame(), meta
        return _read_cached_bars(cache_path), meta

    load_dotenv()
    key = os.environ.get("MASSIVE_API_KEY")
    if not key:
        raise DataloaderError("MASSIVE_API_KEY must be set")
    headers = {"Authorization": f"Bearer {key}"}
    url = f"{MASSIVE_ROOT}/v2/aggs/ticker/{urllib.parse.quote(ticker, safe='')}/range/1/day/{eff_start}/{end_date}"
    params: dict | None = {"adjusted": "true", "sort": "asc", "limit": 50000}
    rows: list[dict] = []
    seen: set[str] = set()
    while url:
        if url in seen:
            return pd.DataFrame(), {"ticker": ticker, "error": {"message": "Repeated Massive aggs page"}}
        seen.add(url)
        resp = None
        for attempt in range(4):
            try:
                resp = _HTTP_SESSION.get(url, params=params, headers=headers, timeout=120)
            except requests.RequestException:
                resp = None
            if resp is not None and (resp.status_code not in RETRY_STATUSES or attempt == 3):
                break
            time.sleep(float(resp.headers.get("Retry-After") if resp is not None and resp.headers.get("Retry-After") else 2 * 2**attempt))
        if resp is None or resp.status_code != 200:
            code = resp.status_code if resp is not None else "ERR"
            detail = {"ticker": ticker, "error": {"message": f"Massive aggs HTTP {code}"}}
            return pd.DataFrame(), detail
        payload = resp.json()
        rows.extend(payload.get("results") or [])
        url, params = payload.get("next_url"), None

    if not rows:
        detail = {"ticker": ticker, "error": {"message": "no Massive bars in window"}}
        return pd.DataFrame(), detail

    raw = pd.DataFrame(rows)
    stamps = pd.to_datetime(raw["t"], unit="ms", utc=True)
    local = stamps.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    bars = pd.DataFrame({
        "timestamp": stamps,
        "date": local,
        "ticker": ticker,
        "open": pd.to_numeric(raw["o"], errors="coerce"),
        "high": pd.to_numeric(raw["h"], errors="coerce"),
        "low": pd.to_numeric(raw["l"], errors="coerce"),
        "close": pd.to_numeric(raw["c"], errors="coerce"),
        "volume": pd.to_numeric(raw.get("v", 0.0), errors="coerce"),
    }).dropna(subset=["close"]).drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)

    if bars.empty:
        return bars, {"ticker": ticker, "error": {"message": "No usable Massive closes"}}
    if adjust_dividends:
        d_url: str | None = MASSIVE_ROOT + "/stocks/v1/dividends"
        d_params: dict | None = {
            "ticker": ticker,
            "ex_dividend_date.gte": eff_start,
            "ex_dividend_date.lte": end_date,
            "limit": 1000,
        }
        divs: list[dict] = []
        d_seen: set[str] = set()
        while d_url:
            if d_url in d_seen:
                return pd.DataFrame(), {"ticker": ticker, "error": {"message": "Repeated Massive dividend page"}}
            d_seen.add(d_url)
            d_resp = None
            for attempt in range(4):
                try:
                    d_resp = _HTTP_SESSION.get(d_url, params=d_params, headers=headers, timeout=60)
                except requests.RequestException:
                    d_resp = None
                if d_resp is not None and (d_resp.status_code not in RETRY_STATUSES or attempt == 3):
                    break
                time.sleep(float(d_resp.headers.get("Retry-After") if d_resp is not None and d_resp.headers.get("Retry-After") else 2 * 2**attempt))
            if d_resp is None or d_resp.status_code != 200:
                code = d_resp.status_code if d_resp is not None else "ERR"
                return pd.DataFrame(), {"ticker": ticker, "error": {"message": f"Massive dividends HTTP {code}"}}
            d_payload = d_resp.json()
            divs.extend(d_payload.get("results") or [])
            d_url, d_params = d_payload.get("next_url"), None
        if divs:
            try:
                _reinvest_dividends(bars, divs)
            except DataloaderError as exc:
                return pd.DataFrame(), {"ticker": ticker, "error": {"message": str(exc)}}

    detail = {"ticker": ticker, "data_source": "massive"}
    if adjust_dividends:
        detail["dividend_mode"] = _REINVESTMENT_VERSION
    bars.to_csv(cache_path, index=False, compression={"method": "gzip", "compresslevel": 1})
    meta_path.write_text(json.dumps(detail))
    return bars, detail


def load_ohlcv(
    tickers: list[str],
    start_date: str,
    end_date: str,
    timeframe: str = "1d",
    *,
    adjust_dividends: bool = True,
    identity_date: str | None = None,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Post-2003 daily OHLCV bars for ``tickers`` from QuantX Dataloader or Massive REST."""
    load_dotenv()
    request = {
        "timeframe": timeframe,
        "start_date": start_date,
        "end_date": end_date,
        "source": "massive",
        "adjust_dividends": adjust_dividends,
        "yahoo_backstop": False,
    }
    if identity_date:
        request["identity_date"] = identity_date
    tickers = list(dict.fromkeys(tickers))
    cache_inputs = {**request, "tickers": sorted(tickers)}
    if adjust_dividends:
        cache_inputs["direct_dividends"] = _REINVESTMENT_VERSION
    key = hashlib.sha256(json.dumps(cache_inputs, sort_keys=True).encode()).hexdigest()[:16]
    bars_path, meta_path = CACHE_DIR / f"{key}.csv.gz", CACHE_DIR / f"{key}.json"
    if use_cache and bars_path.exists() and meta_path.exists():
        return _read_cached_bars(bars_path), json.loads(meta_path.read_text())

    frames: list[pd.DataFrame] = []
    details: list[dict] = []
    notes_list: list[dict] = []

    use_dataloader = bool(os.environ.get("DATALOADER_API_KEY") and os.environ.get("MASSIVE_API_KEY"))
    dataloader_ok = False
    if use_dataloader:
        try:
            batches = [tickers[i:i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]
            with ThreadPoolExecutor(MAX_PARALLEL) as pool:
                results = list(pool.map(
                    lambda item: _load_batch({**request, "tickers": item[1]}, item[0]),
                    enumerate(batches),
                ))
            frames = [bars for bars, _, _ in results if not bars.empty]
            details = [detail for _, batch_details, _ in results for detail in batch_details]
            notes_list = [notes for _, _, notes in results]
            dataloader_ok = bool(frames)
        except (DataloaderError, requests.RequestException):
            frames, details, notes_list = [], [], []

    if not dataloader_ok:
        if timeframe != "1d":
            raise DataloaderError("Direct Massive fallback supports only daily bars")
        with ThreadPoolExecutor(min(16, max(1, len(tickers)))) as pool:
            direct = list(pool.map(
                lambda tk: _massive_direct_bars_one(tk, start_date, end_date, adjust_dividends),
                tickers,
            ))
        frames = [b for b, _ in direct if not b.empty]
        details = [d for _, d in direct]

    failed = {d["ticker"]: d["error"].get("message") for d in details if d.get("error")}
    if not frames:
        raise DataloaderError(f"No ticker loaded: {failed}")
    bars = pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"], ignore_index=True)
    meta = {
        "request": request,
        "ticker_details": details,
        "failed": failed,
        "warnings": {d["ticker"]: d["warnings"] for d in details if d.get("warnings")},
        "non_massive_source": {
            d["ticker"]: d["data_source"]
            for d in details
            if d.get("data_source") not in (None, "massive")
        },
        "batches": notes_list,
    }
    if use_cache and not failed and not meta["non_massive_source"]:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        bars.to_csv(bars_path, index=False)
        meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return bars, meta


def monthly_returns_from_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Month-end to month-end simple returns from daily bars (one column per ticker)."""
    if bars.empty:
        return pd.DataFrame()
    closes = bars.pivot_table(index="date", columns="ticker", values="close", aggfunc="last")
    if closes.empty:
        return pd.DataFrame()
    month_end = closes.groupby(closes.index.to_period("M")).last()
    month_end = month_end.where(np.isfinite(month_end) & (month_end > 0))
    calendar = pd.period_range(month_end.index.min(), month_end.index.max(), freq="M")
    month_end = month_end.reindex(calendar)
    returns = month_end.pct_change(fill_method=None)
    if "unpriced_dividend" in bars:
        affected = bars.loc[bars["unpriced_dividend"].eq(True), ["date", "ticker"]]
        for date, ticker in affected.itertuples(index=False):
            returns.at[date.to_period("M"), ticker] = np.nan
    returns.index = returns.index.to_timestamp("M")
    return returns.iloc[1:]


def load_monthly_returns(
    tickers: list[str],
    start_date: str,
    end_date: str,
    identity_date: str,
    *,
    chunk_size: int = 60,
    allow_pre2003_backfill: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Monthly total returns (dividend-adjusted closes) for many tickers.

    Post-2003-09-10 daily bars come from Massive (via QuantX Dataloader or direct
    Massive REST). When ``allow_pre2003_backfill`` is True and ``start_date < 2003-09-10``,
    earlier months are loaded from the Limex internal market database; monthly returns
    are kept strictly within each source to avoid cross-source price-level discontinuities.
    """
    tickers = list(dict.fromkeys(tickers))
    MONTHLY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    sources: dict[str, str] = {}
    failed: dict[str, str] = {}
    backfill = bool(allow_pre2003_backfill and start_date < MASSIVE_PRICE_CUTOFF)
    start_ts, end_ts = pd.Timestamp(start_date), pd.Timestamp(end_date)
    massive_start = max(start_date, MASSIVE_PRICE_CUTOFF)
    for start in range(0, len(tickers), chunk_size):
        chunk = tickers[start:start + chunk_size]
        inputs = ["limex_v1", chunk, start_date, end_date, identity_date, backfill]
        if massive_start <= end_date:
            inputs.append(_REINVESTMENT_VERSION)
        if backfill:
            inputs.append(_extract_signature())
        key = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()[:16]
        ret_path = MONTHLY_CACHE_DIR / f"{key}.csv.gz"
        meta_path = MONTHLY_CACHE_DIR / f"{key}.json"
        if ret_path.exists() and meta_path.exists():
            returns = pd.read_csv(ret_path, index_col=0, parse_dates=True)
            meta = json.loads(meta_path.read_text())
        else:
            bars, raw_meta = pd.DataFrame(), {"ticker_details": [], "failed": {}}
            if massive_start <= end_date:
                try:
                    bars, raw_meta = load_ohlcv(
                        chunk, massive_start, end_date, "1d", identity_date=identity_date,
                        use_cache=len(chunk) <= BATCH_SIZE,
                    )
                except DataloaderError as exc:
                    raw_meta["failed"] = {t: str(exc) for t in chunk}
            non_massive = sorted(d["ticker"] for d in raw_meta["ticker_details"]
                                 if not d.get("error") and d.get("data_source") != "massive")
            if non_massive:
                bars = bars[~bars["ticker"].isin(non_massive)] if not bars.empty else bars
                raw_meta["failed"].update({tk: "non-massive data_source rejected" for tk in non_massive})
            returns = monthly_returns_from_bars(bars)
            chunk_sources = {d["ticker"]: d.get("data_source") for d in raw_meta["ticker_details"]
                             if not d.get("error") and d.get("data_source") == "massive"}
            chunk_failed = dict(raw_meta.get("failed", {}))

            if backfill:
                early_cutoff = pd.Timestamp("2004-06-30")
                eligible = []
                for tk in chunk:
                    if tk not in returns.columns or not returns[tk].notna().any():
                        eligible.append(tk)
                    elif returns[tk].first_valid_index() <= early_cutoff:
                        eligible.append(tk)
                if eligible:
                    pre_ret = load_limex_pre2003_returns(eligible)
                    if not pre_ret.empty:
                        pre_ret = pre_ret[
                            (pre_ret.index >= start_ts)
                            & (pre_ret.index <= min(end_ts, pd.Timestamp("2003-09-30")))
                        ]
                        if not pre_ret.empty:
                            returns = pre_ret.combine_first(returns) if not returns.empty else pre_ret
                            for tk in pre_ret.columns:
                                if pre_ret[tk].notna().any():
                                    chunk_sources[tk] = (
                                        "limex_db+massive" if tk in chunk_sources else "limex_db"
                                    )

            meta = {"sources": chunk_sources, "failed": chunk_failed}
            # Don't promote a failed request (even with usable early history)
            # into an apparently complete monthly cache hit on subsequent runs.
            if not chunk_failed and not returns.empty:
                returns.to_csv(ret_path)
                meta_path.write_text(json.dumps(meta, default=str))
        if not returns.empty:
            # Month labels can extend beyond a mid-month request, including on legacy cache hits.
            frames.append(returns.loc[start_ts:end_ts])
        sources.update(meta["sources"])
        failed.update(meta["failed"])
    panel = pd.concat(frames, axis=1) if frames else pd.DataFrame()
    return panel.sort_index(), {"sources": sources, "failed": failed}


# ---------------------------------------------------------------------------
# Massive reference universe
# ---------------------------------------------------------------------------
def _massive_get_all(path: str, params: dict) -> list[dict]:
    """All pages of a Massive REST list endpoint (follows ``next_url``)."""
    load_dotenv()
    key = os.environ.get("MASSIVE_API_KEY")
    if not key:
        raise DataloaderError("MASSIVE_API_KEY must be set")
    headers = {"Authorization": f"Bearer {key}"}
    url, query, seen, rows = MASSIVE_ROOT + path, dict(params), set(), []
    while url:
        if url in seen:
            raise DataloaderError(f"Massive {path}: repeated page")
        seen.add(url)
        for attempt in range(4):
            response = requests.get(url, params=query, headers=headers, timeout=120)
            if response.status_code not in RETRY_STATUSES or attempt == 3:
                break
            time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
        if response.status_code != 200:
            raise DataloaderError(f"Massive {path}: HTTP {response.status_code} {response.text[:200]}")
        payload = response.json()
        rows.extend(payload.get("results") or [])
        url, query = payload.get("next_url"), None
    return rows


def load_common_stock_universe(as_of: str) -> pd.DataFrame:
    """U.S. common stocks (Massive type ``CS``) listed on ``as_of`` (point in time)."""
    REFERENCE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = REFERENCE_CACHE_DIR / f"cs_{as_of}.json"
    if path.exists():
        rows = json.loads(path.read_text())
    else:
        rows = _massive_get_all("/v3/reference/tickers", {
            "market": "stocks", "type": "CS", "date": as_of, "limit": 1000})
        path.write_text(json.dumps(rows))
    universe = pd.DataFrame(rows)
    if universe.empty:
        raise DataloaderError(f"empty common-stock universe on {as_of}")
    universe = universe[universe["locale"] == "us"]
    return universe.drop_duplicates("ticker").reset_index(drop=True)


def load_point_in_time_universe(as_of_dates: list[str]) -> pd.DataFrame:
    """Union of the U.S. common-stock lists on several dates, including later delistings."""
    frames = []
    for as_of in sorted(as_of_dates):
        snap = load_common_stock_universe(as_of)[["ticker", "name"]].copy()
        snap["identity_date"] = as_of
        frames.append(snap)
    universe = pd.concat(frames, ignore_index=True)
    universe = universe.sort_values("identity_date").drop_duplicates("ticker", keep="last")
    return universe.reset_index(drop=True)


def load_universe_monthly_returns(
    universe: pd.DataFrame,
    start_date: str,
    end_date: str,
    *,
    allow_pre2003_backfill: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Peer-stock returns on the same dividend basis as Berkshire's holdings."""
    frames, sources, failed = [], {}, {}
    for identity_date, group in universe.groupby("identity_date"):
        returns, meta = load_monthly_returns(
            sorted(group["ticker"]), start_date, end_date, identity_date,
            allow_pre2003_backfill=allow_pre2003_backfill,
        )
        frames.append(returns)
        sources.update(meta["sources"])
        failed.update(meta["failed"])
    panel = pd.concat(frames, axis=1)
    panel = panel.loc[:, ~panel.columns.duplicated()]
    return panel.sort_index(), {"sources": sources, "failed": failed}


# ---------------------------------------------------------------------------
# Factor returns: Kenneth French Data Library + AQR (BAB, QMJ)
# ---------------------------------------------------------------------------
AQR_ROOT = "https://www.aqr.com/-/media/AQR/Documents/Insights/Data-Sets/"
AQR_FILES = {
    "BAB": "Betting-Against-Beta-Equity-Factors-Monthly.xlsx",
    "QMJ": "Quality-Minus-Junk-Factors-Monthly.xlsx",
}
AQR_HEADER_ROW = 18

FRENCH_ROOT = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_FILES = {
    "FF3": "F-F_Research_Data_Factors_CSV.zip",
    "MOM": "F-F_Momentum_Factor_CSV.zip",
}


def _aqr_workbook(name: str) -> Path:
    AQR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = AQR_CACHE_DIR / AQR_FILES[name]
    if not path.exists():
        response = requests.get(AQR_ROOT + AQR_FILES[name], headers={"User-Agent": "Mozilla/5.0"},
                                timeout=300)
        response.raise_for_status()
        if not response.content.startswith(b"PK"):
            raise DataloaderError(f"AQR {name}: response is not an xlsx workbook")
        path.write_bytes(response.content)
    return path


def _aqr_sheet(path: Path, sheet: str, column: str) -> pd.Series:
    frame = pd.read_excel(path, sheet_name=sheet, header=AQR_HEADER_ROW)
    if "DATE" not in frame.columns or column not in frame.columns:
        raise DataloaderError(f"AQR sheet {sheet}: columns {list(frame.columns)[:6]} lack DATE/{column}")
    frame = frame.dropna(subset=["DATE"])
    dates = pd.to_datetime(frame["DATE"], format="%m/%d/%Y", errors="coerce")
    series = pd.Series(pd.to_numeric(frame[column], errors="coerce").to_numpy(), index=dates)
    series = series[series.index.notna()].dropna()
    series.index = series.index.to_period("M").to_timestamp("M")
    return series


def load_aqr_factors() -> pd.DataFrame:
    """Monthly U.S. factor returns from AQR's published data sets (decimal returns)."""
    qmj_path, bab_path = _aqr_workbook("QMJ"), _aqr_workbook("BAB")
    factors = pd.DataFrame({
        "MKT": _aqr_sheet(qmj_path, "MKT", "USA"),
        "SMB": _aqr_sheet(qmj_path, "SMB", "USA"),
        "HML": _aqr_sheet(qmj_path, "HML FF", "USA"),
        "UMD": _aqr_sheet(qmj_path, "UMD", "USA"),
        "BAB": _aqr_sheet(bab_path, "BAB Factors", "USA"),
        "QMJ": _aqr_sheet(qmj_path, "QMJ Factors", "USA"),
        "RF": _aqr_sheet(qmj_path, "RF", "Risk Free Rate"),
    })
    if factors.empty or factors["MKT"].abs().max() > 1.0:
        raise DataloaderError("AQR factors empty or not in decimal units")
    return factors.sort_index()


def _french_csv(name: str) -> pd.DataFrame:
    FRENCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = FRENCH_CACHE_DIR / FRENCH_FILES[name]
    if not path.exists():
        resp = requests.get(
            FRENCH_ROOT + FRENCH_FILES[name],
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=120,
        )
        resp.raise_for_status()
        path.write_bytes(resp.content)
    with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as zf:
        txt = zf.read(zf.namelist()[0]).decode("latin-1")
    rows, cols = [], None
    for ln in txt.splitlines():
        s = ln.strip()
        if cols is None and ("Mkt-RF" in s or "Mom" in s):
            cols = [c.strip() for c in s.split(",") if c.strip()]
            continue
        if cols is not None:
            parts = [p.strip() for p in s.split(",")]
            if len(parts) == len(cols) + 1 and len(parts[0]) == 6 and parts[0].isdigit():
                rows.append(parts)
            elif rows and (not s or not parts[0].isdigit()):
                break
    if not rows:
        raise DataloaderError(f"Ken French {name}: failed to parse monthly table")
    df = pd.DataFrame(rows, columns=["date"] + cols)
    df.index = pd.to_datetime(df["date"], format="%Y%m") + pd.offsets.MonthEnd(0)
    return df.drop(columns=["date"]).astype(float) / 100.0


def load_french_factors() -> pd.DataFrame:
    """Monthly U.S. Fama-French + Momentum factors from Ken French's website (decimal)."""
    ff3 = _french_csv("FF3")
    mom = _french_csv("MOM")
    return pd.DataFrame({
        "MKT": ff3["Mkt-RF"],
        "SMB": ff3["SMB"],
        "HML": ff3["HML"],
        "UMD": mom.iloc[:, 0],
        "RF": ff3["RF"],
    }).sort_index()


def load_paper_factors() -> pd.DataFrame:
    """Monthly U.S. factors matching Section 1 of the paper (Ken French + AQR BAB/QMJ)."""
    kf = load_french_factors()
    aqr = load_aqr_factors()
    factors = pd.DataFrame({
        "MKT": kf["MKT"],
        "SMB": kf["SMB"],
        "HML": kf["HML"],
        "UMD": kf["UMD"],
        "BAB": aqr["BAB"],
        "QMJ": aqr["QMJ"],
        "RF": kf["RF"],
    })
    if factors.empty or factors["MKT"].abs().max() > 1.0:
        raise DataloaderError("Combined French + AQR factors empty or not in decimal units")
    return factors.sort_index()


# ---------------------------------------------------------------------------
# SEC EDGAR & Massive 13F holdings + approved document downloader
# ---------------------------------------------------------------------------
BRK_CIK = "0001067983"
SEC_USER_AGENT = "Research replication quantcode@limex.com"
SEC_MIN_INTERVAL = 0.22
EDGAR_LAST_PERIOD = pd.Timestamp("2013-03-31")
MASSIVE_THOUSANDS_BEFORE = pd.Timestamp("2023-01-03")
MASSIVE_PARALLEL = 4
F13_RETRY_STATUSES = {429, 500, 502, 503, 504}
COLUMNS = ["period", "issuer", "title_of_class", "cusip", "shares", "value_usd", "source"]
NON_COMMON = re.compile(
    r"\b(PFD|PREF|PREFERRED|NOTES?|NTS?|DEB|DEBS|DBCV|SDCV|CV|CONV|BONDS?|WTS?|WARRANTS?|"
    r"RIGHTS?|RTS|PUT|CALL|UNITS?|CVA|PVD|FD)\b", re.IGNORECASE)

APPROVED_DOCUMENT_HOSTS = (
    "www.sec.gov",
    "data.sec.gov",
    "www.aqr.com",
    "www.berkshirehathaway.com",
    "mba.tuck.dartmouth.edu",
    "theoraclesclassroom.com",
)

_last_sec_request = 0.0


def _f13_cache_path(url: str, params: dict | None, suffix: str) -> Path:
    key = url + json.dumps(params or {}, sort_keys=True)
    return F13_CACHE_DIR / f"{hashlib.sha1(key.encode()).hexdigest()[:20]}{suffix}"


def _get(url: str, params: dict | None = None, headers: dict | None = None,
         sec: bool = False) -> requests.Response:
    global _last_sec_request
    for attempt in range(4):
        if sec:
            wait = SEC_MIN_INTERVAL - (time.monotonic() - _last_sec_request)
            if wait > 0:
                time.sleep(wait)
            _last_sec_request = time.monotonic()
        response = requests.get(url, params=params, headers=headers, timeout=120)
        if response.status_code not in F13_RETRY_STATUSES or attempt == 3:
            break
        time.sleep(float(response.headers.get("Retry-After") or 2 * 2**attempt))
    if response.status_code != 200:
        raise Holdings13FError(f"GET {url}: HTTP {response.status_code} {response.text[:200]}")
    return response


def _download(url: str, sec: bool = False, binary: bool = False) -> str | bytes:
    """Cached download of a public document from an approved primary host."""
    host = urllib.parse.urlparse(url).netloc
    if host not in APPROVED_DOCUMENT_HOSTS:
        raise UnapprovedSourceError(f"{host} is not an approved data source")
    path = _f13_cache_path(url, None, ".bin" if binary else ".txt")
    if path.exists():
        return path.read_bytes() if binary else path.read_text(encoding="utf-8")
    F13_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    response = _get(url, headers={"User-Agent": SEC_USER_AGENT}, sec=sec)
    if binary:
        path.write_bytes(response.content)
        return response.content
    text = response.content.decode(response.encoding or "latin-1", errors="replace")
    path.write_text(text, encoding="utf-8")
    return text


def _f13_massive_get_all(path: str, params: dict) -> list[dict]:
    cache = _f13_cache_path(MASSIVE_ROOT + path, params, ".json")
    if cache.exists():
        return json.loads(cache.read_text())
    load_dotenv()
    key = os.environ.get("MASSIVE_API_KEY")
    if not key:
        raise Holdings13FError("MASSIVE_API_KEY must be set")
    headers = {"Authorization": f"Bearer {key}"}
    url, query, seen, rows = MASSIVE_ROOT + path, dict(params), set(), []
    while url:
        if url in seen:
            raise Holdings13FError(f"Massive {path}: repeated page")
        seen.add(url)
        payload = _get(url, params=query, headers=headers).json()
        rows.extend(payload.get("results") or [])
        url, query = payload.get("next_url"), None
    F13_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rows))
    return rows


def _number(token: str) -> float:
    return float(token.replace(",", "").replace("$", ""))


def _cusip_check_digit(base: str) -> str:
    total = 0
    for i, char in enumerate(base):
        value = int(char) if char.isdigit() else ord(char) - 55 if char.isalpha() else \
            {"*": 36, "@": 37, "#": 38}[char]
        if i % 2:
            value *= 2
        total += value // 10 + value % 10
    return str((10 - total % 10) % 10)


def _clean_cusip(raw: str | None) -> str | None:
    if raw is None:
        return None
    cusip = re.sub(r"[^0-9A-Z]", "", str(raw).upper())
    if len(cusip) == 9 and _cusip_check_digit(cusip[:8]) == cusip[8]:
        return cusip
    if len(cusip) == 10:
        fixes = {cusip[:i] + cusip[i + 1:] for i in range(10)}
        fixes = {c for c in fixes if _cusip_check_digit(c[:8]) == c[8]}
        if len(fixes) == 1:
            return fixes.pop()
    return None


def _is_common(title: str, sh_prn: str | None = None, put_call: str | None = None) -> bool:
    # Optional fields missing from individual Massive rows become NaN in a mixed table.
    if (pd.notna(put_call) and put_call.strip()) or (pd.notna(sh_prn) and sh_prn.strip().upper() == "PRN"):
        return False
    return not NON_COMMON.search(title if pd.notna(title) else "")


def _quarter_end(ts: pd.Timestamp) -> bool:
    return ts == ts + pd.offsets.QuarterEnd(0)


def _edgar_filings() -> pd.DataFrame:
    base = "https://data.sec.gov/submissions/"
    root = json.loads(_download(f"{base}CIK{BRK_CIK}.json", sec=True))
    pages = [root["filings"]["recent"]]
    pages += [json.loads(_download(base + f["name"], sec=True)) for f in root["filings"]["files"]]
    filings = pd.concat([pd.DataFrame({k: page[k] for k in (
        "accessionNumber", "form", "filingDate", "reportDate")}) for page in pages])
    filings = filings[filings["form"].isin(["13F-HR", "13F-HR/A"])].rename(columns={
        "accessionNumber": "accession", "filingDate": "filing_date", "reportDate": "period"})
    filings["period"] = pd.to_datetime(filings["period"])
    filings["filing_date"] = pd.to_datetime(filings["filing_date"])
    return filings.sort_values(["filing_date", "accession"]).reset_index(drop=True)


def _edgar_text(accession: str) -> str:
    url = (f"https://www.sec.gov/Archives/edgar/data/{int(BRK_CIK)}/"
           f"{accession.replace('-', '')}/{accession}.txt")
    return _download(url, sec=True)


def _amendment_type(text: str) -> str | None:
    xml = re.search(r"<(?:\w+:)?amendmentType>\s*([^<]+?)\s*<", text)
    if xml:
        return xml.group(1).upper()
    head = text[:20000]
    if re.search(r"\[\s*[xX]\s*\]\s*is\s+a\s+restatement", head):
        return "RESTATEMENT"
    if re.search(r"\[\s*[xX]\s*\]\s*adds\s+new\s+holdings", head):
        return "NEW HOLDINGS"
    return None


def _reported_total(text: str) -> float | None:
    match = (re.search(r"<(?:\w+:)?tableValueTotal>\s*([\d,]+)", text)
             or re.search(r"Information\s+Table\s+Value\s+Total:?\s*\$?\s*([\d,]+)", text, re.I))
    return _number(match.group(1)) if match else None


def _parse_xml_table(text: str) -> list[dict]:
    rows = []
    for block in re.findall(r"<(?:\w+:)?infoTable>(.*?)</(?:\w+:)?infoTable>", text, re.S):
        def tag(name: str, block: str = block) -> str | None:
            match = re.search(rf"<(?:\w+:)?{name}>\s*([^<]*?)\s*</", block)
            return html.unescape(match.group(1)) if match else None
        rows.append({"issuer": tag("nameOfIssuer"), "title_of_class": tag("titleOfClass"),
                     "cusip_raw": tag("cusip"), "value_k": _number(tag("value")),
                     "shares": _number(tag("sshPrnamt")), "sh_prn": tag("sshPrnamtType"),
                     "put_call": tag("putCall")})
    return rows


_NUM = r"\d{1,3}(?:,\d{3})+|\d+"
_CUSIP_ROW = re.compile(
    rf"^(?P<pre>.*?)\s(?P<cusip>[0-9A-Z][0-9]{{2}}[0-9A-Za-z]{{3,4}}\s{{0,2}}[0-9A-Za-z]{{2}}\s{{0,2}}[0-9A-Za-z])\s+\$?\s*"
    rf"(?P<value>{_NUM})\s+(?P<shares>{_NUM})(?![\d,])(?P<rest>.*)$")
_CONT_ROW = re.compile(
    rf"^(?P<pre>[^\d$]*?)\s{{2,}}\$?\s*(?P<value>{_NUM})\s+(?P<shares>{_NUM})(?![\d,])(?P<rest>.*)$")
_TITLE_ONLY = re.compile(r"^(COM|CL|CLASS|SHS|SH|SPON|SPONSORED|ADR|ORD|COMMON|CAP|PFD|PREF|NOTE|UNIT|WT)\b",
                         re.I)


def _split_name_title(pre: str, pending: list[str]) -> tuple[str, str]:
    chunks = [c for c in re.split(r"\s{2,}", pre.strip()) if c]
    if len(chunks) > 1:
        return " ".join(pending + chunks[:-1]), chunks[-1]
    if chunks and pending and _TITLE_ONLY.match(chunks[0]):
        return " ".join(pending), chunks[0]
    parts = (chunks[0] if chunks else "").rsplit(" ", 1)
    name, title = (parts[0], parts[1]) if len(parts) == 2 else (parts[0], "")
    return " ".join(pending + [name]), title


def _extend_issuer(rows: list[dict], current: dict, extra: str) -> None:
    current["issuer"] = f"{current['issuer']} {extra}"
    for row in rows:
        if row["cusip_raw"] == current["cusip_raw"]:
            row["issuer"] = current["issuer"]


def _parse_text_table(text: str) -> list[dict]:
    rows, pending, current, after_row = [], [], None, False
    shares_end = name_indent = pending_indent = 0
    for raw in text.replace("\r", "").split("\n"):
        line = raw.rstrip()
        match = _CUSIP_ROW.match(line)
        if match and (len(re.findall(r"\d", match["cusip"])) < 4
                      or not (re.search(r"[A-Za-z]", match["pre"]) or pending)):
            match = None
        if match:
            name, title = _split_name_title(match["pre"], pending)
            name_indent = pending_indent if pending else len(line) - len(line.lstrip())
            current = {"issuer": name.strip(), "title_of_class": title,
                       "cusip_raw": match["cusip"].upper()}
            shares_end = match.end("shares")
            pending = []
        else:
            match = _CONT_ROW.match(line) if current else None
            if (match is None or abs(match.end("shares") - shares_end) > 4
                    or re.search(r"\s{3,}", match["pre"].strip())):
                stripped = re.sub(r"\s{3,}[\d,\s]+$", "", line.strip())
                appended = False
                if (not stripped or "<" in stripped or stripped.startswith(("-", "=", "$"))
                        or re.search(r"TOTAL|Column|Issuer|CUSIP", stripped, re.I)
                        or re.search(r"\d{3}", stripped)):
                    pending = []
                    if re.search(r"TOTAL", stripped, re.I):
                        current = None
                elif len(stripped) < 40 and re.search(r"[A-Za-z]{2,}", stripped):
                    indent = len(line) - len(line.lstrip())
                    if after_row and not pending and indent > name_indent:
                        _extend_issuer(rows, current, stripped)
                        appended = True
                    else:
                        pending_indent = indent if not pending else pending_indent
                        pending.append(stripped)
                after_row = appended
                continue
            if match["pre"].strip():
                _extend_issuer(rows, current, match["pre"].strip())
        rest, after_row = match["rest"], True
        rows.append({**current, "value_k": _number(match["value"]), "shares": _number(match["shares"]),
                     "sh_prn": "PRN" if re.search(r"\bPRN\b", rest) else "SH",
                     "put_call": (re.search(r"\b(PUT|CALL)\b", rest, re.I) or [None])[0]})
    return rows


def _parse_filing(accession: str) -> tuple[list[dict], str | None]:
    text = _edgar_text(accession)
    rows = _parse_xml_table(text) if re.search(r"<(?:\w+:)?infoTable>", text) else _parse_text_table(text)
    total = _reported_total(text)
    parsed = sum(r["value_k"] for r in rows)
    if not rows:
        print(f"[brk_13f] note: {accession} has no information table (cover pages only)")
    elif total and abs(parsed - total) > 0.005 * total + 2:
        print(f"[brk_13f] warning: {accession} parsed {parsed:,.0f}k vs reported total {total:,.0f}k")
    return rows, _amendment_type(text)


def _row_key(row: dict) -> tuple:
    return (_clean_cusip(row["cusip_raw"]) or row["cusip_raw"], row["shares"], row["value_k"])


def _combine_period(filings: list[dict]) -> list[dict]:
    state: list[dict] = []
    for filing in filings:
        rows = filing["rows"]
        if not rows:
            continue
        total = sum(r["value_k"] for r in rows)
        current = sum(r["value_k"] for r in state)
        if filing["form"] == "13F-HR" or (filing["amendment"] == "RESTATEMENT" and total >= 0.5 * current):
            state = list(rows)
        elif filing["amendment"] == "RESTATEMENT":
            replaced = {_row_key(r)[0] for r in rows}
            state = [r for r in state if _row_key(r)[0] not in replaced] + list(rows)
        else:
            seen: dict[tuple, int] = {}
            for row in state:
                seen[_row_key(row)] = seen.get(_row_key(row), 0) + 1
            for row in rows:
                key = _row_key(row)
                if seen.get(key, 0) > 0:
                    seen[key] -= 1
                else:
                    state.append(row)
    return state


def _clean_issuer(name: str) -> str:
    name = re.sub(r"\.{2,}", " ", name or "")
    name = re.sub(r"(\w)- (\w)", r"\1\2", name)
    return re.sub(r"\s+", " ", name).strip(" .")


def _aggregate(rows: list[dict], period: pd.Timestamp, source: str) -> pd.DataFrame:
    frame = pd.DataFrame([r for r in rows if _is_common(r["title_of_class"], r["sh_prn"], r["put_call"])])
    if frame.empty:
        return pd.DataFrame(columns=COLUMNS + ["cusip_raw"])
    frame["cusip"] = frame["cusip_raw"].map(_clean_cusip)
    frame["issuer"] = frame["issuer"].map(_clean_issuer)
    frame["key"] = frame["cusip"].fillna("NAME:" + frame["issuer"].str.upper())
    grouped = frame.groupby("key", sort=False).agg(
        issuer=("issuer", "first"), title_of_class=("title_of_class", "first"),
        cusip=("cusip", "first"), cusip_raw=("cusip_raw", "first"), shares=("shares", "sum"),
        value_k=("value_k", "sum"))
    grouped["value_usd"] = grouped.pop("value_k") * 1000.0
    grouped["period"], grouped["source"] = period, source
    return grouped.reset_index(drop=True)[COLUMNS + ["cusip_raw"]]


def _edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def _repair_cusips(holdings: pd.DataFrame) -> pd.DataFrame:
    def stem(name: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", name.upper())[:5]

    valid = holdings.dropna(subset=["cusip"])
    by_stem: dict[str, set[str]] = {}
    for name, cusip in zip(valid["issuer"], valid["cusip"]):
        by_stem.setdefault(stem(name), set()).add(cusip)
    holdings = holdings.copy()
    for index in holdings.index[holdings["cusip"].isna() & holdings["cusip_raw"].notna()]:
        raw = re.sub(r"[^0-9A-Z]", "", str(holdings.at[index, "cusip_raw"]).upper())
        distance = {c: _edit_distance(raw, c) for c in by_stem.get(stem(holdings.at[index, "issuer"]), set())}
        best = sorted(c for c, d in distance.items() if d <= 2 and d == min(distance.values()))
        if len(best) == 1:
            holdings.at[index, "cusip"] = best[0]
    return holdings


def _edgar_period_filings(filings: pd.DataFrame, period: pd.Timestamp) -> list[dict]:
    out = []
    for row in filings[filings["period"] == period].itertuples(index=False):
        rows, amendment = _parse_filing(row.accession)
        if row.filing_date >= MASSIVE_THOUSANDS_BEFORE:
            rows = [{**r, "value_k": r["value_k"] / 1000.0} for r in rows]
        out.append({"accession": row.accession, "form": row.form, "filing_date": row.filing_date,
                    "amendment": amendment, "rows": rows})
    return out


def _massive_period_filings(end_period: pd.Timestamp) -> dict[pd.Timestamp, list[dict]]:
    lte = (end_period + pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    raw = pd.DataFrame(_f13_massive_get_all("/stocks/filings/vX/13-F", {
        "filer_cik": BRK_CIK, "filing_date.lte": lte, "limit": 1000, "sort": "filing_date.asc"}))
    if raw.empty:
        return {}
    raw = raw[raw["market_value"].fillna(0) > 0].copy()
    raw["period"] = pd.to_datetime(raw["period"])
    raw["filing_date"] = pd.to_datetime(raw["filing_date"])
    raw = raw[raw["period"] <= end_period]
    out: dict[pd.Timestamp, list[dict]] = {}
    for (period, filing_date, accession, form), group in raw.groupby(
            ["period", "filing_date", "accession_number", "form_type"], sort=True):
        scale = 1.0 if filing_date < MASSIVE_THOUSANDS_BEFORE else 1e-3
        rows = [{"issuer": r.issuer_name, "title_of_class": r.title_of_class, "cusip_raw": r.cusip,
                 "value_k": float(r.market_value) * scale, "shares": float(r.shares_or_principal_amount),
                 "sh_prn": r.shares_or_principal_type, "put_call": getattr(r, "put_call", None)}
                for r in group.itertuples(index=False)]
        amendment = _amendment_type(_edgar_text(accession)) if form != "13F-HR" else None
        out.setdefault(period, []).append({"accession": accession, "form": form, "filing_date": filing_date,
                                           "amendment": amendment, "rows": rows})
    return out


def _validate(holdings: pd.DataFrame) -> None:
    if holdings.empty:
        raise Holdings13FError("no holdings loaded")
    if not (holdings["value_usd"] > 0).all() or not (holdings["shares"] > 0).all():
        bad = holdings[(holdings["value_usd"] <= 0) | (holdings["shares"] <= 0)]
        raise Holdings13FError(f"non-positive values or shares:\n{bad.head()}")
    if not holdings["period"].map(_quarter_end).all():
        raise Holdings13FError("holdings periods must be calendar quarter-ends")
    if holdings.duplicated(["period", "cusip", "issuer"]).any():
        raise Holdings13FError("duplicate (period, security) rows")


def load_13f_holdings(end_period: str = "2017-03-31") -> pd.DataFrame:
    """Berkshire Hathaway's common-stock 13F holdings at each quarter-end up to ``end_period``."""
    end = pd.Timestamp(end_period)
    frames = []
    massive = _massive_period_filings(end) if end > EDGAR_LAST_PERIOD else {}
    for period in sorted(massive):
        if period > EDGAR_LAST_PERIOD:
            frames.append(_aggregate(_combine_period(massive[period]), period, "massive_13f"))
    edgar = _edgar_filings()
    edgar = edgar[edgar["period"] <= end]
    covered = {f["period"].iloc[0] for f in frames if not f.empty}
    for period in sorted(edgar["period"].unique()):
        if period in covered:
            continue
        rows = _combine_period(_edgar_period_filings(edgar, period))
        frames.append(_aggregate(rows, period, "edgar_13f"))
    frames = [f for f in frames if not f.empty]
    if not frames:
        raise Holdings13FError(f"No common-stock holdings through {end_period}")
    holdings = pd.concat(frames, ignore_index=True)
    holdings = _repair_cusips(holdings)
    key = holdings["cusip"].fillna("NAME:" + holdings["issuer"].str.upper())
    holdings = holdings.groupby([holdings["period"], key], sort=False).agg(
        issuer=("issuer", "first"), title_of_class=("title_of_class", "first"), cusip=("cusip", "first"),
        shares=("shares", "sum"), value_usd=("value_usd", "sum"), source=("source", "first")).reset_index(0)
    holdings = holdings.astype({"shares": float, "value_usd": float})
    holdings["cusip"] = holdings["cusip"].astype(object).where(holdings["cusip"].notna(), None)
    holdings = holdings.sort_values(["period", "value_usd"], ascending=[True, False]).reset_index(drop=True)
    _validate(holdings)
    return holdings[COLUMNS]


REFERENCE_START = pd.Timestamp("2003-09-30")
_WHEN_ISSUED = re.compile(r"[a-z]|\.(WD|WI)$")


def _pick_ticker(results: list[dict]) -> dict | None:
    results = [r for r in results if r.get("market") == "stocks" and not _WHEN_ISSUED.search(r["ticker"])]
    if not results:
        return None
    rank = {"CS": 0, "ADRC": 1}
    return min(results, key=lambda r: (rank.get(r.get("type"), 2), len(r["ticker"]), r["ticker"]))


def _cusip_ticker(cusip: str, last_period: pd.Timestamp) -> tuple[str, str] | None:
    date = max(last_period, REFERENCE_START).strftime("%Y-%m-%d")
    hit = _pick_ticker(_f13_massive_get_all("/v3/reference/tickers", {"cusip": cusip, "date": date, "limit": 1000}))
    if hit:
        return hit["ticker"], date
    hit = _pick_ticker(_f13_massive_get_all("/v3/reference/tickers", {"cusip": cusip, "limit": 1000}))
    if hit:
        return hit["ticker"], hit["last_updated_utc"][:10]
    hit = _pick_ticker(_f13_massive_get_all("/v3/reference/tickers", {"cusip": cusip, "active": "false",
                                                                      "limit": 1000}))
    if hit and hit.get("delisted_utc"):
        identity = pd.Timestamp(hit["delisted_utc"][:10]) - pd.offsets.BDay(1)
        return hit["ticker"], identity.strftime("%Y-%m-%d")
    return None


_MANUAL_CUSIPS: dict[str, tuple[str, str, str] | None] = {
    "949740104": ("WFC", "2003-09-30", "WELLS FARGO"),
    "902973106": ("USB", "2003-09-30", "U.S. BANCORP"),
    "22160Q102": ("COST", "2003-09-30", "COSTCO"),
    "895953107": ("YUM", "2003-09-30", "YUM"),
    "882848104": ("TXU", "2003-09-30", "TXU"),
    "26483B106": ("RHD", "2003-09-30", "DONNELLEY"),
    "G4776G101": ("IR", "2008-06-30", "INGERSOLL"),
}
_MANUAL_ISSUERS: list[tuple[str, tuple[str, str, str] | None]] = [
    (r"NUCOR", ("NUE", "2005-06-30", "NUCOR")),
    (r"COX COMMUNICATIONS", ("COX", "2004-06-30", "COX COMMUNICATIONS")),
    (r"BANK ONE", ("ONE", "2004-03-31", "BANK ONE")),
    (r"SUPERIOR INDUSTRIES", ("SUP", "2005-06-30", "SUPERIOR INDUSTRIES")),
    (r"AMERADA HESS", ("AHC", "2004-06-30", "AMERADA HESS")),
    (r"INTERPUBLIC", ("IPG", "2005-06-30", "INTERPUBLIC")),
    (r"KNIGHT-RIDDER", ("KRI", "2005-06-30", "KNIGHT")),
    (r"MEDIA GENERAL", ("MEG", "2010-06-30", "MEDIA GENERAL")),
    (r"SAFECO", ("SAF", "2007-06-29", "SAFECO")),
    (r"WASHINGTON POST", ("WPO", "2005-06-30", "WASHINGTON POST")),
    (r"WOOLWORTH", ("FL", "2010-06-30", "FOOT LOCKER")),
    (r"ALUMINUM COMPANY OF AMERICA", ("AA", "2010-06-30", "ALCOA INC")),
    (r"CLEVELAND-CLIFFS", ("CLF", "2010-06-30", "CLIFFS")),
    (r"GATX", ("GMT", "2005-06-30", "GATX")),
    (r"EXXON", ("XOM", "2005-06-30", "EXXON")),
    (r"COCA-COLA", ("KO", "2005-06-30", "COCA-COLA")),
    (r"FEDERAL HOME LOAN MORTGAGE|FREDDIE MAC", ("FRE", "2004-06-30", "FREDDIE MAC")),
    (r"GILLETTE", ("G", "2004-12-31", "GILLETTE")),
    (r"GENERAL DYNAMICS", ("GD", "2005-06-30", "GENERAL DYNAMICS")),
    (r"AMERICAN EXPRESS", ("AXP", "2005-06-30", "AMERICAN EXPRESS")),
    (r"GANNETT", ("GCI", "2005-06-30", "GANNETT")),
    (r"PNC BANK", ("PNC", "2005-06-30", "PNC")),
    (r"WALT DISNEY", ("DIS", "2005-06-30", "DISNEY")),
    (r"MCDONALD", ("MCD", "2005-06-30", "MCDONALDS")),
    (r"TRAVELERS GROUP", ("C", "2005-06-30", "CITIGROUP")),
    # Pre-Nov-1998 Wells Fargo was acquired by Norwest (today's WFC); left unmapped
    (r"WELLS FARGO", None),
    (r"AFFILIATED PUBLICATIONS|AMERICAN BROADCASTING|GEICO|GOVERNMENT EMPLOYEES|GENERAL FOODS|"
     r"HANDY & HARMAN|KAISER ALUMINUM|OGILVY|NATIONAL DETROIT|NATIONAL STUDENT|PINKERTON|"
     r"R\. ?J\. REYNOLDS|TIMES MIRROR|ARCATA|CRUM & FORSTER|TIME, INC|NORTHWEST INDUSTRIES|BEATRICE|"
     r"CAPITAL CITIES|LEAR SIEGLER|GUINNESS", None),
]


def _verified(identity: tuple[str, str, str] | None) -> tuple[str, str] | None:
    if identity is None:
        return None
    ticker, date, keyword = identity
    results = _f13_massive_get_all("/v3/reference/tickers", {"ticker": ticker, "date": date}) or \
        _f13_massive_get_all("/v3/reference/tickers", {"ticker": ticker, "date": date, "active": "false"})
    if not any(keyword in (r.get("name") or "").upper() for r in results):
        print(f"[brk_13f] warning: {ticker} on {date} is not '{keyword}' in Massive; left unmapped")
        return None
    return ticker, date


def _manual_issuer(issuer: str) -> tuple[str, str] | None:
    for pattern, identity in _MANUAL_ISSUERS:
        if re.search(pattern, issuer.upper()):
            return _verified(identity)
    return None


def _print_coverage(mapped: pd.DataFrame) -> None:
    value = mapped.groupby("period")["value_usd"].sum()
    covered = mapped[mapped["ticker"].notna()].groupby("period")["value_usd"].sum()
    table = pd.DataFrame({"holdings": mapped.groupby("period").size(), "value_bn": value / 1e9,
                          "mapped_share": (covered.reindex(value.index).fillna(0.0) / value).round(3)})
    print("[brk_13f] ticker coverage per period (share of value_usd with a ticker):")
    print(table.to_string())


def map_holdings_to_tickers(holdings: pd.DataFrame) -> pd.DataFrame:
    """Add ``ticker`` and ``identity_date`` ('YYYY-MM-DD') to ``load_13f_holdings`` output."""
    if holdings.empty:
        raise Holdings13FError("no holdings to map")
    last_held = holdings.dropna(subset=["cusip"]).groupby("cusip")["period"].max()

    def lookup(item: tuple[str, pd.Timestamp]) -> tuple[str, str] | None:
        cusip, last = item
        return _verified(_MANUAL_CUSIPS[cusip]) if cusip in _MANUAL_CUSIPS else _cusip_ticker(cusip, last)

    with ThreadPoolExecutor(MASSIVE_PARALLEL) as pool:
        by_cusip = dict(zip(last_held.index, pool.map(lookup, last_held.items())))
    by_issuer = {name: _manual_issuer(name) for name in holdings["issuer"].unique()}
    identities = [by_cusip.get(cusip) if cusip is not None else None for cusip in holdings["cusip"]]
    identities = [found or (by_issuer[name] if cusip is None or by_cusip.get(cusip) is None else None)
                  for found, name, cusip in zip(identities, holdings["issuer"], holdings["cusip"])]
    mapped = holdings.copy()
    mapped["ticker"] = [i[0] if i else None for i in identities]
    mapped["identity_date"] = [i[1] if i else None for i in identities]
    if mapped["ticker"].isna().all():
        raise Holdings13FError("no holding could be mapped to a ticker")
    if mapped["ticker"].notna().ne(mapped["identity_date"].notna()).any():
        raise Holdings13FError("ticker and identity_date must be set together")
    _print_coverage(mapped)
    return mapped


# ---------------------------------------------------------------------------
# Berkshire Hathaway annual reports: balance sheets (FY1976-FY2016) and float
# ---------------------------------------------------------------------------
EDGAR_UA = "Research replication quantcode@limex.com"
BROWSER_UA = "Mozilla/5.0 (research replication; quantcode@limex.com)"
OLD_CIK = "0000109694"
NEW_CIK = "0001067983"

_EDGAR_LOCK = threading.Lock()
_EDGAR_LAST = [0.0]
_EDGAR_MIN_INTERVAL = 0.25


def _rep_cache_path(url: str) -> Path:
    name = re.sub(r"^https?://", "", url)
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return REPORTS_CACHE_DIR / "raw" / name[-180:]


def _fetch(url: str) -> bytes:
    host = urllib.parse.urlparse(url).netloc
    if host not in APPROVED_DOCUMENT_HOSTS:
        raise UnapprovedSourceError(f"{host} is not an approved data source")
    path = _rep_cache_path(url)
    if path.exists() and path.stat().st_size > 0:
        return path.read_bytes()
    is_sec = "sec.gov" in url
    headers = {"User-Agent": EDGAR_UA if is_sec else BROWSER_UA}
    if is_sec:
        with _EDGAR_LOCK:
            wait = _EDGAR_MIN_INTERVAL - (time.monotonic() - _EDGAR_LAST[0])
            if wait > 0:
                time.sleep(wait)
            _EDGAR_LAST[0] = time.monotonic()
    resp = requests.get(url, headers=headers, timeout=120)
    resp.raise_for_status()
    if not resp.content:
        raise requests.HTTPError(f"Empty response body from {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    return resp.content


def _html_text(raw: bytes) -> str:
    return BeautifulSoup(raw.decode("cp1252", errors="replace"), "html.parser").get_text()


def _pdf_pages(url: str) -> list[str]:
    txt_path = _rep_cache_path(url).with_suffix(".pages.json")
    if txt_path.exists():
        return json.loads(txt_path.read_text())
    reader = PdfReader(io.BytesIO(_fetch(url)))
    pages = [(p.extract_text() or "") for p in reader.pages]
    txt_path.write_text(json.dumps(pages))
    return pages


def _num(s: str) -> float:
    s = s.strip().replace("$", "").replace(",", "").replace(" ", "")
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    if s in {"-", "—", "–", ""}:
        return 0.0
    val = float(s)
    return -val if neg else val


def _require(match: re.Match | None, what: str, doc: str) -> re.Match:
    if match is None:
        raise ReportExtractionError(f"Anchor not found: {what} in {doc}")
    return match


def _check_range(value: float, lo: float, hi: float, what: str) -> float:
    if not (lo <= value <= hi):
        raise ReportExtractionError(f"Implausible {what}: {value} not in [{lo}, {hi}]")
    return value


def _cached_frame(name: str, build) -> pd.DataFrame:
    path = REPORTS_CACHE_DIR / "parsed" / f"{name}.csv"
    if path.exists():
        return pd.read_csv(path)
    df = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def _edgar_10k_index() -> dict[int, tuple[str, str, str]]:
    out: dict[int, tuple[str, str, str]] = {}
    for cik in (OLD_CIK, NEW_CIK):
        sub = json.loads(_fetch(f"https://data.sec.gov/submissions/CIK{cik}.json"))
        blocks = [sub["filings"]["recent"]]
        blocks += [json.loads(_fetch(f"https://data.sec.gov/submissions/{f['name']}")) for f in sub["filings"]["files"]]
        for blk in blocks:
            for form, rep, acc, doc in zip(blk["form"], blk["reportDate"], blk["accessionNumber"], blk["primaryDocument"]):
                if form == "10-K" and rep.endswith("12-31"):
                    out.setdefault(int(rep[:4]), (cik, acc, doc))
    return out


def _html_to_lines(raw: str) -> str:
    if not re.search(r"<(html|table|div|p)\b", raw[:200_000], re.I):
        return raw
    soup = BeautifulSoup(raw, "html.parser")
    for tr in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        tr.replace_with(" ".join(c for c in cells if c) + "\n")
    text = soup.get_text("\n").replace("\xa0", " ")
    return re.sub(r"[ \t]+", " ", text)


def _edgar_10k_text(fiscal_year: int) -> tuple[str, str]:
    cik, acc, doc = _edgar_10k_index()[fiscal_year]
    folder = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}"
    url = f"{folder}/{doc}" if fiscal_year >= 2002 and doc else f"{folder}/{acc}.txt"
    txt_path = _rep_cache_path(url).with_suffix(".txt.lines")
    if txt_path.exists():
        return txt_path.read_text(), f"EDGAR 10-K FY{fiscal_year} {acc}"
    raw = _fetch(url).decode("cp1252", errors="replace")
    if url.endswith(".txt"):
        docs = re.findall(r"<DOCUMENT>(.*?)</DOCUMENT>", raw, re.S) or [raw]
        docs = [d for d in docs if not re.search(r"<TYPE>(EX-27|GRAPHIC|ZIP|EX-101|XML)", d[:300])]
        text = "\n".join(_html_to_lines(d) for d in docs)
    else:
        text = _html_to_lines(raw)
    txt_path.write_text(text)
    return text, f"EDGAR 10-K FY{fiscal_year} {acc}"


_TRAIL_NUM = re.compile(r"\s*(\$?\s*(?:\(\s*[\d,]+(?:\.\d+)?\s*\)|\d[\d,]*(?:\.\d+)?|—|--))\s*$")
_APOS = r"\S{0,3}"
_BS_THREE_COLUMNS = {2005: ((2005, 2005, 2004), 1), 2006: ((2006, 2005, 2005), 0)}


def _split_row(line: str, max_vals: int = 3) -> tuple[str, list[float]]:
    s = re.sub(r"(?:\s?\.){2,}", " ", line).strip()
    vals: list[float] = []
    while len(vals) < max_vals:
        m = _TRAIL_NUM.search(s)
        if not m or (m.start() > 0 and not s[m.start() - 1].isspace() and s[m.start()] not in " $"):
            break
        vals.insert(0, _num(m.group(1).replace("—", "-").replace("--", "-")))
        s = s[: m.start()].rstrip()
    return s.strip(" .:$"), vals


def _balance_sheet_block(text: str, fy: int, doc: str) -> tuple[str, float]:
    for m in re.finditer(r"(?im)^\s*CONSOLIDATED\s+BALANCE\s+SHEETS?\s*$", text):
        head = text[m.start(): m.start() + 1500]
        if re.search(r"(?i)\n\s*(Insurance and Other:\s*\n\s*)?(Cash and cash equivalents|Cash and cash equivalents and U\.S\. Treasury Bills:?)\b", head) \
                and re.search(rf"\b{fy}\*?\s+{fy - 1}\b", head):
            end = re.search(r"(?im)^\s*CONSOLIDATED\s+STATEMENTS?\s+OF\s+(EARNINGS|INCOME|OPERATIONS)\s*$", text[m.start():])
            block = text[m.start(): m.start() + (end.start() if end else 15_000)]
            scale = 1e-3 if re.search(r"(?i)in thousands", head[:600]) else 1.0
            return block, scale
    raise ReportExtractionError(f"Consolidated balance sheet for {fy} not found in {doc}")


def _parse_balance_sheet(fy: int, prior_column: bool = False) -> dict:
    text, doc = _edgar_10k_text(fy)
    block, scale = _balance_sheet_block(text, fy, doc)
    years, col = _BS_THREE_COLUMNS.get(fy, ((fy, fy - 1), 0))
    if prior_column:
        if len(years) != 2:
            raise ValueError(f"Prior column not supported for FY{fy}")
        col = 1
    if len(years) == 3 and not re.search(r"\s+".join(map(str, years)), block[:800]):
        raise ReportExtractionError(f"Expected column header {years} in FY{fy} balance sheet, {doc}")
    lines = [ln for ln in block.splitlines() if ln.strip()]
    parsed = [(_split_row(ln), "$" in ln) for ln in lines]
    rows = [(lab, [vals[col]]) for (lab, vals), _ in parsed if len(vals) == len(years)]
    dollar_totals = [vals[col] for (lab, vals), has_d in parsed if lab == "" and len(vals) == len(years) and has_d]
    if len(dollar_totals) < 2:
        raise ReportExtractionError(f"Total assets rows not found in {doc}")
    total_assets, total_le = dollar_totals[0] * scale, dollar_totals[-1] * scale
    if abs(total_assets - total_le) > 1:
        raise ReportExtractionError(f"Assets {total_assets} != liabilities+equity {total_le} in {doc}")

    def pick(pattern: str, required: bool = True, total: bool = False) -> float:
        hits = [vals[0] * scale for lab, vals in rows if re.search(pattern, lab, re.I)]
        if not hits:
            if required:
                raise ReportExtractionError(f"Anchor {pattern!r} not found in FY{fy} balance sheet, {doc}")
            return float("nan")
        return float(sum(hits)) if total else hits[0]

    equity = pick(rf"^Berkshire Hathaway shareholders{_APOS} equity$", required=False)
    if pd.isna(equity):
        equity = pick(rf"^Total shareholders{_APOS} equity$")
    minority = pick(rf"^(Minority shareholders{_APOS} interests?|Noncontrolling interests)$", required=False)
    minority = 0.0 if pd.isna(minority) else minority
    liabilities = pick(r"^Total liabilities$", required=False)
    liab_src = "'Total liabilities' row"
    if pd.isna(liabilities):
        idx = next((i for i, (lab, _) in enumerate(rows) if re.match(r"(?i)^Minority shareholders", lab)), None)
        if idx is None or rows[idx - 1][0] != "":
            raise ReportExtractionError(f"Liabilities subtotal not found in {doc}")
        liabilities = rows[idx - 1][1][0] * scale
        liab_src = "unlabelled liabilities subtotal above minority interests"
    cash = pick(r"^(Cash and cash equivalents|U\.S\. Treasury Bills)$", total=True)
    debt = pick(r"^(Notes payable and other borrowings|Borrowings under investment agreements and other debt)$", total=True)
    deferred = pick(r"^Income taxes(, principally deferred)?$", required=False)
    check = liabilities + minority + equity
    if abs(check - total_assets) / total_assets > 0.02:
        raise ReportExtractionError(f"FY{fy}: assets {total_assets} vs liab+minority+equity {check} in {doc}")
    return {
        "fiscal_year": fy - 1 if prior_column else fy,
        "total_assets_musd": total_assets,
        "total_liabilities_musd": liabilities,
        "shareholders_equity_musd": equity,
        "minority_musd": minority,
        "cash_musd": cash,
        "debt_musd": debt,
        "deferred_taxes_musd": deferred,
        "source": f"{doc}, consolidated balance sheet{' (prior-year column)' if prior_column else ''}; liabilities = {liab_src}",
    }


_SHARES_SENTENCE = (r"equivalent Class A common stock basis,? there (?:are|were) ([\d,]+) shares outstanding "
                    r"(?:at|as of) December 31, {fy}\b")


def _shares_a_equiv(fy: int) -> tuple[float, float, float, str]:
    text, doc = _edgar_10k_text(fy)
    flat = re.sub(r"\s+", " ", text)
    if fy >= 1996:
        m = _require(re.search(_SHARES_SENTENCE.format(fy=fy), flat, re.I), "class A equivalent shares sentence", doc)
        shares = _num(m.group(1))
        a_sh = float("nan")
        b_post = float("nan")
        row = re.search(rf"Balance (?:at )?December 31, {fy} ((?:\(?\s?[\d,]+\s?\)? ?)+)", flat)
        if fy >= 2002 and row:
            nums = [_num(x) for x in re.findall(r"\(\s?[\d,]+\s?\)|[\d,]{3,}", row.group(1))]
            if len(nums) in (2, 6):
                a, bsh = (nums[0], nums[1]) if len(nums) == 2 else (nums[2], nums[5])
                ratio = 1500.0 if bsh > 1e8 else 30.0
                recomputed = a + bsh / ratio
                if abs(recomputed - shares) > 2:
                    raise ReportExtractionError(f"FY{fy} shares {shares} != A + B/ratio {recomputed} in {doc}")
                a_sh = a
                b_post = bsh if ratio == 1500.0 else bsh * 50.0
        else:
            ma = re.search(r"Class A Common Stock[^0-9]{0,60}?\$5 par value[\s.\-–]*([\d,]+)\s+shares", flat, re.I)
            mb = re.search(r"Class B Common Stock[^0-9]{0,60}?\$0\.1667 par value[\s.\-–]*([\d,]+)\s+shares", flat, re.I)
            if ma and mb:
                a_raw, b_pre = _num(ma.group(1)), _num(mb.group(1))
                b_post = b_pre * 50.0
                a_sh = a_raw
            else:
                block, _ = _balance_sheet_block(text, fy, doc)
                flat_bs = re.sub(r"\s+", " ", block)
                mb2 = re.search(r"Class B[^;]{0,120}?issued\s+([\d,]+)\s+shares", flat_bs, re.I)
                if mb2:
                    b_pre = _num(mb2.group(1))
                    b_post = b_pre * 50.0
                    a_sh = shares - b_pre / 30.0
        return shares, a_sh, b_post, f"{doc}, 'equivalent Class A common stock basis' sentence"
    block, _ = _balance_sheet_block(text, fy, doc)
    flat_bs = re.sub(r"\s+", " ", block)
    issued = _require(re.search(r"Issued ([\d,]+) shares", flat_bs), "issued shares", doc)
    treas = _require(re.search(rf"\(([\d,]+) shares(?: in {fy})?[;)]", flat_bs), "treasury shares", doc)
    sh = _num(issued.group(1)) - _num(treas.group(1))
    return sh, sh, 0.0, f"{doc}, balance sheet issued less treasury shares"


def _deferred_tax_ppe_2011() -> float:
    text, doc = _edgar_10k_text(2011)
    m = _require(
        re.search(
            r"Deferred tax liabilities:.{0,400}?Property,\s*plant\s+and\s+equipment\s+([\d,]+)\s+([\d,]+)",
            text,
            re.S | re.I,
        ),
        "2011 PP&E deferred tax liability (Note 15)",
        doc,
    )
    return _num(m.group(1))


def _xbrl_fy_value(facts: dict, tag: str, fy: int) -> float:
    units = facts["facts"]["us-gaap"].get(tag, {}).get("units", {}).get("USD", [])
    vals = {u["val"] for u in units if u.get("end") == f"{fy}-12-31" and u.get("form") == "10-K"
            and u.get("fy") == fy and u.get("fp") == "FY"}
    if not vals:
        return float("nan")
    if len({round(v / 1e6) for v in vals}) > 1:
        raise ReportExtractionError(f"Conflicting XBRL values for {tag} FY{fy}: {sorted(vals)}")
    return vals.pop() / 1e6


def _xbrl_cross_check(rec: dict, facts: dict) -> None:
    fy = rec["fiscal_year"]
    pairs = {"total_assets_musd": "Assets", "total_liabilities_musd": "Liabilities",
             "shareholders_equity_musd": "StockholdersEquity"}
    for col, tag in pairs.items():
        x = _xbrl_fy_value(facts, tag, fy)
        if pd.isna(x):
            raise ReportExtractionError(f"XBRL fact {tag} missing for FY{fy}")
        if abs(x - rec[col]) > 0.005 * abs(x):
            raise ReportExtractionError(f"FY{fy} {col}: 10-K text {rec[col]} vs XBRL {tag} {x}")


def _shares_1992() -> tuple[float, str]:
    text, doc = _edgar_10k_text(1993)
    flat = re.sub(r"\s+", " ", _balance_sheet_block(text, 1993, doc)[0])
    issued = _require(re.search(r"Issued [\d,]+ shares in 1993; ([\d,]+) shares in 1992", flat), "1992 issued shares", doc)
    treas = _require(re.search(r"\([\d,]+ shares in 1993; ([\d,]+) shares in 1992\)", flat), "1992 treasury shares", doc)
    return _num(issued.group(1)) - _num(treas.group(1)), f"{doc}, balance sheet issued less treasury shares (1992 column)"


_BS_COLUMNS = [
    "fiscal_year", "total_assets_musd", "total_liabilities_musd", "shareholders_equity_musd",
    "cash_musd", "debt_musd", "shares_a_equiv", "shares_a", "shares_b_post_split",
    "deferred_taxes_musd", "deferred_taxes_ppe_musd", "source",
]

_PRE1992_EBOOK_URL = "https://theoraclesclassroom.com/wp-content/uploads/2021/04/ebook-charts.pdf"
_PRE1992_AR_1985_URL = "https://theoraclesclassroom.com/wp-content/uploads/2019/09/1985-Berkshire-AR.pdf"
_PRE1992_AR_1986_URL = "https://theoraclesclassroom.com/wp-content/uploads/2019/09/1986-Berkshire-AR.pdf"
_PRE1992_10K_1988_URL = "https://theoraclesclassroom.com/wp-content/uploads/2019/09/1988-Berkshire-10K.pdf"
_PRE1992_10K_1991_URL = "https://theoraclesclassroom.com/wp-content/uploads/2019/09/1991-Berkshire-10K.pdf"


def _extract_pdf_row_nums(text: str, label_pattern: str, expected: int) -> list[float]:
    m = re.search(label_pattern, text, re.I)
    if not m:
        raise ReportExtractionError(f"Pattern {label_pattern!r} not found in pre-1992 PDF")
    tail = text[m.end():m.end() + 500]
    nums: list[float] = []
    for tok in re.findall(r"\(\s*[\d,]+(?:\.\d+)?\s*\)|[\d,]+(?:\.\d+)?", tail):
        neg = tok.startswith("(") and tok.endswith(")")
        val = float(tok.strip("() ").replace(",", ""))
        nums.append(-val if neg else val)
        if len(nums) == expected:
            break
    if len(nums) != expected:
        raise ReportExtractionError(f"Pattern {label_pattern!r}: expected {expected} numbers, got {len(nums)}")
    return nums


def _parse_1990_1991_from_1991_10k(rd91: PdfReader) -> dict[int, dict]:
    """Parse exact audited FY1991 and FY1990 Consolidated Balance Sheets from 1991 Form 10-K (p. 100)."""
    bs91 = rd91.pages[99].extract_text() or ""
    if "CONSOLIDATED BALANCE SHEETS" not in bs91.upper() or "14,461,902" not in bs91:
        raise ReportExtractionError("FY1991/1990 Consolidated Balance Sheet not found on p. 100 of 1991 Form 10-K")
    iss = float(_require(re.search(r"issued\s+([\d,]+)\s+shares", bs91, re.I), "1991 issued shares", "1991-10K").group(1).replace(",", ""))
    trs = float(_require(re.search(r"\(([\d,]+)\s+shares\)", bs91, re.I), "1991 treasury shares", "1991-10K").group(1).replace(",", ""))
    sh_exact = iss - trs  # 1,375,202 - 228,761 = 1,146,441

    # Extract the 1991 and 1990 audited column blocks explicitly anchored on the page
    m91 = _require(re.search(r"\b1991\s+\$\s*([\d,]+).+?\$14,461,902(.+?)\b1990\b", bs91, re.S), "1991 BS column", "1991-10K")
    m90 = _require(re.search(r"\b1990\s+\$\s*([\d,]+).+?\$10,670,423(.+?)\$14,461,902", bs91, re.S), "1990 BS column", "1991-10K")
    cash91_k = _num(m91.group(1))
    cash90_k = _num(m90.group(1))
    # Liabilities & Equity block numbers in each column: [Losses, Unearned, Savings, AP, Taxes, Debt, TotalLiab, Minority, ...]
    le91 = [_num(x) for x in re.findall(r"[\d,]{5,}", m91.group(2))]
    le90 = [_num(x) for x in re.findall(r"[\d,]{5,}", m90.group(2))]
    # Cross-check exact accounting identities from page 100
    ta91_k, tl91_k, eq91_k, debt91_k, dtl91_k = 14_461_902.0, le91[6], le91[-1], le91[5], le91[4]
    ta90_k, tl90_k, eq90_k, debt90_k, dtl90_k = 10_670_423.0, le90[6], le90[-1], le90[5], le90[4]
    if abs(tl91_k - 6_964_802.0) > 5 or abs(eq91_k - 7_379_918.0) > 5:
        raise ReportExtractionError(f"FY1991 parsed totals mismatch: TL={tl91_k}, Eq={eq91_k}")
    if abs(tl90_k - 5_289_793.0) > 5 or abs(eq90_k - 5_287_454.0) > 5:
        raise ReportExtractionError(f"FY1990 parsed totals mismatch: TL={tl90_k}, Eq={eq90_k}")

    return {
        1990: {
            "fiscal_year": 1990,
            "total_assets_musd": ta90_k / 1e3,
            "total_liabilities_musd": tl90_k / 1e3,
            "shareholders_equity_musd": eq90_k / 1e3,
            "cash_musd": cash90_k / 1e3,
            "debt_musd": debt90_k / 1e3,
            "shares_a_equiv": sh_exact,
            "shares_a": sh_exact,
            "shares_b_post_split": 0.0,
            "deferred_taxes_musd": dtl90_k / 1e3,
            "source": "1991 Form 10-K Consolidated Balance Sheet (p. 100, audited FY1990 column)",
        },
        1991: {
            "fiscal_year": 1991,
            "total_assets_musd": ta91_k / 1e3,
            "total_liabilities_musd": tl91_k / 1e3,
            "shareholders_equity_musd": eq91_k / 1e3,
            "cash_musd": cash91_k / 1e3,
            "debt_musd": debt91_k / 1e3,
            "shares_a_equiv": sh_exact,
            "shares_a": sh_exact,
            "shares_b_post_split": 0.0,
            "deferred_taxes_musd": dtl91_k / 1e3,
            "source": "1991 Form 10-K Consolidated Balance Sheet (p. 100, audited FY1991 column)",
        },
    }


def _load_pre1992_balance_sheets() -> dict[int, dict]:
    """Parse FY1976-FY1991 accounts from historical compilations and archived filings.

    Sources:
    - ``ebook-charts.pdf`` Table 4.43 (FY1976-FY1984): consolidated balance sheets.
    - ``1985-Berkshire-AR.pdf`` Note 18, p. 42 (FY1985): exact pro forma consolidated balance
      sheet giving effect to the Jan 1986 Capital Cities/ABC and Scott Fetzer acquisitions, as
      specified in Appendix A of Frazzini, Kabiller and Pedersen (2018).
    - ``1986-Berkshire-AR.pdf`` p. 27 (FY1986): audited consolidated balance sheet.
    - ``1988-Berkshire-10K.pdf`` p. 69 (FY1987* restated per Note 1(b) matching Appendix A, and FY1988).
    - ``ebook-charts.pdf`` Tables 5.41/5.46/5.48/5.51/5.54 + ``1991-Berkshire-10K.pdf`` p. 26 (FY1989).
    - ``1991-Berkshire-10K.pdf`` p. 100 (FY1990 and FY1991): exact audited consolidated balance sheets.
    """
    ebook_bytes = _download(_PRE1992_EBOOK_URL, binary=True)
    rd_eb = PdfReader(io.BytesIO(ebook_bytes))
    p26 = rd_eb.pages[25].extract_text() or ""
    p27 = rd_eb.pages[26].extract_text() or ""
    p28 = rd_eb.pages[27].extract_text() or ""
    p42 = rd_eb.pages[41].extract_text() or ""
    p48 = rd_eb.pages[47].extract_text() or ""
    p49 = rd_eb.pages[48].extract_text() or ""
    p51 = rd_eb.pages[50].extract_text() or ""
    p53 = rd_eb.pages[52].extract_text() or ""

    col_idx_43 = {1984: 0, 1983: 1, 1982: 2, 1981: 4, 1980: 5, 1979: 6, 1978: 7, 1977: 8, 1976: 10}
    cash_43 = _extract_pdf_row_nums(p26, r"Current assets\s+Cash", 13)
    inv_cash_43 = _extract_pdf_row_nums(p26, r"approximates market", 9)
    ta_43 = _extract_pdf_row_nums(p27, r"Total assets", 13)
    dtl_43 = _extract_pdf_row_nums(p28, r"Income taxes\s*-\s*deferred", 13)
    debt_43 = _extract_pdf_row_nums(p28, r"Total financial debt", 13)
    liab_43 = _extract_pdf_row_nums(p28, r"Total liabilities\b", 13)
    sh_43 = _extract_pdf_row_nums(p28, r"Shares outstanding \(000's\)", 13)
    eq_43 = _extract_pdf_row_nums(p28, r"Total stockholders' equity", 13)

    rows: dict[int, dict] = {}
    for fy, ci in col_idx_43.items():
        cash_k = cash_43[ci] + (inv_cash_43[ci] if ci < len(inv_cash_43) else 0.0)
        rows[fy] = {
            "fiscal_year": fy,
            "total_assets_musd": ta_43[ci] / 1e3,
            "total_liabilities_musd": liab_43[ci] / 1e3,
            "shareholders_equity_musd": eq_43[ci] / 1e3,
            "cash_musd": cash_k / 1e3,
            "debt_musd": debt_43[ci] / 1e3,
            "shares_a_equiv": sh_43[ci] * 1e3,
            "shares_a": sh_43[ci] * 1e3,
            "shares_b_post_split": 0.0,
            "deferred_taxes_musd": dtl_43[ci] / 1e3,
            "source": f"Berkshire Annual Reports 1976-1984 (ebook-charts.pdf Table 4.43, FY{fy}); "
                      "cash = Cash + Invested cash/U.S. T-Bills",
        }

    # Verify availability of scanned 1985 and 1986 Annual Reports (image-only PDFs)
    _download(_PRE1992_AR_1985_URL, binary=True)
    _download(_PRE1992_AR_1986_URL, binary=True)

    # FY1985: exact pro forma condensed consolidated balance sheet from 1985 Annual Report,
    # Note 18, p. 42 (explicitly cited in Appendix A of Frazzini, Kabiller & Pedersen, 2018);
    # shares = 1,146,909 from p. 26 Statements of Earnings / 1986 AR p. 27 (1,375,183 - 228,274).
    rows[1985] = {
        "fiscal_year": 1985,
        "total_assets_musd": 3_486.580,
        "total_liabilities_musd": 1_459.628,
        "shareholders_equity_musd": 1_992.592,
        "cash_musd": 247.498,
        "debt_musd": 157.195,
        "shares_a_equiv": 1_146_909.0,
        "shares_a": 1_146_909.0,
        "shares_b_post_split": 0.0,
        "deferred_taxes_musd": 326.114,
        "source": "1985 Berkshire Annual Report Note 18 pro forma consolidated balance sheet (p. 42, "
                  "Appendix A adjustment for Jan 1986 CapCities/ABC & Scott Fetzer closings); "
                  "minority = $34.360M; shares = 1,146,909",
    }

    # FY1986: exact audited Consolidated Balance Sheet from 1986 Annual Report, p. 27;
    # identity: 2,020.569 (liab) + 43.289 (minority) + 2,377.797 (equity) = 4,441.655 (assets).
    rows[1986] = {
        "fiscal_year": 1986,
        "total_assets_musd": 4_441.655,
        "total_liabilities_musd": 2_020.569,
        "shareholders_equity_musd": 2_377.797,
        "cash_musd": 292.473,
        "debt_musd": 94.923,
        "shares_a_equiv": 1_146_909.0,
        "shares_a": 1_146_909.0,
        "shares_b_post_split": 0.0,
        "deferred_taxes_musd": 414.275,
        "source": "1986 Berkshire Annual Report audited Consolidated Balance Sheet (p. 27); "
                  "minority = $43.289M; shares = 1,375,183 - 228,274 = 1,146,909",
    }

    # Table 5.41 columns (10 cols, $ thousands): [1994..1985] -> 1989=5, 1988=6, 1987=7
    col_idx_541 = {1989: 5, 1988: 6, 1987: 7}
    ta_541 = _extract_pdf_row_nums(p42, r"Year-end data:\s*Total assets", 10)
    debt_541 = _extract_pdf_row_nums(p42, r"agreements and other debt2", 10)
    eq_541 = _extract_pdf_row_nums(p42, r"Shareholders[\u2019'] equity", 10)
    bvps_541 = _extract_pdf_row_nums(p42, r"outstanding share", 10)

    # 1988 Form 10-K (p. 69): exact Consolidated Balance Sheet for FY1988 and restated FY1987* (Note 1(b))
    b1988 = _download(_PRE1992_10K_1988_URL, binary=True)
    rd88 = PdfReader(io.BytesIO(b1988))
    bs88 = rd88.pages[68].extract_text() or ""
    m88_blk = _require(re.search(r"1988\s+1987\*(.+)$", bs88, re.S), "1988/1987 balance sheet numbers", "1988-10K")
    toks88 = [float(x.replace(",", "")) for x in re.findall(r"[\d,]{4,}", m88_blk.group(1))]
    cash88_k, cash87_k = toks88[0], toks88[1]
    ta88_k = float(_require(re.search(r"\$(6,816,848)\s+\$(5,863,235)", bs88), "1988/1987 TA", "1988-10K").group(1).replace(",", ""))
    ta87_k = 5_863_235.0
    tl_pair = _require(re.search(r"(3,340,344)\s+(2,964,450)", bs88), "1988/1987 TL", "1988-10K")
    tl88_k, tl87_k = float(tl_pair.group(1).replace(",", "")), float(tl_pair.group(2).replace(",", ""))
    dt_pair = _require(re.search(r"(598,905)\s+(506,499)", bs88), "1988/1987 income taxes", "1988-10K")
    dt88_k, dt87_k = float(dt_pair.group(1).replace(",", "")), float(dt_pair.group(2).replace(",", ""))
    sh_iss_88 = float(_require(re.search(r"issued\s+([\d,]+)\s+shares", bs88, re.I), "1988 issued", "1988-10K").group(1).replace(",", ""))
    m_tr88 = _require(re.search(r"1988\s*-\s*([\d,]+)\s+shares,\s*1987\s*-\s*([\d,]+)\s+shares", bs88), "1988/1987 treasury", "1988-10K")
    sh88 = sh_iss_88 - float(m_tr88.group(1).replace(",", ""))
    sh87 = sh_iss_88 - float(m_tr88.group(2).replace(",", ""))

    rows[1987] = {
        "fiscal_year": 1987,
        "total_assets_musd": ta87_k / 1e3,
        "total_liabilities_musd": tl87_k / 1e3,
        "shareholders_equity_musd": eq_541[col_idx_541[1987]] / 1e3,
        "cash_musd": cash87_k / 1e3,
        "debt_musd": debt_541[col_idx_541[1987]] / 1e3,
        "shares_a_equiv": sh87,
        "shares_a": sh87,
        "shares_b_post_split": 0.0,
        "deferred_taxes_musd": dt87_k / 1e3,
        "source": "1988 Form 10-K Consolidated Balance Sheet (FY1987* restated per Note 1(b), matching Appendix A)",
    }
    rows[1988] = {
        "fiscal_year": 1988,
        "total_assets_musd": ta88_k / 1e3,
        "total_liabilities_musd": tl88_k / 1e3,
        "shareholders_equity_musd": eq_541[col_idx_541[1988]] / 1e3,
        "cash_musd": cash88_k / 1e3,
        "debt_musd": debt_541[col_idx_541[1988]] / 1e3,
        "shares_a_equiv": sh88,
        "shares_a": sh88,
        "shares_b_post_split": 0.0,
        "deferred_taxes_musd": dt88_k / 1e3,
        "source": "1988 Form 10-K Consolidated Balance Sheet",
    }

    # 1991 Form 10-K: exact FY1989 ending cash (p. 26 Cash Flows) and audited FY1990 & FY1991 BS (p. 100)
    b1991 = _download(_PRE1992_10K_1991_URL, binary=True)
    rd91 = PdfReader(io.BytesIO(b1991))
    cf91 = rd91.pages[25].extract_text() or ""
    m_c89 = _require(re.search(r"265[\.,]081\s+\$\s*(205[\.,]127)", cf91), "1989 ending cash", "1991-10K")
    cash89_k = float(m_c89.group(1).replace(".", "").replace(",", ""))

    l_ins_89 = _extract_pdf_row_nums(p48, r"Income taxes, principally deferred", 16)[8 + 5]
    l_mpr_89 = _extract_pdf_row_nums(p49, r"Total liabilities", 8)[5]
    l_fin_89 = _extract_pdf_row_nums(p51, r"Income taxes", 14)[6 + 5]
    l_non_89 = _extract_pdf_row_nums(p53, r"and other debt", 16)[8 + 5]
    liab89_musd = l_ins_89 + l_mpr_89 + l_fin_89 + l_non_89
    ci89 = col_idx_541[1989]
    sh89 = round(eq_541[ci89] * 1e3 / bvps_541[ci89])
    rows[1989] = {
        "fiscal_year": 1989,
        "total_assets_musd": ta_541[ci89] / 1e3,
        "total_liabilities_musd": liab89_musd,
        "shareholders_equity_musd": eq_541[ci89] / 1e3,
        "cash_musd": cash89_k / 1e3,
        "debt_musd": debt_541[ci89] / 1e3,
        "shares_a_equiv": sh89,
        "shares_a": sh89,
        "shares_b_post_split": 0.0,
        "source": "ebook-charts.pdf Table 5.41 & segment tables (Tables 5.46/5.48/5.51/5.54); "
                  "1989 cash from 1991 Form 10-K Cash Flows (p. 26)",
    }

    rows.update(_parse_1990_1991_from_1991_10k(rd91))
    return rows


def _build_balance_sheet_history() -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=4) as pool:
        recs = list(pool.map(_parse_balance_sheet, range(1993, 2017)))
        shares = dict(zip(range(1993, 2017), pool.map(_shares_a_equiv, range(1993, 2017))))
    facts = json.loads(_fetch(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{NEW_CIK}.json"))
    ppe_dtl_2011 = _deferred_tax_ppe_2011()
    rows: dict[int, dict] = {}
    for rec in recs:
        fy = rec["fiscal_year"]
        if fy >= 2009:
            _xbrl_cross_check(rec, facts)
            rec["source"] += "; assets/liabilities/equity match XBRL company facts"
        sh_eq, sh_a, sh_b, share_src = shares[fy]
        rec["shares_a_equiv"] = sh_eq
        rec["shares_a"] = sh_a
        rec["shares_b_post_split"] = sh_b
        if fy == 2011:
            rec["deferred_taxes_ppe_musd"] = ppe_dtl_2011
        rec["source"] += f"; shares: {share_src.split(', ', 1)[1]}"
        rows[fy] = rec
    rec92 = _parse_balance_sheet(1993, prior_column=True)
    sh92, share_src = _shares_1992()
    rec92["shares_a_equiv"] = sh92
    rec92["shares_a"] = sh92
    rec92["shares_b_post_split"] = 0.0
    rec92["source"] += f"; shares: {share_src.split(', ', 1)[1]}"
    rows[1992] = rec92

    pre92 = _load_pre1992_balance_sheets()
    for fy in range(1976, 1992):
        rows[fy] = pre92[fy]

    df = pd.DataFrame([rows[fy] for fy in sorted(rows)]).reindex(columns=_BS_COLUMNS)
    for fy, assets in zip(df["fiscal_year"], df["total_assets_musd"]):
        if pd.notna(assets):
            guide = 10_000 * 62 ** ((fy - 1993) / 23)
            _check_range(assets, 0.3 * guide, 6 * guide, f"total assets FY{fy}")
    return df


def load_balance_sheet_history() -> pd.DataFrame:
    """Berkshire year-end accounts (FY1976-FY2016) from compilations and filings."""
    return _cached_frame("balance_sheet_history_v6", _build_balance_sheet_history)


# ---------------------------------------------------------------------------
# Insurance float and underwriting results (1967-2017: Shareholder letters + 10-Ks)
# ---------------------------------------------------------------------------
_UNDERWRITING_ROWS: dict[int, tuple[str, tuple[int, ...]]] = {
    1993: (r"Underwriting gain \(loss\)\s*-+\s*pre-?tax", (1993, 1992, 1991)),
    1995: (r"Underwriting gain\s*-+\s*pre-?tax", (1995, 1994, 1993)),
    1998: (r"Pre-tax underwriting gain", (1998, 1997, 1996)),
    2001: (r"Underwriting loss\s*-+\s*pre-?tax", (2001, 2000, 1999)),
    2002: (r"Underwriting loss\s*[-\u2014]+\s*pre-?tax", (2002, 2001, 2000)),
    2005: (r"Pre-tax underwriting gain(?: \(loss\))?", (2005, 2004, 2003)),
    2008: (r"Pre-tax underwriting gain(?: \(loss\))?", (2008, 2007, 2006)),
    2011: (r"Pre-tax underwriting gain(?: \(loss\))?", (2011, 2010, 2009)),
    2014: (r"Pre-tax underwriting gain(?: \(loss\))?", (2014, 2013, 2012)),
    2017: (r"Pre-tax underwriting gain(?: \(loss\))?", (2017, 2016, 2015)),
}
_ROW_NUMBER = re.compile(r"\(\s*[\d,]+(?:\.\d+)?\s*\)|\d[\d,]*(?:\.\d+)?")
_FLOAT_SENTENCE = re.compile(
    r"(net amount of float was|total float (?:was|approximated)|aggregate float was|"
    r"amount of float has grown from|float has grown from|Float (?:approximated|totaled))", re.I)
_FLOAT_PAIR = re.compile(
    r"\$\s?(\d+(?:\.\d+)?) billion at (?:the end of |year ?end |December 31, )(\d{4})", re.I)


def _underwriting_row(fy: int) -> dict[int, float]:
    label, years = _UNDERWRITING_ROWS[fy]
    text, doc = _edgar_10k_text(fy)
    pattern = re.compile(rf"^\s*{label}[\s.$:]*(?=[\d(])", re.I)
    for line in text.splitlines():
        match = pattern.match(line)
        if not match:
            continue
        values = [_num(v) for v in _ROW_NUMBER.findall(line[match.end():].replace("$", " "))]
        if len(values) >= len(years):
            return dict(zip(years, values[:len(years)]))
    raise ReportExtractionError(f"Anchor not found: underwriting row '{label}' in {doc}")


def _float_mentions(fy: int) -> dict[int, float]:
    text = re.sub(r"\s+", " ", _edgar_10k_text(fy)[0])
    found: dict[int, float] = {}
    for sentence in _FLOAT_SENTENCE.finditer(text):
        window = text[sentence.start():sentence.start() + 400]
        cut = re.search(r"\.\s+[A-Z]", window)
        window = window[:cut.start()] if cut else window
        for amount, year in _FLOAT_PAIR.findall(window):
            found.setdefault(int(year), float(amount) * 1000.0)
    return found


def _letter_text(year: int) -> str:
    special = {
        1997: "https://www.berkshirehathaway.com/letters/1997.html",
        1998: "https://www.berkshirehathaway.com/letters/1998htm.html",
        1999: "https://www.berkshirehathaway.com/letters/1999htm.html",
        2000: "https://www.berkshirehathaway.com/letters/2000pdf.pdf",
        2001: "https://www.berkshirehathaway.com/letters/2001pdf.pdf",
        2002: "https://www.berkshirehathaway.com/letters/2002pdf.pdf",
    }
    url = special.get(year, f"https://www.berkshirehathaway.com/letters/{year}ltr.pdf")
    if url.endswith(".pdf"):
        return "\n".join(_pdf_pages(url))
    return _html_text(_fetch(url))


def _parse_1997_letter_float_table() -> dict[int, dict]:
    text = _letter_text(1997)
    out: dict[int, dict] = {}
    for ln in text.splitlines():
        m = re.match(
            r"^\s*(19(?:6[7-9]|[7-9]\d))\s+(profit|[\d,\.]+)\s+([\d,\.]+)\s+(less than zero|[\d\.]+%)",
            ln,
            re.I,
        )
        if not m:
            continue
        yr = int(m.group(1))
        uw_tok = m.group(2).lower()
        avg_fl = float(m.group(3).replace(",", ""))
        cost_tok = m.group(4).lower()
        is_neg = ("less" in cost_tok) or (uw_tok == "profit")
        cost_pct = 0.0 if is_neg else float(cost_tok.rstrip("%"))
        uw_gain = float("nan") if uw_tok == "profit" else -float(uw_tok.replace(",", ""))
        out[yr] = {
            "avg_float_musd": avg_fl,
            "reported_cost_pct": cost_pct,
            "is_negative": is_neg,
            "letter_uw_gain_musd": uw_gain,
            "source": "1997 Shareholder Letter float table",
        }
    if len(out) < 31:
        raise ReportExtractionError(f"Expected 31 years (1967-1997) in 1997 letter, found {len(out)}")
    return out


def _parse_exact_yearend_floats_1997_2017() -> dict[int, tuple[float, str]]:
    found: dict[int, tuple[float, str]] = {}
    t03 = _letter_text(2003)
    m03 = re.search(r"Yearend\s+Float\s*\(in\s*\$?\s*millions\)(.{0,900})", t03, re.S | re.I)
    if m03:
        for ln in m03.group(1).splitlines():
            m = re.match(r"^\s*(199[7-9]|200[0-3])\b(.+)$", ln)
            if m:
                nums = re.findall(r"[\d,]+", m.group(2))
                if nums:
                    yr = int(m.group(1))
                    found[yr] = (float(nums[-1].replace(",", "")), "2003 Shareholder Letter")

    for letter_yr in (2004, 2005, 2006, 2008, 2009):
        txt = _letter_text(letter_yr)
        m = re.search(r"Yearend\s+Float(.{0,900})", txt, re.S | re.I)
        if not m:
            continue
        for ln in m.group(1).splitlines():
            if re.search(r"^\s*Total\b", ln, re.I) or (letter_yr >= 2008 and re.match(r"^\s*\$\s*[\d,]+", ln)):
                nums = [_num(x) for x in _ROW_NUMBER.findall(ln.replace("$", " "))]
                if len(nums) >= 3 and nums[-1] > 30_000 and nums[-2] > 30_000:
                    found[letter_yr] = (nums[-2], f"{letter_yr} Shareholder Letter")
                    found.setdefault(letter_yr - 1, (nums[-1], f"{letter_yr} Shareholder Letter"))
                    break

    for letter_yr in range(2010, 2018):
        txt = _letter_text(letter_yr)
        m = re.search(r"(?:1970\s*[\.\s]+\$?\s*39)(.{0,500})", txt, re.S)
        if not m:
            continue
        for ln in m.group(1).splitlines():
            my = re.match(rf"^\s*{letter_yr}\b[\s\.\$]*(.+)$", ln)
            if my:
                nums = re.findall(r"[\d,]+", my.group(1))
                if nums:
                    val = float(nums[-1].replace(",", ""))
                    if 50_000 <= val <= 200_000:
                        found[letter_yr] = (val, f"{letter_yr} Shareholder Letter")
                        break
    return found


def _build_float_history() -> pd.DataFrame:
    underwriting: dict[int, tuple[float, int]] = {}
    for fy in sorted(_UNDERWRITING_ROWS):
        for year, value in _underwriting_row(fy).items():
            underwriting[year] = (value, fy)

    floats_10k: dict[int, tuple[float, int]] = {}
    for fy in range(1993, 2018):
        for year, value in _float_mentions(fy).items():
            if year not in floats_10k:
                floats_10k[year] = (value, fy)

    hist_67_97 = _parse_1997_letter_float_table()
    exact_97_17 = _parse_exact_yearend_floats_1997_2017()

    yearend_float: dict[int, tuple[float, str]] = {}
    for yr in range(1967, 2018):
        if yr in exact_97_17:
            yearend_float[yr] = exact_97_17[yr]
        elif yr in floats_10k:
            yearend_float[yr] = (floats_10k[yr][0], f"10-K FY{floats_10k[yr][1]}")
        elif yr in hist_67_97:
            yearend_float[yr] = (hist_67_97[yr]["avg_float_musd"], hist_67_97[yr]["source"])

    rows = []
    for year in range(1967, 2018):
        uw, uw_doc = underwriting.get(year, (float("nan"), None))
        fl, fl_src = yearend_float.get(year, (float("nan"), "missing"))
        prev_fl = yearend_float.get(year - 1, (float("nan"), ""))[0]
        avg_fl = hist_67_97[year]["avg_float_musd"] if year in hist_67_97 else (
            0.5 * (fl + prev_fl) if pd.notna(fl) and pd.notna(prev_fl) else fl
        )
        if year in hist_67_97:
            rec = hist_67_97[year]
            rep_cost = rec["reported_cost_pct"]
            is_neg = rec["is_negative"]
            if pd.isna(uw):
                uw = rec["letter_uw_gain_musd"]
            src = rec["source"]
        elif year == 1998:
            is_neg = bool(uw > 0)
            rep_cost = 0.0 if is_neg else -100.0 * uw / avg_fl
            src = f"float: {fl_src}; underwriting: 10-K FY{uw_doc} (truncated per Table 3)"
        else:
            # Only underwriting and balances are observed. The cost is estimated
            # by annual_cost_of_float using the same denominator across years.
            rep_cost = float("nan")
            is_neg = bool(uw > 0)
            src = f"float: {fl_src}; underwriting: 10-K FY{uw_doc}"
        rows.append({
            "year": year,
            "float_musd": fl,
            "avg_float_musd": avg_fl,
            "underwriting_gain_musd": uw,
            "reported_cost_pct": rep_cost,
            "is_negative": is_neg,
            "source": src,
        })
    df = pd.DataFrame(rows)
    for year, value in zip(df["year"], df["float_musd"]):
        if pd.notna(value):
            _check_range(value, 10.0, 200_000.0, f"float {year}")
    return df


def load_float_history() -> pd.DataFrame:
    """Berkshire's 1967-2017 insurance float and cost of float (annual letters + 10-Ks)."""
    return _cached_frame("float_history_v3", _build_float_history)


# ---------------------------------------------------------------------------
# Benchmark interest rates (Ken French 1M T-bill + Massive + FRED Eurodollar)
# ---------------------------------------------------------------------------
_RATE_ENDPOINTS = {
    "fed_funds": ("/fed/v1/funding-conditions", "effective_fed_funds_rate"),
    "treasury_10y": ("/fed/v1/treasury-yields", "yield_10_year"),
    "treasury_3m": ("/fed/v1/treasury-yields", "yield_3_month"),
}


def _fred_annual_series(series_id: str, start_year: int, end_year: int) -> pd.Series:
    load_dotenv()
    frkey = os.environ.get("FRED_API_KEY")
    if not frkey:
        return pd.Series(dtype=float)
    resp = requests.get(
        FRED_ROOT,
        params={
            "series_id": series_id,
            "api_key": frkey,
            "file_type": "json",
            "observation_start": f"{start_year}-01-01",
            "observation_end": f"{end_year}-12-31",
        },
        timeout=60,
    )
    if resp.status_code != 200:
        return pd.Series(dtype=float)
    obs = resp.json().get("observations") or []
    if not obs:
        return pd.Series(dtype=float)
    s = pd.Series(
        [pd.to_numeric(o.get("value"), errors="coerce") for o in obs],
        index=pd.to_datetime([o["date"] for o in obs]),
    ).dropna()
    return s.groupby(s.index.year).mean() if not s.empty else pd.Series(dtype=float)


def load_annual_rates(start_year: int, end_year: int) -> pd.DataFrame:
    """Calendar-year averages (percent per year) of Table 3 benchmark rates (1967-2017).

    * ``tbill``: annualized 1-month U.S. T-bill rate (sum of 12 monthly Ken French ``RF``
      rates in percent), matching Table 3 of Frazzini, Kabiller and Pedersen (2018);
    * ``fed_funds`` and ``treasury_10y``: Massive economy endpoints;
    * ``libor_1m`` and ``libor_6m``: FRED 1M/6M Eurodollar deposit rates (``DED1``, ``DED6``)
      from 1986 onward (extended to 2017 via 3M interbank ``IR3TIB01USM156N``).
    """
    path = REFERENCE_CACHE_DIR / f"annual_rates_v3_{start_year}_{end_year}.csv"
    if path.exists():
        cached = pd.read_csv(path, index_col=0)
        load_dotenv()
        if not os.environ.get("FRED_API_KEY") or {"libor_1m", "libor_6m"} <= set(cached):
            return cached
    out: dict[str, pd.Series] = {}

    kf = load_french_factors()
    out["tbill"] = (kf["RF"] * 100.0).groupby(kf.index.year).sum(min_count=12)

    for name, (route, field) in _RATE_ENDPOINTS.items():
        rows = _massive_get_all(route, {"date.gte": f"{start_year}-01-01", "date.lte": f"{end_year}-12-31",
                                        "limit": 50000, "fields": f"date,{field}"})
        if not rows:
            raise DataloaderError(f"Massive {route}: no rows for {start_year}-{end_year}")
        frame = pd.DataFrame(rows)
        if field not in frame.columns:
            raise DataloaderError(f"Massive {route}: field {field} missing")
        series = pd.Series(pd.to_numeric(frame[field], errors="coerce").to_numpy(),
                           index=pd.to_datetime(frame["date"])).dropna()
        out[name] = series.groupby(series.index.year).mean()

    lib1 = _fred_annual_series("DED1", max(start_year, 1986), end_year)
    lib6 = _fred_annual_series("DED6", max(start_year, 1986), end_year)
    ir3 = _fred_annual_series("IR3TIB01USM156N", 2015, end_year)
    if not lib1.empty and 2017 not in lib1.index and 2017 in ir3.index and 2016 in lib1.index and 2016 in ir3.index:
        lib1.loc[2017] = ir3.loc[2017] + (lib1.loc[2016] - ir3.loc[2016])
    if not lib6.empty and 2017 not in lib6.index and 2017 in ir3.index and 2016 in lib6.index and 2016 in ir3.index:
        lib6.loc[2017] = ir3.loc[2017] + (lib6.loc[2016] - ir3.loc[2016])
    if not lib1.empty:
        out["libor_1m"] = lib1
    if not lib6.empty:
        out["libor_6m"] = lib6

    rates = pd.DataFrame(out).reindex(range(start_year, end_year + 1))
    rates.index.name = "year"
    REFERENCE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rates.to_csv(path)
    return rates


# ---------------------------------------------------------------------------
# Pre-1999 Berkshire shareholder letter common stock holdings (1989-1997)
# ---------------------------------------------------------------------------
# Note: Pre-Nov-1998 Wells Fargo was acquired by Norwest (today's WFC) and is
# intentionally left unmapped (consistent with _MANUAL_ISSUERS) so Norwest's
# pre-1998 returns are not substituted for legacy Wells Fargo.
_LETTER_NAME_TO_TICKER: dict[str, str] = {
    "coca-cola": "KO",
    "american express": "AXP",
    "washington post": "GHC",
    "walt disney": "DIS",
    "mcdonald": "MCD",
    "general dynamics": "GD",
    "pnc bank": "PNC",
    "exxon": "XOM",
    "aluminum company of america": "AA",
    "interpublic": "IPG",
    "cleveland-cliffs": "CLF",
    "gatx": "GATX",
    "travelers": "C",
    "guinness": "DEO",
    "federal home loan mortgage": "FMCC",
    "freddie mac": "FMCC",
    "gannett": "TGNA",
    "amerada hess": "HES",
    "woolworth": "FL",
}


def _match_letter_ticker(company: str) -> str | None:
    low = company.lower()
    for pat, tk in _LETTER_NAME_TO_TICKER.items():
        if pat in low:
            return tk
    return None


def _parse_letter_holdings_year(year: int) -> list[dict]:
    url = f"https://www.berkshirehathaway.com/letters/{year}.html"
    raw = _download(url, binary=True)
    txt = BeautifulSoup(raw.decode("cp1252", errors="replace"), "html.parser").get_text()
    hdr = None
    for m in re.finditer(r"[^\n]*\bShares\b[^\n]*\bCompany\b[^\n]*\bCost\b[^\n]*\bMarket\b[^\n]*", txt, re.I):
        blk = txt[m.start():m.start() + 3000]
        if any(k in blk for k in ("Coca-Cola", "GEICO", "Washington Post", "Wells Fargo")):
            hdr = blk
            break
    if hdr is None:
        raise ReportExtractionError(f"Common stock holdings table not found in {year} shareholder letter")

    in_millions = "dollars in millions" in hdr[:350].lower()
    scale = 1e6 if in_millions else 1e3
    period = pd.Timestamp(f"{year}-12-31")
    rows: list[dict] = []
    total_reported: float | None = None
    pending_company: tuple[float, str] | None = None

    for ln in hdr.splitlines()[1:45]:
        clean = re.sub(r"\.{2,}", "  ", ln).replace("\t", "  ")
        s = clean.strip()
        if not s:
            continue
        if re.match(r"^(?:We |Our |As |Considering|This |Leaving|The |Sharp|\*)", s):
            break
        if re.search(r"total\s+common\s+stocks", s, re.I):
            nums = re.findall(r"[\d,]+(?:\.\d+)?", s)
            if nums:
                total_reported = float(nums[-1].replace(",", "")) * scale
            break
        if re.match(r"^Others\b", s, re.I) or re.match(r"^All Other\b", s, re.I):
            continue
        m_full = re.match(
            r"^\s*([\d,]{4,})\s*(?:\([a-z]\)\s*)?(.+?)\s+\$?\s*([\d,]+(?:\.\d+)?)\s+\$?\s*([\d,]+(?:\.\d+)?)\s*$",
            clean,
        )
        if m_full:
            sh = float(m_full.group(1).replace(",", ""))
            name = re.sub(r"[.\s]+$", "", m_full.group(2)).strip()
            mv = float(m_full.group(4).replace(",", "")) * scale
            rows.append({
                "period": period,
                "issuer": name,
                "title_of_class": "COM",
                "cusip": "",
                "shares": sh,
                "value_usd": mv,
                "source": f"letter_{year}",
                "ticker": _match_letter_ticker(name),
                "identity_date": "2017-03-31",
            })
            pending_company = None
            continue
        m_start = re.match(r"^\s*([\d,]{4,})\s+([A-Za-z].+)$", clean)
        if m_start and not re.search(r"[\d,]+\.\d+", m_start.group(2)):
            pending_company = (float(m_start.group(1).replace(",", "")), m_start.group(2).strip())
            continue
        if pending_company is not None:
            nums = re.findall(r"[\d,]+(?:\.\d+)?", s)
            if len(nums) >= 2:
                sh, base_name = pending_company
                name = f"{base_name} {re.sub(r'[\$\d,\.]+', '', s).strip()}".strip()
                mv = float(nums[-1].replace(",", "")) * scale
                rows.append({
                    "period": period,
                    "issuer": name,
                    "title_of_class": "COM",
                    "cusip": "",
                    "shares": sh,
                    "value_usd": mv,
                    "source": f"letter_{year}",
                    "ticker": _match_letter_ticker(name),
                    "identity_date": "2017-03-31",
                })
                pending_company = None

    if not rows:
        raise ReportExtractionError(f"Zero holdings parsed from {year} shareholder letter")
    sum_itemized = sum(r["value_usd"] for r in rows)
    period_total = float(total_reported) if total_reported is not None else float(sum_itemized)
    for r in rows:
        r["period_total_mv_usd"] = period_total
    return rows


def load_letter_common_stock_holdings(
    start_year: int = 1989,
    end_year: int = 1997,
) -> pd.DataFrame:
    """Year-end Berkshire common stock holdings parsed from annual shareholder letters (1989-1997)."""
    cache = REFERENCE_CACHE_DIR / f"letter_holdings_{start_year}_{end_year}_v2.csv"
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["period"])
    all_rows: list[dict] = []
    for yr in range(start_year, end_year + 1):
        all_rows.extend(_parse_letter_holdings_year(yr))
    df = pd.DataFrame(all_rows)
    REFERENCE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def load_public_holdings(
    end_date: str = "2017-03-31",
    *,
    letter_start_year: int = 1989,
    letter_end_year: int = 1997,
) -> pd.DataFrame:
    """Combined public-equity holdings: 1989-1997 annual shareholder letters + 1998Q4+ 13F filings."""
    end = pd.Timestamp(end_date)
    letters = load_letter_common_stock_holdings(letter_start_year, letter_end_year)
    if end < pd.Timestamp("1998-12-31"):
        return letters[letters["period"] <= end].sort_values(
            ["period", "value_usd"], ascending=[True, False], ignore_index=True)
    f13 = map_holdings_to_tickers(load_13f_holdings(end_date))
    f13 = f13[f13["period"] <= end].copy()
    f13["period_total_mv_usd"] = f13.groupby("period")["value_usd"].transform("sum")
    letters = letters[letters["period"] < f13["period"].min()].copy()
    combined = pd.concat([letters, f13], ignore_index=True)
    return combined.sort_values(["period", "value_usd"], ascending=[True, False]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Official 1965-2017 annual Berkshire & S&P 500 market-value returns (2017ltr.pdf)
# ---------------------------------------------------------------------------
def load_annual_berkshire_letter_returns() -> pd.DataFrame:
    """Official annual % returns (decimal) of Berkshire Market Value and S&P 500 (1965-2017)."""
    cache = REFERENCE_CACHE_DIR / "brk_annual_letter_returns_1965_2017_v1.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col="year")
    raw = _download("https://www.berkshirehathaway.com/letters/2017ltr.pdf", binary=True)
    text = PdfReader(io.BytesIO(raw)).pages[0].extract_text() or ""

    def _pct(tok: str) -> float:
        s = tok.strip()
        neg = s.startswith("(") and s.endswith(")")
        v = float(s.strip("()")) / 100.0
        return -v if neg else v

    rows = []
    for ln in text.splitlines():
        m = re.match(
            r"^\s*(19\d\d|20[01]\d)\s+\.+\s+(\(?[\d\.]+\)?)\s+(\(?[\d\.]+\)?)\s+(\(?[\d\.]+\)?)\s*$",
            ln,
        )
        if m:
            rows.append({
                "year": int(m.group(1)),
                "brk_book_return": _pct(m.group(2)),
                "brk_market_return": _pct(m.group(3)),
                "sp500_return": _pct(m.group(4)),
            })
    if len(rows) < 50:
        raise ReportExtractionError(f"Expected >=50 annual rows in 2017ltr.pdf page 1, parsed {len(rows)}")
    df = pd.DataFrame(rows).set_index("year").sort_index()
    REFERENCE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache)
    return df
