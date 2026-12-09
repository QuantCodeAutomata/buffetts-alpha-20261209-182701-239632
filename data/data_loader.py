"""All market and accounting data of the replication.

* OHLCV bars from the QuantX Dataloader REST API (monthly stock returns);
* reference data (common-stock universe, CUSIP mapping) from Massive REST;
* BAB, QMJ and Fama-French factors from AQR's published data sets;
* Berkshire Hathaway 13F holdings, chairman's letters and 10-K balance sheets
  from SEC EDGAR.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import os
import re
import urllib.parse
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from pypdf import PdfReader

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
FIELDS = ("open", "high", "low", "close", "volume")
BATCH_SIZE = 15  # tickers per request; batches are split by ticker, never by date
MAX_PARALLEL = 4  # concurrent requests
RETRY_STATUSES = {429, 503, 504}
CACHE_DIR = Path("/tmp/buffett_cache/ohlcv")  # outside the repository, never committed


class DataloaderError(RuntimeError):
    """A failed Dataloader request or a load in which no ticker succeeded."""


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
        del headers["X-Massive-Api-Key"]  # the Massive key goes to fetch-ohlcvs only
    for attempt in range(3):
        # Market data: QuantX Dataloader — https://quantx.limex.pro/
        #
        # Price history in this project is loaded through the QuantX Dataloader, a
        # research-ready market-data service available through a REST API and as an
        # MCP server for AI agents. It is built on market data from Massive
        # (https://massive.com/) and prepares every stock history for backtesting:
        #   - prices adjusted for dividends, ready for total-return research;
        #   - one continuous history when a company changes its ticker;
        #   - clean separation when a ticker has belonged to different companies;
        #   - careful corporate-action handling and fine-grained data polishing.
        #
        # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
        # MASSIVE_API_KEY at https://massive.com/.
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
    """The wide table of one answer: inline rows, or one CSV export when stored."""
    result = answer["result"]
    if not result.get("data_stored"):
        return pd.DataFrame(result["ohlcv_df"]["rows"])
    export = _request("POST", "/save-dataframe", {
        "result_id": result["result_id"],
        "ticker": f"batch{batch}",  # a file label: the export holds every ticker
        "dataset_name": "ohlcv",
        "timeframe": request["timeframe"],
        "start_date": request["start_date"],
        "end_date": request["end_date"],
        "file_format": "csv",
        "data_kind": "ohlcv",
    })
    link = _request("GET", f"/artifacts/{export['result']['artifact_id']}/download")
    # A signed link: plain GET without credentials; never log or store it.
    csv = requests.get(link["result"]["url"], timeout=600)
    csv.raise_for_status()
    return pd.read_csv(io.BytesIO(csv.content))


def _tidy(wide: pd.DataFrame, details: list[dict]) -> pd.DataFrame:
    """Wide columns (one ticker: open..; several: AAPL_open..; stored CSV export:
    aapl_open.. by alias) to rows of timestamp, date, ticker, open..volume."""
    stamps = pd.to_datetime(wide["timestamp"], utc=True)
    frames = []
    for detail in details:
        if detail.get("error"):
            continue
        ticker, alias = detail["ticker"], detail.get("alias") or ""
        columns = {}
        lower = {str(c).lower(): c for c in wide.columns}
        for field in FIELDS:
            candidates = [f"{ticker}_{field}", f"{alias}_{field}", field]
            candidates += [c.lower() for c in candidates]
            candidates.append(f"{ticker.replace('.', '_')}_{field}".lower())
            for name in candidates:
                if name in wide.columns or name in lower:
                    columns[name if name in wide.columns else lower[name]] = field
                    break
            else:
                raise DataloaderError(f"{ticker}: no {field} column in the answer "
                                      f"(columns {list(wide.columns)[:8]}...)")
        bars = wide[list(columns)].rename(columns=columns)
        bars.insert(0, "ticker", ticker)
        bars.insert(0, "timestamp", stamps)
        frames.append(bars.dropna(subset=["close"]))  # an absent bar is not a zero bar
    bars = pd.concat(frames, ignore_index=True)
    # Daily bars are stamped at midnight New York time, stored in UTC.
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
    """Bars for ``tickers`` over the full inclusive window, and load metadata.

    Returns rows of timestamp (UTC), date, ticker, open, high, low, close,
    volume, sorted by ticker and time, plus metadata with every ticker's
    ``ticker_details`` entry. Tickers that failed are listed under ``failed``;
    the load fails only when no ticker loads.
    """
    request = {
        "timeframe": timeframe,
        "start_date": start_date,
        "end_date": end_date,
        "source": "massive",
        "adjust_dividends": adjust_dividends,
        # The Dataloader's Yahoo backstop defaults to true; only Massive bars are admissible.
        "yahoo_backstop": False,
    }
    if identity_date:
        request["identity_date"] = identity_date
    tickers = list(dict.fromkeys(tickers))
    key = hashlib.sha256(
        json.dumps({**request, "tickers": sorted(tickers)}, sort_keys=True).encode()
    ).hexdigest()[:16]
    bars_path, meta_path = CACHE_DIR / f"{key}.csv.gz", CACHE_DIR / f"{key}.json"
    if use_cache and bars_path.exists() and meta_path.exists():
        bars = pd.read_csv(bars_path, parse_dates=["timestamp", "date"])
        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
        return bars, json.loads(meta_path.read_text())

    batches = [tickers[i:i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]
    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        results = list(pool.map(
            lambda item: _load_batch({**request, "tickers": item[1]}, item[0]),
            enumerate(batches),
        ))
    frames = [bars for bars, _, _ in results if not bars.empty]
    details = [detail for _, batch_details, _ in results for detail in batch_details]
    failed = {d["ticker"]: d["error"].get("message") for d in details if d.get("error")}
    if not frames:
        raise DataloaderError(f"No ticker loaded: {failed}")
    bars = pd.concat(frames, ignore_index=True)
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
        "batches": [notes for _, _, notes in results],
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bars.to_csv(bars_path, index=False)
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return bars, meta


MONTHLY_CACHE_DIR = Path("/tmp/buffett_cache/monthly")  # outside the repository
EPOCH_START = "1970-01-02"  # earliest start date Massive aggregates accept


def monthly_returns_from_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Month-end to month-end simple returns from daily bars (one column per ticker).

    The close of the last trading day of each calendar month is used; the first
    month of a ticker (no prior month-end close) has no return, and months
    without a bar stay missing (no forward fill).
    """
    if bars.empty:
        return pd.DataFrame()
    closes = bars.pivot_table(index="date", columns="ticker", values="close", aggfunc="last")
    month_end = closes.groupby(closes.index.to_period("M")).last()
    last_obs = closes.notna().groupby(closes.index.to_period("M")).any()
    month_end = month_end.where(last_obs)
    # A calendar month without a bar must stay a gap, not merge two months into one return.
    calendar = pd.period_range(month_end.index.min(), month_end.index.max(), freq="M")
    month_end = month_end.reindex(calendar)
    returns = month_end.pct_change(fill_method=None)
    returns.index = returns.index.to_timestamp("M")
    return returns.iloc[1:]


def load_monthly_returns(
    tickers: list[str],
    start_date: str,
    end_date: str,
    identity_date: str,
    *,
    chunk_size: int = 60,
) -> tuple[pd.DataFrame, dict]:
    """Monthly total returns (dividend-adjusted closes) for many tickers.

    Daily bars are loaded in chunks of ``chunk_size`` tickers through
    :func:`load_ohlcv` and immediately reduced to month-end returns, so only
    the monthly panel is held in memory. Returns (returns, metadata) where
    returns is indexed by month-end dates with one column per ticker and
    metadata maps ``ticker -> data_source`` plus failed tickers and warnings.
    """
    tickers = list(dict.fromkeys(tickers))
    MONTHLY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    sources: dict[str, str] = {}
    failed: dict[str, str] = {}
    for start in range(0, len(tickers), chunk_size):
        chunk = tickers[start:start + chunk_size]
        key = hashlib.sha256(json.dumps(
            [chunk, start_date, end_date, identity_date, False]).encode()).hexdigest()[:16]
        ret_path = MONTHLY_CACHE_DIR / f"{key}.csv.gz"
        meta_path = MONTHLY_CACHE_DIR / f"{key}.json"
        if ret_path.exists() and meta_path.exists():
            returns = pd.read_csv(ret_path, index_col=0, parse_dates=True)
            meta = json.loads(meta_path.read_text())
        else:
            try:
                bars, raw_meta = load_ohlcv(
                    chunk, start_date, end_date, "1d", identity_date=identity_date,
                    use_cache=False)
            except DataloaderError as exc:  # every ticker of the chunk failed
                bars, raw_meta = pd.DataFrame(), {"ticker_details": [], "failed": {t: str(exc) for t in chunk}}
            epoch_failed = [t for t, msg in raw_meta.get("failed", {}).items()
                            if "Unix epoch" in str(msg)]
            if epoch_failed and start_date < EPOCH_START:
                # Massive rejects windows starting before the Unix epoch (1970);
                # reload those names from the epoch.
                try:
                    retry_bars, retry_meta = load_ohlcv(
                        epoch_failed, EPOCH_START, end_date, "1d", identity_date=identity_date,
                        use_cache=False)
                    bars = pd.concat([bars, retry_bars], ignore_index=True)
                    for t in epoch_failed:
                        raw_meta["failed"].pop(t, None)
                    raw_meta["failed"].update(retry_meta.get("failed", {}))
                    raw_meta["ticker_details"] = raw_meta["ticker_details"] + retry_meta["ticker_details"]
                except DataloaderError as exc:
                    raw_meta["failed"].update({t: str(exc) for t in epoch_failed})
            non_massive = sorted(d["ticker"] for d in raw_meta["ticker_details"]
                                 if not d.get("error") and d.get("data_source") != "massive")
            if non_massive:
                # Only Massive bars are admissible; any other source is dropped and reported.
                bars = bars[~bars["ticker"].isin(non_massive)] if not bars.empty else bars
                raw_meta["failed"].update({tk: "non-massive data_source rejected" for tk in non_massive})
            returns = monthly_returns_from_bars(bars)
            meta = {
                "sources": {d["ticker"]: d.get("data_source") for d in raw_meta["ticker_details"]
                            if not d.get("error")},
                "failed": raw_meta.get("failed", {}),
            }
            returns.to_csv(ret_path)
            meta_path.write_text(json.dumps(meta, default=str))
        frames.append(returns)
        sources.update(meta["sources"])
        failed.update(meta["failed"])
    panel = pd.concat(frames, axis=1) if frames else pd.DataFrame()
    return panel.sort_index(), {"sources": sources, "failed": failed}


MASSIVE_ROOT = "https://api.massive.com"
REFERENCE_CACHE_DIR = Path("/tmp/buffett_cache/reference")  # outside the repository


def _massive_get_all(path: str, params: dict) -> list[dict]:
    """All pages of a Massive REST list endpoint (follows ``next_url``)."""
    load_dotenv()
    key = os.environ.get("MASSIVE_API_KEY")
    if not key:
        raise DataloaderError("MASSIVE_API_KEY must be set")
    headers = {"Authorization": f"Bearer {key}"}
    url, query, seen, rows = MASSIVE_ROOT + path, dict(params), set(), []
    while url and url not in seen:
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
    """U.S. common stocks (Massive type ``CS``) listed on ``as_of`` (point in time).

    Uses Massive ``GET /v3/reference/tickers`` with ``date=as_of``; returns one
    row per ticker with ticker, name, primary_exchange, cik and composite_figi.
    """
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
    """Union of the U.S. common-stock lists on several dates, including later delistings.

    Each ticker is kept once, with ``identity_date`` set to the last snapshot
    date on which it was listed, so names delisted before the sample end are
    requested as the security they identified while they traded.
    """
    frames = []
    for as_of in sorted(as_of_dates):
        snap = load_common_stock_universe(as_of)[["ticker", "name"]].copy()
        snap["identity_date"] = as_of
        frames.append(snap)
    universe = pd.concat(frames, ignore_index=True)
    universe = universe.sort_values("identity_date").drop_duplicates("ticker", keep="last")
    return universe.reset_index(drop=True)


def load_universe_monthly_returns(universe: pd.DataFrame, start_date: str,
                                  end_date: str) -> tuple[pd.DataFrame, dict]:
    """Monthly returns of every ``universe`` row, requested with its own identity_date."""
    frames, sources, failed = [], {}, {}
    for identity_date, group in universe.groupby("identity_date"):
        returns, meta = load_monthly_returns(sorted(group["ticker"]), start_date, end_date,
                                             identity_date)
        frames.append(returns)
        sources.update(meta["sources"])
        failed.update(meta["failed"])
    panel = pd.concat(frames, axis=1)
    panel = panel.loc[:, ~panel.columns.duplicated()]
    return panel.sort_index(), {"sources": sources, "failed": failed}


AQR_ROOT = "https://www.aqr.com/-/media/AQR/Documents/Insights/Data-Sets/"
AQR_FILES = {
    "BAB": "Betting-Against-Beta-Equity-Factors-Monthly.xlsx",
    "QMJ": "Quality-Minus-Junk-Factors-Monthly.xlsx",
}
AQR_CACHE_DIR = Path("/tmp/buffett_cache/aqr")  # outside the repository
AQR_HEADER_ROW = 18  # zero-based row holding DATE / country codes in AQR workbooks


def _aqr_workbook(name: str) -> Path:
    """Cached path of an AQR factor workbook, downloaded on first use."""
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
    """One monthly column of an AQR sheet indexed by month-end timestamps."""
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
    """Monthly U.S. factor returns from AQR's published data sets (decimal returns).

    Columns: MKT (value-weighted U.S. market excess return), SMB, HML (Fama-French
    HML), UMD, BAB (Frazzini and Pedersen, 2014), QMJ (Asness, Frazzini and
    Pedersen, 2013) and RF (one-month T-bill rate). MKT, SMB, HML, UMD and RF are
    the companion sheets of the QMJ workbook; BAB comes from the BAB workbook.
    """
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


# ---------------------------------------------------------------------------
# Berkshire Hathaway common-stock holdings (13F filings and chairman's letters)
# ---------------------------------------------------------------------------
F13_CACHE_DIR = Path("/tmp/buffett_cache/13f")  # outside the repository, never committed
BRK_CIK = "0001067983"
SEC_USER_AGENT = "Research replication quantcode@limex.com"
SEC_MIN_INTERVAL = 0.22  # seconds between uncached SEC requests (< 5 requests/s)
EDGAR_LAST_PERIOD = pd.Timestamp("2013-03-31")  # Massive covers later quarters
MASSIVE_THOUSANDS_BEFORE = pd.Timestamp("2023-01-03")  # SEC switched 13F values to dollars
MASSIVE_PARALLEL = 4  # concurrent Massive reference requests
F13_RETRY_STATUSES = {429, 500, 502, 503, 504}
COLUMNS = ["period", "issuer", "title_of_class", "cusip", "shares", "value_usd", "source"]
NON_COMMON = re.compile(
    r"\b(PFD|PREF|PREFERRED|NOTES?|NTS?|DEB|DEBS|DBCV|SDCV|CV|CONV|BONDS?|WTS?|WARRANTS?|"
    r"RIGHTS?|RTS|PUT|CALL|UNITS?|CVA|PVD|FD)\b", re.IGNORECASE)

_last_sec_request = 0.0


class Holdings13FError(RuntimeError):
    """A failed download or a holdings table that fails validation."""


# --------------------------------------------------------------------------- downloads


def _f13_cache_path(url: str, params: dict | None, suffix: str) -> Path:
    key = url + json.dumps(params or {}, sort_keys=True)
    return F13_CACHE_DIR / f"{hashlib.sha1(key.encode()).hexdigest()[:20]}{suffix}"


def _get(url: str, params: dict | None = None, headers: dict | None = None,
         sec: bool = False) -> requests.Response:
    """GET with retries on transient statuses; raise on any other failure."""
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


APPROVED_DOCUMENT_HOSTS = ("www.sec.gov", "data.sec.gov", "www.aqr.com")  # EDGAR filings, AQR datasets


class UnapprovedSourceError(RuntimeError):
    """A document request to a host outside the approved data sources."""


def _download(url: str, sec: bool = False, binary: bool = False) -> str | bytes:
    """Cached download of a public document from an approved host (SEC EDGAR or AQR)."""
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
    """All pages of a Massive list endpoint (follows ``next_url``), cached as JSON."""
    cache = _f13_cache_path(MASSIVE_ROOT + path, params, ".json")
    if cache.exists():
        return json.loads(cache.read_text())
    load_dotenv()
    key = os.environ.get("MASSIVE_API_KEY")
    if not key:
        raise Holdings13FError("MASSIVE_API_KEY must be set")
    headers = {"Authorization": f"Bearer {key}"}
    url, query, seen, rows = MASSIVE_ROOT + path, dict(params), set(), []
    while url and url not in seen:
        seen.add(url)
        payload = _get(url, params=query, headers=headers).json()
        rows.extend(payload.get("results") or [])
        url, query = payload.get("next_url"), None
    F13_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rows))
    return rows


# --------------------------------------------------------------------------- helpers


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
    """Nine-character CUSIP with a valid check digit, or None.

    Filings contain a few typos (e.g. ``949773V 10 7`` for ``94973V107``); a
    10-character string is repaired only if exactly one deletion yields a valid
    CUSIP.
    """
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
    if put_call or (sh_prn and sh_prn.upper() == "PRN"):
        return False
    return not NON_COMMON.search(title or "")


def _quarter_end(ts: pd.Timestamp) -> bool:
    return ts == ts + pd.offsets.QuarterEnd(0)


# --------------------------------------------------------------------------- EDGAR


def _edgar_filings() -> pd.DataFrame:
    """13F-HR and 13F-HR/A filings of Berkshire (CIK 0001067983) listed by EDGAR."""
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
    """'RESTATEMENT', 'NEW HOLDINGS' or None (first cover page / XML header)."""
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
    """'Information Table Value Total' of the filer's summary page, in thousands."""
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
_ROW_TAIL = re.compile(r"\b(X|SOLE|SHARED|DEFINED|DFND|OTR|SH|PRN)\b|\d", re.I)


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
    """Append a wrapped name fragment to the current security and its rows so far."""
    current["issuer"] = f"{current['issuer']} {extra}"
    for row in rows:
        if row["cusip_raw"] == current["cusip_raw"]:
            row["issuer"] = current["issuer"]


def _parse_text_table(text: str) -> list[dict]:
    """Rows of a fixed-width (pre-XML) 13F information table.

    The issuer name may wrap over preceding or following lines; continuation
    lines without a CUSIP repeat the last security for other managers.
    """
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
    """Information-table rows (values in $ thousands) and amendment type of one filing."""
    text = _edgar_text(accession)
    rows = _parse_xml_table(text) if re.search(r"<(?:\w+:)?infoTable>", text) else \
        _parse_text_table(text)
    total = _reported_total(text)
    parsed = sum(r["value_k"] for r in rows)
    if not rows:
        print(f"[brk_13f] note: {accession} has no information table (cover pages only)")
    elif total and abs(parsed - total) > 0.005 * total + 2:
        print(f"[brk_13f] warning: {accession} parsed {parsed:,.0f}k vs reported total {total:,.0f}k")
    return rows, _amendment_type(text)


# --------------------------------------------------------------------------- amendments


def _row_key(row: dict) -> tuple:
    return (_clean_cusip(row["cusip_raw"]) or row["cusip_raw"], row["shares"], row["value_k"])


def _combine_period(filings: list[dict]) -> list[dict]:
    """Holdings rows of one period from its 13F-HR and 13F-HR/A filings.

    ``filings`` are dicts with form, amendment and rows (values in $ thousands),
    processed in filing-date order:

    * a 13F-HR, or a restatement at least half as large as the holdings so far
      (Berkshire's full re-filings), replaces everything filed before;
    * a smaller restatement replaces all lines of the CUSIPs it reports and
      adds CUSIPs not reported yet (e.g. the 2000-09-06 Shaw Communications fix);
    * a "new holdings" amendment (positions whose confidential treatment
      expired) is added, except lines that exactly repeat a line already filed;
    * an amendment without an information table changes nothing.
    """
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
    """One row per security: sums over other-manager lines, common equity only."""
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
    """Replace mistyped filing CUSIPs by the valid CUSIP the same issuer files elsewhere.

    A row with an invalid CUSIP gets a valid one only if exactly one valid
    CUSIP of an issuer with the same name stem (first 5 alphanumerics) is
    closest to the filed string (edit distance at most 2) (e.g. ``81217K100`` ->
    ``81211K100`` for Sealed Air, ``G47766101`` -> ``G4776G101``).
    """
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


# --------------------------------------------------------------------------- letters

def _massive_period_filings(end_period: pd.Timestamp) -> dict[pd.Timestamp, list[dict]]:
    """Massive 13-F rows of Berkshire grouped into filings per reported period.

    Amendment types are not in the Massive data; they are read from the cover
    page of the same accession on EDGAR.  Market values are in $ thousands for
    filings before 2023-01-03 and in dollars afterwards (SEC rule change).
    """
    lte = (end_period + pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    raw = pd.DataFrame(_f13_massive_get_all("/stocks/filings/vX/13-F", {
        "filer_cik": BRK_CIK, "filing_date.lte": lte, "limit": 1000, "sort": "filing_date.asc"}))
    if raw.empty:
        raise Holdings13FError("Massive 13-F endpoint returned no rows for Berkshire")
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
                 "sh_prn": r.shares_or_principal_type, "put_call": getattr(r, "put_call", None) or None}
                for r in group.itertuples(index=False)]
        amendment = _amendment_type(_edgar_text(accession)) if form != "13F-HR" else None
        out.setdefault(period, []).append({"accession": accession, "form": form, "filing_date": filing_date,
                                           "amendment": amendment, "rows": rows})
    return out


# --------------------------------------------------------------------------- public API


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
    """Berkshire Hathaway's common-stock holdings at each period end up to ``end_period``.

    Columns: period, issuer, title_of_class, cusip (9 characters or None),
    shares, value_usd (dollars), source ("letter", "edgar_13f", "massive_13f").
    One row per (period, security), summed over the "other included managers"
    lines; only common equity (no PRN, options, preferred, notes, warrants).

    * year-end holdings itemized in Buffett's letters for 1979..1998 where no
      13F exists for that December 31 (letters list only positions above a
      size threshold, so these periods are partial and annual);
    * EDGAR 13F-HR / 13F-HR/A for 1998Q4..2013Q1 and any later quarter the
      Massive endpoint lacks;
    * Massive 13-F rows from 2013Q2 on.

    Amendments are applied as described in ``_combine_period``.
    """
    end = pd.Timestamp(end_period)
    frames = []
    massive = _massive_period_filings(end)
    for period in sorted(massive):
        if period > EDGAR_LAST_PERIOD:
            frames.append(_aggregate(_combine_period(massive[period]), period, "massive_13f"))
    edgar = _edgar_filings()
    edgar = edgar[edgar["period"] <= end]
    covered = {f["period"].iloc[0] for f in frames if not f.empty}
    for period in sorted(edgar["period"].unique()):
        if period in covered or (period > EDGAR_LAST_PERIOD and period in massive):
            continue
        rows = _combine_period(_edgar_period_filings(edgar, period))
        frames.append(_aggregate(rows, period, "edgar_13f"))
    holdings = pd.concat([f for f in frames if not f.empty], ignore_index=True)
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


# --------------------------------------------------------------------------- tickers

REFERENCE_START = pd.Timestamp("2003-09-30")  # Massive point-in-time reference data starts here
_WHEN_ISSUED = re.compile(r"[a-z]|\.(WD|WI)$")


def _pick_ticker(results: list[dict]) -> dict | None:
    """The regular-way common/ADR listing among Massive reference results."""
    results = [r for r in results if r.get("market") == "stocks" and not _WHEN_ISSUED.search(r["ticker"])]
    if not results:
        return None
    rank = {"CS": 0, "ADRC": 1}
    return min(results, key=lambda r: (rank.get(r.get("type"), 2), len(r["ticker"]), r["ticker"]))


def _cusip_ticker(cusip: str, last_period: pd.Timestamp) -> tuple[str, str] | None:
    """(ticker, identity_date) of a CUSIP from Massive ``/v3/reference/tickers``.

    Tried in order: point in time at the last period held (moved forward to
    the start of Massive's point-in-time data, so securities that stopped
    trading before late 2003 stay unmapped), the current listing, and the
    delisted listings.
    """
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


# Hand-checked identities, each verified at runtime against Massive reference
# data (the ticker must exist on identity_date under a name containing the
# keyword).  Value None: no ticker on purpose (acquired / delisted before late
# 2003, not the same company, or no U.S. listing of the held security).
_MANUAL_CUSIPS: dict[str, tuple[str, str, str] | None] = {
    # 1998Q4 filing still used the pre-merger CUSIP; Norwest had been renamed Wells Fargo on 1998-11-02
    "949740104": ("WFC", "2003-09-30", "WELLS FARGO"),
    "22160Q102": ("COST", "2003-09-30", "COSTCO"),  # Costco Companies, renamed Costco Wholesale 1999
    "895953107": ("YUM", "2003-09-30", "YUM"),  # Tricon Global Restaurants, renamed Yum! Brands 2002
    "882848104": ("TXU", "2003-09-30", "TXU"),  # Texas Utilities Co, renamed TXU Corp 2000
    "26483B106": ("RHD", "2003-09-30", "DONNELLEY"),  # old Dun & Bradstreet, renamed R.H. Donnelley 2000
    "G4776G101": ("IR", "2008-06-30", "INGERSOLL"),  # Ingersoll-Rand Co Ltd (Bermuda), plc from 2009
}
_MANUAL_ISSUERS: list[tuple[str, tuple[str, str, str] | None]] = [
    # 13F rows whose filed CUSIP is mistyped beyond repair
    (r"NUCOR", ("NUE", "2005-06-30", "NUCOR")),
    (r"COX COMMUNICATIONS", ("COX", "2004-06-30", "COX COMMUNICATIONS")),
    (r"BANK ONE", ("ONE", "2004-03-31", "BANK ONE")),
    (r"SUPERIOR INDUSTRIES", ("SUP", "2005-06-30", "SUPERIOR INDUSTRIES")),
    # letter-era names, same company traded after 2003
    (r"AMERADA HESS", ("AHC", "2004-06-30", "AMERADA HESS")),
    (r"INTERPUBLIC", ("IPG", "2005-06-30", "INTERPUBLIC")),
    (r"KNIGHT-RIDDER", ("KRI", "2005-06-30", "KNIGHT")),
    (r"MEDIA GENERAL", ("MEG", "2010-06-30", "MEDIA GENERAL")),
    (r"SAFECO", ("SAF", "2007-06-29", "SAFECO")),
    (r"WASHINGTON POST", ("WPO", "2005-06-30", "WASHINGTON POST")),
    (r"WOOLWORTH", ("FL", "2010-06-30", "FOOT LOCKER")),  # Woolworth -> Venator -> Foot Locker
    (r"ALUMINUM COMPANY OF AMERICA", ("AA", "2010-06-30", "ALCOA INC")),  # old Alcoa Inc, not the 2016 spin-off
    (r"CLEVELAND-CLIFFS", ("CLF", "2010-06-30", "CLIFFS")),
    (r"GATX", ("GMT", "2005-06-30", "GATX")),
    (r"EXXON", ("XOM", "2005-06-30", "EXXON")),
    (r"COCA-COLA", ("KO", "2005-06-30", "COCA-COLA")),
    (r"FEDERAL HOME LOAN MORTGAGE|FREDDIE MAC", ("FRE", "2004-06-30", "FREDDIE MAC")),
    (r"GILLETTE", ("G", "2004-12-31", "GILLETTE")),  # Gillette itself (acquired by P&G in 2005), not PG
    (r"GENERAL DYNAMICS", ("GD", "2005-06-30", "GENERAL DYNAMICS")),
    (r"AMERICAN EXPRESS", ("AXP", "2005-06-30", "AMERICAN EXPRESS")),
    (r"GANNETT", ("GCI", "2005-06-30", "GANNETT")),
    (r"PNC BANK", ("PNC", "2005-06-30", "PNC")),
    (r"WALT DISNEY", ("DIS", "2005-06-30", "DISNEY")),
    (r"MCDONALD", ("MCD", "2005-06-30", "MCDONALDS")),
    (r"TRAVELERS GROUP", ("C", "2005-06-30", "CITIGROUP")),  # Travelers Group renamed Citigroup 1998
    # letter-era names without a post-2003 listing of the same company
    (r"WELLS FARGO", None),  # pre-1998 Wells Fargo was acquired by Norwest (today's WFC)
    (r"AFFILIATED PUBLICATIONS|AMERICAN BROADCASTING|GEICO|GOVERNMENT EMPLOYEES|GENERAL FOODS|"
     r"HANDY & HARMAN|KAISER ALUMINUM|OGILVY|NATIONAL DETROIT|NATIONAL STUDENT|PINKERTON|"
     r"R\. ?J\. REYNOLDS|TIMES MIRROR|ARCATA|CRUM & FORSTER|TIME, INC|NORTHWEST INDUSTRIES|BEATRICE|"
     r"CAPITAL CITIES|LEAR SIEGLER|GUINNESS", None),
]


def _verified(identity: tuple[str, str, str] | None) -> tuple[str, str] | None:
    """(ticker, identity_date) of a hand-checked identity if Massive confirms it."""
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
    """Add ``ticker`` and ``identity_date`` ('YYYY-MM-DD') to ``load_13f_holdings`` output.

    CUSIP rows are resolved with Massive ``/v3/reference/tickers?cusip=...``
    (point in time at the security's last holding period, then current, then
    delisted listings); identity_date is the date on which Massive reports
    that ticker for the CUSIP.  Rows without a resolvable CUSIP (all letter
    rows) use the hand-checked ``_MANUAL_CUSIPS`` / ``_MANUAL_ISSUERS``
    tables, each verified against Massive.  Securities that stopped trading
    before late 2003 (start of Massive's point-in-time reference data) or are
    not the same company as any later listing keep ticker None.
    Prints the share of value with a ticker per period.
    """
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
# Berkshire Hathaway annual reports: insurance float and balance sheet
# ---------------------------------------------------------------------------
REPORTS_CACHE_DIR = Path("/tmp/buffett_cache/reports")  # outside the repository
EDGAR_UA = "Research replication quantcode@limex.com"
BROWSER_UA = "Mozilla/5.0 (research replication; quantcode@limex.com)"
OLD_CIK = "0000109694"
NEW_CIK = "0001067983"

_EDGAR_LOCK = threading.Lock()
_EDGAR_LAST = [0.0]
_EDGAR_MIN_INTERVAL = 0.25  # <= 4 requests per second


class ReportExtractionError(RuntimeError):
    """A mandatory anchor or value could not be found in a source document."""


def _rep_cache_path(url: str) -> Path:
    """Map a URL to a stable, human-readable file name in the cache."""
    name = re.sub(r"^https?://", "", url)
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return REPORTS_CACHE_DIR / "raw" / name[-180:]


def _fetch(url: str) -> bytes:
    """Download ``url`` once (cached on disk) and return its raw bytes.

    Raises ``requests.HTTPError`` on any non-200 response.
    """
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
    """Return the visible text of an HTML document."""
    return BeautifulSoup(raw.decode("cp1252", errors="replace"), "html.parser").get_text()


def _pdf_pages(url: str) -> list[str]:
    """Return the extracted text of each page of a PDF (text cached on disk)."""
    txt_path = _rep_cache_path(url).with_suffix(".pages.json")
    if txt_path.exists():
        return json.loads(txt_path.read_text())
    reader = PdfReader(io.BytesIO(_fetch(url)))
    pages = [(p.extract_text() or "") for p in reader.pages]
    txt_path.write_text(json.dumps(pages))
    return pages


def _num(s: str) -> float:
    """Parse a number such as '1,266.7', '(1,234)' or '$ 2.5' into a float."""
    s = s.strip().replace("$", "").replace(",", "").replace(" ", "")
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    if s in {"-", "—", "–", ""}:
        return 0.0
    val = float(s)
    return -val if neg else val


def _require(match: re.Match | None, what: str, doc: str) -> re.Match:
    """Return ``match`` or raise ``ReportExtractionError`` naming the anchor."""
    if match is None:
        raise ReportExtractionError(f"Anchor not found: {what} in {doc}")
    return match


def _check_range(value: float, lo: float, hi: float, what: str) -> float:
    """Assert that an extracted value lies in a plausible range."""
    if not (lo <= value <= hi):
        raise ReportExtractionError(f"Implausible {what}: {value} not in [{lo}, {hi}]")
    return value


def _cached_frame(name: str, build) -> pd.DataFrame:
    """Return a parsed table cached as CSV under the reports cache directory."""
    path = REPORTS_CACHE_DIR / "parsed" / f"{name}.csv"
    if path.exists():
        return pd.read_csv(path)
    df = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


# ---------------------------------------------------------------------------
# Insurance float and cost of float
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# SEC EDGAR helpers
# ---------------------------------------------------------------------------


def _edgar_10k_index() -> dict[int, tuple[str, str, str]]:
    """Map fiscal year -> (cik, accession number, primary document) for Berkshire's 10-K filings."""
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
    """Convert (possibly HTML) filing content to text with one table row / paragraph per line."""
    if not re.search(r"<(html|table|div|p)\b", raw[:200_000], re.I):
        return raw
    soup = BeautifulSoup(raw, "html.parser")
    for tr in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        tr.replace_with(" ".join(c for c in cells if c) + "\n")
    text = soup.get_text("\n")
    text = text.replace("\xa0", " ")
    return re.sub(r"[ \t]+", " ", text)


def _edgar_10k_text(fiscal_year: int) -> tuple[str, str]:
    """Plain text of Berkshire's 10-K for ``fiscal_year`` and a short source label.

    1993-2001 filings incorporate the financial statements by reference to the annual report
    (Exhibit 13), so the complete submission text file is used; from 2002 on the primary
    document contains the financial statements.
    """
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


# ---------------------------------------------------------------------------
# Balance sheet parsing (10-K text)
# ---------------------------------------------------------------------------

_TRAIL_NUM = re.compile(r"\s*(\$?\s*(?:\(\s*[\d,]+(?:\.\d+)?\s*\)|\d[\d,]*(?:\.\d+)?|—|--))\s*$")
_APOS = r"\S{0,3}"


# Balance sheets with three columns: fiscal year -> (column years, index of the audited FY column).
_BS_THREE_COLUMNS = {2005: ((2005, 2005, 2004), 1), 2006: ((2006, 2005, 2005), 0)}


def _split_row(line: str, max_vals: int = 3) -> tuple[str, list[float]]:
    """Split a statement row into (label, trailing numeric values)."""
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
    """Return the consolidated balance sheet text of ``fy`` and the unit scale to $ millions."""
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
    """Extract balance-sheet fields ($ millions) from the FY ``fy`` 10-K.

    Uses the current-year column, or the prior-year column when ``prior_column`` is True (then the
    record is for fiscal year ``fy - 1``).
    """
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
    cash = pick(r"^Cash and cash equivalents$", total=True)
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


def _shares_a_equiv(fy: int) -> tuple[float, str]:
    """Class-A-equivalent shares outstanding at year-end ``fy`` from the FY ``fy`` 10-K.

    1996+: Berkshire's own statement "on an equivalent Class A common stock basis, there are N
    shares outstanding" (= class A + class B/30, or B/1500 after the January 2010 split; the
    2009 10-K already reports B shares on the post-split basis). For 2002+ the class A / class B
    counts of the common stock note are used to re-compute and cross-check that figure.
    1993-1995 (class A only): issued shares less treasury shares from the balance sheet.
    """
    text, doc = _edgar_10k_text(fy)
    flat = re.sub(r"\s+", " ", text)
    if fy >= 1996:
        m = _require(re.search(_SHARES_SENTENCE.format(fy=fy), flat, re.I), "class A equivalent shares sentence", doc)
        shares = _num(m.group(1))
        row = re.search(rf"Balance (?:at )?December 31, {fy} ((?:\(?\s?[\d,]+\s?\)? ?)+)", flat)
        if fy >= 2002 and row:
            nums = [_num(x) for x in re.findall(r"\(\s?[\d,]+\s?\)|[\d,]{3,}", row.group(1))]
            if len(nums) in (2, 6):
                a, bsh = (nums[0], nums[1]) if len(nums) == 2 else (nums[2], nums[5])
                recomputed = a + bsh / (1500 if bsh > 1e8 else 30)
                if abs(recomputed - shares) > 2:
                    raise ReportExtractionError(f"FY{fy} shares {shares} != A + B/ratio {recomputed} in {doc}")
        return shares, f"{doc}, 'equivalent Class A common stock basis' sentence"
    block, _ = _balance_sheet_block(text, fy, doc)
    flat_bs = re.sub(r"\s+", " ", block)
    issued = _require(re.search(r"Issued ([\d,]+) shares", flat_bs), "issued shares", doc)
    treas = _require(re.search(rf"\(([\d,]+) shares(?: in {fy})?[;)]", flat_bs), "treasury shares", doc)
    return _num(issued.group(1)) - _num(treas.group(1)), f"{doc}, balance sheet issued less treasury shares"


def _xbrl_fy_value(facts: dict, tag: str, fy: int) -> float:
    """Instant value of us-gaap ``tag`` at December 31 of ``fy`` as filed in the FY ``fy`` 10-K ($ millions).

    Later 10-Ks may restate prior-year values, so only facts of the original filing (fy, FY) are used.
    """
    units = facts["facts"]["us-gaap"].get(tag, {}).get("units", {}).get("USD", [])
    vals = {u["val"] for u in units if u.get("end") == f"{fy}-12-31" and u.get("form") == "10-K"
            and u.get("fy") == fy and u.get("fp") == "FY"}
    if not vals:
        return float("nan")
    if len({round(v / 1e6) for v in vals}) > 1:
        raise ReportExtractionError(f"Conflicting XBRL values for {tag} FY{fy}: {sorted(vals)}")
    return vals.pop() / 1e6


def _xbrl_cross_check(rec: dict, facts: dict) -> None:
    """Compare parsed 10-K figures with EDGAR XBRL company facts (2009+); raise on > 0.5% gaps."""
    fy = rec["fiscal_year"]
    pairs = {"total_assets_musd": "Assets", "total_liabilities_musd": "Liabilities",
             "shareholders_equity_musd": "StockholdersEquity"}
    for col, tag in pairs.items():
        x = _xbrl_fy_value(facts, tag, fy)
        if pd.isna(x):
            raise ReportExtractionError(f"XBRL fact {tag} missing for FY{fy}")
        if abs(x - rec[col]) > 0.005 * abs(x):
            raise ReportExtractionError(f"FY{fy} {col}: 10-K text {rec[col]} vs XBRL {tag} {x}")


def _selected_data_1989_1992() -> list[dict]:
    """Year-end data 1989-1992 from 'Selected Financial Data for the Past Five Years' of the FY1993 10-K."""
    text, doc = _edgar_10k_text(1993)
    m = _require(re.search(r"SELECTED FINANCIAL DATA FOR THE PAST FIVE YEARS(.{0,6000}?)Shareholders' equity per\s+"
                           r"outstanding share[ .]*((?:\$?\s*[\d,]+\s+){5})", text, re.S), "selected data table", doc)
    body = m.group(1)
    if not re.search(r"in thousands", body[:300]) or not re.search(r"1993\s+1992\s+1991\s+1990\s+1989", body):
        raise ReportExtractionError(f"Unexpected header of selected financial data in {doc}")

    def five(label: str) -> list[float]:
        r = _require(re.search(label + r"[ .]*((?:\$?\s*[\d,]+\s+){5})", body, re.S), label, doc)
        return [_num(v) for v in re.findall(r"[\d,]+", r.group(1))]

    assets = [v / 1e3 for v in five(r"Total assets")]
    debt = [v / 1e3 for v in five(r"and other debt \(2\)")]
    equity = [v / 1e3 for v in five(r"Shareholders' equity")]
    bvps = [_num(v) for v in re.findall(r"[\d,]+", m.group(2))]
    out = []
    for i, fy in enumerate([1993, 1992, 1991, 1990, 1989]):
        if fy == 1993:
            continue
        out.append({
            "fiscal_year": fy, "total_assets_musd": assets[i], "shareholders_equity_musd": equity[i],
            "debt_musd": debt[i], "shares_a_equiv": round(equity[i] * 1e6 / bvps[i]),
            "source": f"{doc}, Selected Financial Data (5 years); shares = equity / equity per share "
                      "(rounded to $1, so shares are approximate to ~0.02%); debt excludes finance businesses",
        })
    return out


def _shares_1992() -> tuple[float, str]:
    """Year-end 1992 shares: issued less treasury shares from the FY1993 10-K balance sheet."""
    text, doc = _edgar_10k_text(1993)
    flat = re.sub(r"\s+", " ", _balance_sheet_block(text, 1993, doc)[0])
    issued = _require(re.search(r"Issued [\d,]+ shares in 1993; ([\d,]+) shares in 1992", flat), "1992 issued shares", doc)
    treas = _require(re.search(r"\([\d,]+ shares in 1993; ([\d,]+) shares in 1992\)", flat), "1992 treasury shares", doc)
    return _num(issued.group(1)) - _num(treas.group(1)), f"{doc}, balance sheet issued less treasury shares (1992 column)"


_BS_COLUMNS = ["fiscal_year", "total_assets_musd", "total_liabilities_musd", "shareholders_equity_musd", "cash_musd",
               "debt_musd", "shares_a_equiv", "deferred_taxes_musd", "source"]


def _build_balance_sheet_history() -> pd.DataFrame:
    """Assemble the 1976-2016 balance sheet table (see ``load_balance_sheet_history``)."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        recs = list(pool.map(_parse_balance_sheet, range(1993, 2017)))
        shares = dict(zip(range(1993, 2017), pool.map(_shares_a_equiv, range(1993, 2017))))
    facts = json.loads(_fetch(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{NEW_CIK}.json"))
    rows: dict[int, dict] = {}
    for rec in recs:
        fy = rec["fiscal_year"]
        if fy >= 2009:
            _xbrl_cross_check(rec, facts)
            rec["source"] += "; assets/liabilities/equity match XBRL company facts"
        rec["shares_a_equiv"], share_src = shares[fy]
        rec["source"] += f"; shares: {share_src.split(', ', 1)[1]}"
        rows[fy] = rec
    rec92 = _parse_balance_sheet(1993, prior_column=True)
    rec92["shares_a_equiv"], share_src = _shares_1992()
    rec92["source"] += f"; shares: {share_src.split(', ', 1)[1]}"
    rows[1992] = rec92
    selected = _selected_data_1989_1992()
    for rec in selected:
        if rec["fiscal_year"] == 1992:
            for col in ("total_assets_musd", "shareholders_equity_musd", "debt_musd"):
                if abs(rec[col] - rec92[col]) > 0.5:
                    raise ReportExtractionError(f"1992 {col}: selected data {rec[col]} vs balance sheet {rec92[col]}")
        else:
            rows[rec["fiscal_year"]] = rec
    for fy in range(1976, 1989):
        rows[fy] = {"fiscal_year": fy, "source": "not available: no 10-K on EDGAR before fiscal 1993 "
                                                 "(selected data reach back to 1989)"}
    df = pd.DataFrame([rows[fy] for fy in sorted(rows)]).reindex(columns=_BS_COLUMNS)
    for fy, assets in zip(df["fiscal_year"], df["total_assets_musd"]):
        if pd.notna(assets):
            guide = 10_000 * 62 ** ((fy - 1993) / 23)  # rough path: ~$10bn (1993) to ~$620bn (2016)
            _check_range(assets, 0.3 * guide, 6 * guide, f"total assets FY{fy}")
    return df


def load_balance_sheet_history() -> pd.DataFrame:
    """Berkshire Hathaway year-end balance sheet data, fiscal years 1976-2016, from original documents.

    Columns ($ millions unless stated): ``fiscal_year`` (int), ``total_assets_musd``,
    ``total_liabilities_musd``, ``shareholders_equity_musd`` (Berkshire shareholders' equity,
    excluding minority / noncontrolling interests), ``cash_musd`` (sum of all "Cash and cash
    equivalents" lines of the consolidated balance sheet across business groups, as reported in
    that year's 10-K; U.S. Treasury Bills shown separately from 2016 on are excluded),
    ``debt_musd`` (sum of all "Notes payable and other borrowings" lines; up to 2001 the single
    line "Borrowings under investment agreements and other debt", which excludes the finance
    businesses' borrowings), ``shares_a_equiv`` (class-A-equivalent shares outstanding at
    year-end), ``deferred_taxes_musd`` (balance sheet line "Income taxes[, principally
    deferred]", which also includes a small current tax payable), ``source`` (str).

    Coverage and sources:
      * 1993-2016: consolidated balance sheet of each fiscal year's 10-K on SEC EDGAR (complete
        submission text for 1993-2001, primary document from 2002); liabilities from the "Total
        liabilities" row or, before 2002, the unlabelled liabilities subtotal. A consistency check
        requires total assets = liabilities + minority interests + equity within 2%. For
        2009-2016 assets, liabilities and equity are cross-checked against EDGAR XBRL company
        facts (0.5% tolerance). Shares: Berkshire's stated class A equivalent count (1996+,
        cross-checked as A + B/30, or B/1500 after the January 2010 split, for 2002+), issued less
        treasury shares for 1993-1995 (class A only).
      * 1992: prior-year column of the FY1993 10-K balance sheet.
      * 1989-1991: "Selected Financial Data" of the FY1993 10-K (total assets, borrowings,
        equity; shares = equity / equity per share). Liabilities, cash and deferred taxes: NaN.
      * 1976-1988: not available (all NaN); no 10-K of those years is on EDGAR.
    The paper's cash corrections for 1985 and 1987 fall in the unavailable years.

    Raises ``requests.HTTPError`` on download failures and ``ReportExtractionError`` when an
    anchor is missing or a value fails a plausibility check.
    """
    return _cached_frame("balance_sheet_history_v2", _build_balance_sheet_history)


# ---------------------------------------------------------------------------
# Insurance float and underwriting results (10-K filings on SEC EDGAR)
# ---------------------------------------------------------------------------
# Pre-tax underwriting result rows of the 10-K insurance discussion: 10-K fiscal year ->
# (row-label regex anchored at the line start, fiscal years of the three columns). The row
# reports the total of all insurance underwriting units, in $ millions.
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
    """Pre-tax underwriting gain (+) or loss (-) by year from the 10-K of fiscal year ``fy``."""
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
    """Year-end float ($ millions) by year stated in the 10-K of fiscal year ``fy``."""
    text = re.sub(r"\s+", " ", _edgar_10k_text(fy)[0])
    found: dict[int, float] = {}
    for sentence in _FLOAT_SENTENCE.finditer(text):
        window = text[sentence.start():sentence.start() + 400]
        cut = re.search(r"\.\s+[A-Z]", window)
        window = window[:cut.start()] if cut else window
        for amount, year in _FLOAT_PAIR.findall(window):
            found.setdefault(int(year), float(amount) * 1000.0)
    return found


def _build_float_history() -> pd.DataFrame:
    """Assemble the float table (see ``load_float_history``)."""
    underwriting: dict[int, tuple[float, int]] = {}
    for fy in sorted(_UNDERWRITING_ROWS):
        for year, value in _underwriting_row(fy).items():
            underwriting[year] = (value, fy)  # later filings restate earlier years
    floats: dict[int, tuple[float, int]] = {}
    for fy in range(1993, 2018):
        for year, value in _float_mentions(fy).items():
            if year in floats:
                first, _ = floats[year]
                if abs(value - first) > 0.1 * first:
                    raise ReportExtractionError(f"float {year}: {value} (10-K {fy}) vs {first}")
            else:
                floats[year] = (value, fy)  # contemporaneous, most precise statement
    years = range(min(floats), 2018)
    rows = []
    for year in years:
        uw, uw_doc = underwriting.get(year, (float("nan"), None))
        fl, fl_doc = floats.get(year, (float("nan"), None))
        rows.append({"year": year, "float_musd": fl, "underwriting_gain_musd": uw,
                     "source": f"float: 10-K FY{fl_doc}; underwriting: 10-K FY{uw_doc}"})
    df = pd.DataFrame(rows)
    for year, value in zip(df["year"], df["float_musd"]):
        if pd.notna(value):
            _check_range(value, 500.0, 200_000.0, f"float {year}")
    return df


def load_float_history() -> pd.DataFrame:
    """Berkshire's year-end insurance float and pre-tax underwriting result, from 10-K filings.

    Columns: ``year`` (int), ``float_musd`` (year-end float, $ millions, as stated in the
    insurance discussion of the contemporaneous 10-K, NaN where no statement exists),
    ``underwriting_gain_musd`` (pre-tax underwriting gain, negative for a loss, $ millions,
    from the latest 10-K that reports the year), ``source`` (str).
    Coverage: float from 1990 (first year stated in the fiscal 1993 10-K), underwriting
    results from 1991; no earlier 10-K is on EDGAR.
    """
    return _cached_frame("float_history_v1", _build_float_history)


# ---------------------------------------------------------------------------
# Benchmark interest rates (Massive economy endpoints)
# ---------------------------------------------------------------------------
_RATE_ENDPOINTS = {
    "fed_funds": ("/fed/v1/funding-conditions", "effective_fed_funds_rate"),
    "treasury_10y": ("/fed/v1/treasury-yields", "yield_10_year"),
    "treasury_3m": ("/fed/v1/treasury-yields", "yield_3_month"),
}


def load_annual_rates(start_year: int, end_year: int) -> pd.DataFrame:
    """Calendar-year averages (percent per year) of daily benchmark rates from Massive.

    Columns: fed_funds (effective federal funds rate), treasury_10y (10-year constant
    maturity yield), treasury_3m (3-month constant maturity yield; NaN before Massive's
    first observation). Index: year (int).
    """
    path = REFERENCE_CACHE_DIR / f"annual_rates_{start_year}_{end_year}.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0)
    out = {}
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
    rates = pd.DataFrame(out).reindex(range(start_year, end_year + 1))
    rates.index.name = "year"
    REFERENCE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rates.to_csv(path)
    return rates
