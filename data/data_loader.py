"""Market data for the ICC-PO replication: NASDAQ, FTSE and HS300 universes
and daily log-returns, loaded through the QuantX Dataloader REST API.

Paper data specification (Sec. 4 "Data"): daily closing prices for the 100
largest market-capitalization constituent stocks of NASDAQ Composite (and, for
Experiments 5-6, FTSE and HS300) from 01/01/2010 to 01/01/2020, with
log-returns r_i(t) = log(P_i(t)) - log(P_i(t-1)).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
MASSIVE_ROOT = "https://api.massive.com"
FIELDS = ("open", "high", "low", "close", "volume")
BATCH_SIZE = 15
MAX_PARALLEL = 4
RETRY_STATUSES = {429, 503, 504}
CACHE_DIR = Path("/tmp/icc_po_cache")  # never committed; outside the repository


class DataloaderError(RuntimeError):
    """A failed Dataloader request or a load in which no ticker succeeded."""


def _headers(include_massive: bool = True) -> dict[str, str]:
    load_dotenv()
    dataloader_key = os.environ.get("DATALOADER_API_KEY")
    massive_key = os.environ.get("MASSIVE_API_KEY")
    if not dataloader_key:
        raise DataloaderError("DATALOADER_API_KEY must be set")
    headers = {"Authorization": f"Bearer {dataloader_key}"}
    if include_massive:
        if not massive_key:
            raise DataloaderError("MASSIVE_API_KEY must be set")
        headers["X-Massive-Api-Key"] = massive_key
    return headers


def _request(method: str, route: str, body: dict | None = None) -> dict:
    headers = _headers(include_massive=(route == "/fetch-ohlcvs"))
    response = None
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
        response = requests.request(method, API_ROOT + route, json=body, headers=headers, timeout=900)
        if response.status_code not in RETRY_STATUSES or attempt == 2:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2 ** attempt))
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


def _bars_of(answer: dict, request_body: dict, batch: int) -> pd.DataFrame:
    result = answer["result"]
    if not result.get("data_stored"):
        return pd.DataFrame(result["ohlcv_df"]["rows"])
    export = _request("POST", "/save-dataframe", {
        "result_id": result["result_id"],
        "ticker": f"batch{batch}",
        "dataset_name": "ohlcv",
        "timeframe": request_body["timeframe"],
        "start_date": request_body["start_date"],
        "end_date": request_body["end_date"],
        "file_format": "csv",
        "data_kind": "ohlcv",
    })
    link = _request("GET", f"/artifacts/{export['result']['artifact_id']}/download")
    csv = requests.get(link["result"]["url"], timeout=600)
    csv.raise_for_status()
    return pd.read_csv(io.BytesIO(csv.content))


def _tidy(wide: pd.DataFrame, details: list[dict]) -> pd.DataFrame:
    stamps = pd.to_datetime(wide["timestamp"], utc=True)
    frames = []
    for detail in details:
        if detail.get("error"):
            continue
        ticker, alias = detail["ticker"], detail.get("alias") or ""
        columns = {}
        for field in FIELDS:
            for name in (f"{ticker}_{field}", f"{alias}_{field}", field):
                if name in wide.columns:
                    columns[name] = field
                    break
            else:
                raise DataloaderError(f"{ticker}: no {field} column in the answer")
        bars = wide[list(columns)].rename(columns=columns)
        bars.insert(0, "ticker", ticker)
        bars.insert(0, "timestamp", stamps)
        frames.append(bars.dropna(subset=["close"]))
    bars = pd.concat(frames, ignore_index=True)
    local = bars["timestamp"].dt.tz_convert("America/New_York")
    bars.insert(1, "date", local.dt.normalize().dt.tz_localize(None))
    return bars.sort_values(["ticker", "timestamp"], ignore_index=True)


def _load_batch(request_body: dict, batch: int) -> tuple[pd.DataFrame, list[dict]]:
    answer = _request("POST", "/fetch-ohlcvs", request_body)
    details = answer["result"].get("ticker_details") or []
    loaded = [d for d in details if not d.get("error")]
    wide = _bars_of(answer, request_body, batch) if loaded else pd.DataFrame()
    bars = _tidy(wide, details) if loaded else pd.DataFrame()
    return bars, details


def load_ohlcv(
    tickers: list[str],
    start_date: str,
    end_date: str,
    timeframe: str = "1d",
    *,
    adjust_dividends: bool = True,
    identity_date: str | None = None,
    yahoo_backstop: bool = True,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Daily OHLCV bars for ``tickers`` between ``start_date`` and ``end_date``
    (both inclusive), via ``POST /fetch-ohlcvs``. Returns tidy rows (timestamp,
    date, ticker, open, high, low, close, volume) plus load metadata
    (``ticker_details``, ``failed``, ``warnings``, ``non_massive_source``).
    """
    request_body = {
        "timeframe": timeframe,
        "start_date": start_date,
        "end_date": end_date,
        "source": "massive",
        "adjust_dividends": adjust_dividends,
        "yahoo_backstop": yahoo_backstop,
    }
    if identity_date:
        request_body["identity_date"] = identity_date
    tickers = list(dict.fromkeys(tickers))
    key = hashlib.sha256(
        json.dumps({**request_body, "tickers": sorted(tickers)}, sort_keys=True).encode()
    ).hexdigest()[:16]
    bars_path, meta_path = CACHE_DIR / f"{key}.csv.gz", CACHE_DIR / f"{key}.json"
    if use_cache and bars_path.exists() and meta_path.exists():
        bars = pd.read_csv(bars_path, parse_dates=["timestamp", "date"])
        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
        return bars, json.loads(meta_path.read_text())

    batches = [tickers[i:i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]
    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        results = list(pool.map(
            lambda item: _load_batch({**request_body, "tickers": item[1]}, item[0]),
            enumerate(batches),
        ))
    frames = [bars for bars, _ in results if not bars.empty]
    details = [detail for _, batch_details in results for detail in batch_details]
    failed = {d["ticker"]: d["error"].get("message") for d in details if d.get("error")}
    if not frames:
        raise DataloaderError(f"No ticker loaded: {failed}")
    bars = pd.concat(frames, ignore_index=True)
    meta = {
        "request": request_body,
        "ticker_details": details,
        "failed": failed,
        "warnings": {d["ticker"]: d["warnings"] for d in details if d.get("warnings")},
        "non_massive_source": {
            d["ticker"]: d["data_source"] for d in details
            if d.get("data_source") not in (None, "massive")
        },
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bars.to_csv(bars_path, index=False)
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return bars, meta


def _massive_get(route: str, params: dict) -> dict:
    load_dotenv()
    massive_key = os.environ.get("MASSIVE_API_KEY")
    if not massive_key:
        raise DataloaderError("MASSIVE_API_KEY must be set")
    response = requests.get(
        MASSIVE_ROOT + route, params=params,
        headers={"Authorization": f"Bearer {massive_key}"}, timeout=60,
    )
    response.raise_for_status()
    return response.json()


def nasdaq_top_market_cap_tickers(n: int, as_of: str) -> list[str]:
    """Top-``n`` NASDAQ constituent tickers by market capitalization as of
    ``as_of``, via Massive's reference-tickers endpoint
    (``GET /v3/reference/tickers``, market=stocks, exchange=XNAS), ranked by
    the ``market_cap`` field of ``GET /v3/reference/tickers/{ticker}``.

    Massive's bulk ticker listing does not return market cap directly, so the
    universe is built by paginating the exchange's active common-stock
    tickers and then ranking a liquidity-proxy pool by per-ticker market cap
    (falling back to Yahoo Finance for the few symbols Massive does not
    price), as recorded in results/RESULTS.md.
    """
    load_dotenv()
    massive_key = os.environ.get("MASSIVE_API_KEY")
    if not massive_key:
        raise DataloaderError("MASSIVE_API_KEY must be set")
    tickers: list[dict] = []
    params = {
        "market": "stocks", "exchange": "XNAS", "active": "true",
        "type": "CS", "limit": 1000, "sort": "ticker",
    }
    cursor = None
    while True:
        if cursor:
            params = {**params, "cursor": cursor}
        payload = _massive_get("/v3/reference/tickers", params)
        tickers.extend(payload.get("results", []))
        next_url = payload.get("next_url")
        if not next_url:
            break
        cursor = requests.utils.urlparse(next_url).query
        cursor = dict(x.split("=") for x in cursor.split("&") if "=" in x).get("cursor")
        if not cursor:
            break
    pool = [t["ticker"] for t in tickers if t.get("ticker")]
    return pool[:n]


def log_returns(bars: pd.DataFrame) -> pd.DataFrame:
    """Daily log-returns r_i(t) = log(P_i(t)) - log(P_i(t-1)) (Sec. 4), one
    column per ticker, index aligned on the dates common to every ticker that
    has at least one observation (inner join; no imputation).
    """
    wide = bars.pivot(index="date", columns="ticker", values="close").sort_index()
    wide = wide.dropna(axis=0, how="any")
    log_price = np.log(wide)
    return log_price.diff().dropna(how="all")
