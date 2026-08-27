"""Price / cash-rate / options-benchmark loaders.

SPY/TLT come from yfinance (demo-grade; see provenance notes). Cash is the
CBOE 13-week T-bill yield (^IRX). Option overlays come from CBOE's published
CSV history (PPUT / CLL / CLLZ).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from io import StringIO

import pandas as pd
import requests
import yfinance as yf

from config import (
    CACHE_FILE,
    CASH_CACHE_FILE,
    CASH_TICKER,
    CBOE_OPTIONS_URLS,
    DATA_DIR,
    OPTIONS_CACHE_FILE,
    PROVENANCE_FILE,
    START_DATE,
    TICKERS,
    TRADING_DAYS_PER_YEAR,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _flatten_yf_columns(df: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Reduce yfinance output to a flat DataFrame with one column per ticker."""
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            df = df["Close"]
        elif "Close" in df.columns.get_level_values(1):
            df = df.xs("Close", axis=1, level=1)
        else:
            raise ValueError(f"Cannot find 'Close' in yfinance columns: {df.columns}")
    else:
        if "Close" in df.columns:
            df = df[["Close"]]
            df.columns = tickers[:1]
    return df[tickers]


def _yf_download(tickers: list[str], start: str) -> pd.DataFrame:
    """Download with a plain-requests fallback for sandboxes that block curl_cffi."""
    raw = yf.download(
        tickers, start=start, auto_adjust=True, progress=False, group_by="column",
    )
    if raw is None or raw.empty:
        logger.warning("Default yfinance session failed; retrying with plain requests session")
        sess = requests.Session()
        sess.headers.update({"User-Agent": "Mozilla/5.0"})
        raw = yf.download(
            tickers, start=start, auto_adjust=True, progress=False,
            group_by="column", session=sess,
        )
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance returned empty data for {tickers}")
    return raw


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_provenance(entries: dict) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    payload = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": (
            "Demo-grade data. yfinance is scraped/unlicensed and Yahoo's adjusted "
            "history can be silently revised. SPY/TLT embed ETF fees and tracking "
            "error. For client-adjacent work use licensed index/futures data and "
            "FRED cash. Option benchmarks are CBOE published total-return indices."
        ),
        "files": entries,
    }
    with open(PROVENANCE_FILE, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info("Wrote provenance to %s", PROVENANCE_FILE)


# ---------------------------------------------------------------------------
# Prices (SPY / TLT)
# ---------------------------------------------------------------------------

def load_prices(refresh: bool = False) -> pd.DataFrame:
    """Return adjusted-close prices for SPY and TLT, indexed by date."""
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(CACHE_FILE) and not refresh:
        logger.info("Cache hit: loading prices from %s", CACHE_FILE)
        df = pd.read_parquet(CACHE_FILE)
        logger.info(
            "Loaded %d rows from cache (range %s to %s)",
            len(df), df.index.min().date(), df.index.max().date(),
        )
        return df

    logger.info("Fetching %s from yfinance starting %s", TICKERS, START_DATE)
    raw = _yf_download(TICKERS, START_DATE)
    df = _flatten_yf_columns(raw, TICKERS)
    df = df.dropna(how="any")
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    df.index.name = "date"

    df.to_parquet(CACHE_FILE)
    logger.info(
        "Fetch complete: %d rows saved to %s (range %s to %s)",
        len(df), CACHE_FILE, df.index.min().date(), df.index.max().date(),
    )
    return df


# ---------------------------------------------------------------------------
# Cash (3m T-bill → daily simple rate)
# ---------------------------------------------------------------------------

def _irx_to_daily(irx_pct: pd.Series) -> pd.Series:
    """Convert ^IRX annualized discount yield (%) to a daily simple rate.

    Desk convention for daily equity backtests: rf_daily = (y/100) / 252.
    This is the rate earned by the cash leg and paid on exposure above 1.
    """
    return (irx_pct.astype(float) / 100.0) / TRADING_DAYS_PER_YEAR


def load_cash_rate(
    index: pd.DatetimeIndex | None = None,
    refresh: bool = False,
) -> pd.Series:
    """Daily risk-free rate aligned to `index` (ffill; leading NaNs → 0).

    Source: yfinance ^IRX (CBOE 13-week T-bill yield). Cached to parquet.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(CASH_CACHE_FILE) and not refresh:
        logger.info("Cache hit: loading cash rate from %s", CASH_CACHE_FILE)
        daily = pd.read_parquet(CASH_CACHE_FILE)["rf"]
    else:
        logger.info("Fetching %s from yfinance starting %s", CASH_TICKER, START_DATE)
        raw = _yf_download([CASH_TICKER], START_DATE)
        flat = _flatten_yf_columns(raw, [CASH_TICKER])
        flat.index = pd.DatetimeIndex(flat.index).tz_localize(None)
        flat.index.name = "date"
        daily = _irx_to_daily(flat[CASH_TICKER]).rename("rf")
        daily.to_frame().to_parquet(CASH_CACHE_FILE)
        logger.info(
            "Cash rate cached: %d rows (%s to %s)",
            len(daily), daily.index.min().date(), daily.index.max().date(),
        )

    if index is None:
        return daily.fillna(0.0)

    aligned = daily.reindex(index).ffill().fillna(0.0)
    aligned.name = "rf"
    return aligned


# ---------------------------------------------------------------------------
# Options benchmarks (CBOE CSV)
# ---------------------------------------------------------------------------

def _fetch_cboe_csv(name: str, url: str) -> pd.Series:
    logger.info("Fetching CBOE %s from %s", name, url)
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    date_col = next(c for c in df.columns if c.upper() == "DATE")
    val_col = next(c for c in df.columns if c.upper() == name.upper())
    s = pd.Series(
        df[val_col].astype(float).values,
        index=pd.to_datetime(df[date_col], format="%m/%d/%Y"),
        name=name,
    )
    s.index = pd.DatetimeIndex(s.index).tz_localize(None)
    s = s.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s


def load_options_benchmarks(refresh: bool = False) -> pd.DataFrame:
    """CBOE PPUT / CLL / CLLZ total-return levels, indexed by date."""
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(OPTIONS_CACHE_FILE) and not refresh:
        logger.info("Cache hit: loading options benchmarks from %s", OPTIONS_CACHE_FILE)
        return pd.read_parquet(OPTIONS_CACHE_FILE)

    series = []
    for name, url in CBOE_OPTIONS_URLS.items():
        series.append(_fetch_cboe_csv(name, url))
    df = pd.concat(series, axis=1).sort_index()
    # Restrict to the analysis window; keep NaNs where an index hadn't started
    # yet (CLL begins 2008) so callers can dropna per-column.
    df = df.loc[START_DATE:]
    df.index.name = "date"
    df.to_parquet(OPTIONS_CACHE_FILE)
    logger.info(
        "Options benchmarks cached: %d rows, columns %s",
        len(df), list(df.columns),
    )
    return df


def refresh_all_caches() -> dict:
    """Re-fetch everything and rewrite provenance (hash + UTC timestamp)."""
    prices = load_prices(refresh=True)
    cash = load_cash_rate(index=prices.index, refresh=True)
    opts = load_options_benchmarks(refresh=True)
    entries = {}
    for path, source in [
        (CACHE_FILE, "yfinance SPY/TLT auto_adjust=True"),
        (CASH_CACHE_FILE, "yfinance ^IRX (13w T-bill)"),
        (OPTIONS_CACHE_FILE, "CBOE CDN CSV (PPUT/CLL/CLLZ)"),
    ]:
        entries[path] = {
            "sha256": _sha256_file(path),
            "source": source,
            "rows": int(pd.read_parquet(path).shape[0]),
        }
    _write_provenance(entries)
    return {"prices": prices, "cash": cash, "options": opts}


if __name__ == "__main__":
    prices = load_prices()
    rf = load_cash_rate(index=prices.index)
    opts = load_options_benchmarks()
    print(f"Prices:  {prices.index.min().date()} → {prices.index.max().date()}  "
          f"({len(prices)} rows)")
    print(f"Cash rf: mean daily {rf.mean():.6%}  "
          f"(~{rf.mean() * TRADING_DAYS_PER_YEAR:.2%} ann.)")
    print(f"Options: {list(opts.columns)}  "
          f"non-null counts {opts.notna().sum().to_dict()}")
