"""Price data loader. Fetches SPY/TLT adjusted close from yfinance, caches to parquet."""

from __future__ import annotations

import logging
import os

import pandas as pd
import yfinance as yf

from config import CACHE_FILE, DATA_DIR, START_DATE, TICKERS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _flatten_yf_columns(df: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Reduce yfinance output to a flat DataFrame with one column per ticker.

    Recent yfinance versions return MultiIndex columns like ('Close', 'SPY'). We
    take the 'Close' field (which, with auto_adjust=True, is already split- and
    dividend-adjusted) and flatten to a single-level frame ['SPY', 'TLT', ...].
    """
    if isinstance(df.columns, pd.MultiIndex):
        # MultiIndex layout varies: ('Close','SPY') or ('SPY','Close'). Locate 'Close'.
        if "Close" in df.columns.get_level_values(0):
            df = df["Close"]
        elif "Close" in df.columns.get_level_values(1):
            df = df.xs("Close", axis=1, level=1)
        else:
            raise ValueError(f"Cannot find 'Close' in yfinance columns: {df.columns}")
    else:
        # Single ticker case: yfinance returns flat OHLCV columns.
        if "Close" in df.columns:
            df = df[["Close"]]
            df.columns = tickers[:1]
    # Reorder to match requested ticker order; drop anything extraneous.
    df = df[tickers]
    return df


def load_prices(refresh: bool = False) -> pd.DataFrame:
    """Return adjusted-close prices for SPY and TLT, indexed by date.

    Caches to parquet on first call. If the cache exists and refresh=False,
    loads from disk. Otherwise re-fetches from yfinance and overwrites the cache.

    Parameters
    ----------
    refresh : bool
        If True, ignore cache and re-fetch from yfinance.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by trading date, columns ['SPY', 'TLT'], no NaNs.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(CACHE_FILE) and not refresh:
        logger.info("Cache hit: loading prices from %s", CACHE_FILE)
        df = pd.read_parquet(CACHE_FILE)
        logger.info("Loaded %d rows from cache (range %s to %s)",
                    len(df), df.index.min().date(), df.index.max().date())
        return df

    logger.info("Cache miss (or refresh requested): fetching %s from yfinance starting %s",
                TICKERS, START_DATE)
    # Try the default yfinance session first; if it fails (some sandboxes block the
    # curl_cffi browser-impersonation TLS fingerprint), fall back to a plain requests
    # session which negotiates standard TLS.
    raw = yf.download(
        TICKERS,
        start=START_DATE,
        auto_adjust=True,   # Close already includes splits & dividends
        progress=False,
        group_by="column",
    )
    if raw is None or raw.empty:
        logger.warning("Default yfinance session failed; retrying with plain requests session")
        import requests
        sess = requests.Session()
        sess.headers.update({"User-Agent": "Mozilla/5.0"})
        raw = yf.download(
            TICKERS,
            start=START_DATE,
            auto_adjust=True,
            progress=False,
            group_by="column",
            session=sess,
        )
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned empty data after fallback")

    df = _flatten_yf_columns(raw, TICKERS)
    df = df.dropna(how="any")  # drop any date where either ticker is missing
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)  # parquet doesn't like tz info
    df.index.name = "date"

    df.to_parquet(CACHE_FILE)
    logger.info("Fetch complete: %d rows saved to %s (range %s to %s)",
                len(df), CACHE_FILE, df.index.min().date(), df.index.max().date())
    return df


if __name__ == "__main__":
    prices = load_prices()
    print()
    print(f"Date range:  {prices.index.min().date()}  to  {prices.index.max().date()}")
    print(f"Total rows:  {len(prices)}")
    print(f"Columns:     {list(prices.columns)}")
    print(f"NaN counts:  {prices.isna().sum().to_dict()}")
    print()
    print("First 5 rows:")
    print(prices.head())
    print()
    print("Last 5 rows:")
    print(prices.tail())
    print()
    nulls_ok = prices.notna().all().all()
    print(f"SPY and TLT both non-null throughout: {nulls_ok}")
