"""Defensive overlay strategy implementations.

All five strategies share these conventions:
- Monthly rebalancing happens on the last actual trading day of each calendar
  month (NOT the calendar last day, NOT the BMonthEnd Friday — the last day in
  our index that falls within the month). See `_last_trading_day_of_month`.
- All signals/weights computed at close of day t are applied to day t+1's
  return via `.shift(1)`. Every such line is commented.
- Returns are simple arithmetic. Cash earns 0%.
- The first ~60 trading days produce zero-return rows for vol-windowed
  strategies (insufficient history); after day 60 there are no NaN values.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import pandas as pd

from config import STRATEGY_LABELS, TRADING_DAYS_PER_YEAR
from data_loader import load_prices

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _last_trading_day_of_month(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return the DatetimeIndex of the last actual trading day in each calendar
    month present in `idx`.

    This is deliberately distinct from pandas' 'BME' frequency, which gives
    the last business day of the month even when that day is a holiday and not
    in our trading-day index. We need actual trading dates so signals align
    cleanly with available price observations.
    """
    s = pd.Series(np.arange(len(idx)), index=idx)
    # Group by (year, month), take the last positional index in each group.
    pos_per_month = s.groupby([idx.year, idx.month]).max().to_numpy()
    return idx[pos_per_month]


# ---------------------------------------------------------------------------
# Strategy 1 — Buy & Hold SPY
# ---------------------------------------------------------------------------

def buy_and_hold_spy(prices: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """100% SPY at all times. No rebalancing decisions, no timing risk."""
    spy_ret = prices["SPY"].pct_change().fillna(0.0)  # day-0 NaN -> 0 (entry day)
    daily_returns = spy_ret.rename(STRATEGY_LABELS["buy_and_hold_spy"])
    exposures = pd.DataFrame({"SPY": 1.0}, index=prices.index)
    return daily_returns, exposures


# ---------------------------------------------------------------------------
# Strategy 2 — 60/40 SPY/TLT, rebalanced monthly
# ---------------------------------------------------------------------------

def sixty_forty(prices: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """60% SPY / 40% TLT, rebalanced to target weights at close of the last
    trading day of each month. Between rebalances, weights drift with realized
    returns so today's portfolio return uses yesterday's end-of-day weights.
    """
    target = np.array([0.60, 0.40])  # [SPY, TLT]
    spy_ret = prices["SPY"].pct_change().fillna(0.0).to_numpy()
    tlt_ret = prices["TLT"].pct_change().fillna(0.0).to_numpy()

    # Boolean mask, True on the last trading day of each calendar month.
    rebal_dates = _last_trading_day_of_month(prices.index)
    rebal_mask = prices.index.isin(rebal_dates)

    n = len(prices)
    w_start = np.zeros((n, 2))   # weights at start of each day
    w_start[0] = target          # initial allocation on day 0
    port_ret = np.zeros(n)

    for t in range(n):
        r = np.array([spy_ret[t], tlt_ret[t]])
        port_ret[t] = float(w_start[t] @ r)  # today's return = today's start weights @ today's returns
        # End-of-day weights: either drift from start-of-day, or reset at close if rebal day.
        if rebal_mask[t]:
            w_end = target.copy()  # rebalanced at close => next day starts at target
        else:
            w_end = w_start[t] * (1.0 + r) / (1.0 + port_ret[t])
        if t + 1 < n:
            w_start[t + 1] = w_end  # tomorrow's start weights = today's end weights

    daily_returns = pd.Series(port_ret, index=prices.index,
                              name=STRATEGY_LABELS["sixty_forty"])
    exposures = pd.DataFrame(w_start, index=prices.index, columns=["SPY", "TLT"])
    return daily_returns, exposures


# ---------------------------------------------------------------------------
# Strategy 3 — Vol-Targeted SPY
# ---------------------------------------------------------------------------

def vol_targeted_spy(
    prices: pd.DataFrame,
    target_vol: float = 0.10,
    vol_window: int = 60,
    exposure_cap: float = 1.5,
) -> tuple[pd.Series, pd.DataFrame]:
    """Target 10% annualized vol via inverse-vol scaling, capped at 1.5x.

    Exposure is set on the last trading day of each month from the trailing
    60-day realized vol of SPY, and held constant for the entire next month.
    """
    spy_ret = prices["SPY"].pct_change()
    # Annualized realized vol from a rolling 60-day window of daily returns.
    realized_vol = spy_ret.rolling(vol_window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)

    # Snapshot vol on each month's last trading day.
    me_dates = _last_trading_day_of_month(prices.index)
    monthly_vol = realized_vol.reindex(me_dates)
    monthly_exposure = (target_vol / monthly_vol).clip(upper=exposure_cap)

    # Forward-fill month-end exposure to all daily dates (carries between rebals),
    # then shift(1) so today's return uses the exposure set at the prior close.
    daily_exposure = monthly_exposure.reindex(prices.index, method="ffill")
    daily_exposure = daily_exposure.shift(1).fillna(0.0)  # pre-signal: hold cash

    daily_returns = (daily_exposure * spy_ret.fillna(0.0)).rename(
        STRATEGY_LABELS["vol_targeted_spy"]
    )
    exposures = pd.DataFrame({
        "SPY": daily_exposure,
        "Cash": 1.0 - daily_exposure,  # cash leg earns 0% by convention
    })
    return daily_returns, exposures


# ---------------------------------------------------------------------------
# Strategy 4 — Trend-Following SPY (10-month SMA filter)
# ---------------------------------------------------------------------------

def trend_following_spy(prices: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Hold 100% SPY when month-end price > 10-month SMA, else 0% (cash).

    Signal computed at close of month-end t applies to every day in month t+1.
    First 10 months hold 0% (insufficient history for the SMA).
    """
    spy = prices["SPY"]
    me_dates = _last_trading_day_of_month(prices.index)
    monthly_px = spy.reindex(me_dates)
    sma10 = monthly_px.rolling(10).mean()
    monthly_signal = (monthly_px > sma10).astype(float)
    monthly_signal[sma10.isna()] = 0.0  # explicit zero during 10-month SMA burn-in

    # Forward-fill month-end signal to daily, then shift so signal at close of t
    # applies to t+1 onward (no peeking into close-of-day t for day-t exposure).
    daily_signal = monthly_signal.reindex(prices.index, method="ffill")
    daily_signal = daily_signal.shift(1).fillna(0.0)

    spy_ret = spy.pct_change().fillna(0.0)
    daily_returns = (daily_signal * spy_ret).rename(
        STRATEGY_LABELS["trend_following_spy"]
    )
    exposures = pd.DataFrame({
        "SPY": daily_signal,
        "Cash": 1.0 - daily_signal,
    })
    return daily_returns, exposures


# ---------------------------------------------------------------------------
# Strategy 5 — Risk Parity SPY/TLT (inverse-vol, no leverage)
# ---------------------------------------------------------------------------

def risk_parity_sptlt(
    prices: pd.DataFrame,
    vol_window: int = 60,
) -> tuple[pd.Series, pd.DataFrame]:
    """Inverse-vol weights, normalized so weights sum to 1 (no leverage).

    Recomputed at close of each month-end from trailing 60-day realized vol;
    held constant for the next month. Today's return uses weights set at the
    prior month-end close (.shift(1) lag).
    """
    rets = prices.pct_change()  # DataFrame with SPY, TLT
    realized_vol = rets.rolling(vol_window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)

    me_dates = _last_trading_day_of_month(prices.index)
    monthly_vol = realized_vol.reindex(me_dates)
    inv_vol = 1.0 / monthly_vol
    monthly_w = inv_vol.div(inv_vol.sum(axis=1), axis=0)  # rows sum to 1 (fully invested)

    # Forward-fill to daily, then shift so today's return uses prior-close weights.
    daily_w = monthly_w.reindex(prices.index, method="ffill")
    daily_w = daily_w.shift(1).fillna(0.0)

    port_ret = (daily_w * rets.fillna(0.0)).sum(axis=1)
    daily_returns = port_ret.rename(STRATEGY_LABELS["risk_parity_sptlt"])
    return daily_returns, daily_w


# ---------------------------------------------------------------------------
# Aggregator
# ---------------------------------------------------------------------------

ALL_STRATEGIES: dict[str, Callable[[pd.DataFrame], tuple[pd.Series, pd.DataFrame]]] = {
    "buy_and_hold_spy":    buy_and_hold_spy,
    "sixty_forty":         sixty_forty,
    "vol_targeted_spy":    vol_targeted_spy,
    "trend_following_spy": trend_following_spy,
    "risk_parity_sptlt":   risk_parity_sptlt,
}


def run_all_strategies(
    prices: pd.DataFrame,
) -> dict[str, tuple[pd.Series, pd.DataFrame]]:
    """Run every strategy with default parameters.

    Returns a dict keyed by display label, each value a (returns, exposures) tuple.
    """
    out: dict[str, tuple[pd.Series, pd.DataFrame]] = {}
    for fn_name, fn in ALL_STRATEGIES.items():
        ret, exp = fn(prices)
        out[STRATEGY_LABELS[fn_name]] = (ret, exp)
    return out


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Sanity bands per spec (±3% around the central estimate).
    SANITY_BANDS: dict[str, tuple[float, float]] = {
        "Buy & Hold SPY":      (0.07, 0.14),  # ~10-11%
        "60/40 SPY/TLT":       (0.04, 0.11),  # ~7-8%
        "Vol-Targeted SPY":    (0.04, 0.12),  # ~7-9%
        "Trend-Following SPY": (0.04, 0.12),  # ~7-9%
        "Inverse-Vol SPY/TLT": (0.03, 0.11),  # ~6-8%
    }

    prices = load_prices()
    results = run_all_strategies(prices)

    print()
    print(f"{'Strategy':<22}  {'Ann. Return':>12}  {'Ann. Vol':>10}  "
          f"{'NaN after d60':>14}  {'Sanity':>8}")
    print("-" * 78)

    failures: list[tuple[str, float, float, float]] = []
    for label, (ret, exp) in results.items():
        n_years = len(ret) / TRADING_DAYS_PER_YEAR
        ann_ret = (1.0 + ret).prod() ** (1.0 / n_years) - 1.0
        ann_vol = ret.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        n_nans = int(ret.iloc[60:].isna().sum())
        lo, hi = SANITY_BANDS[label]
        ok = lo <= ann_ret <= hi
        flag = "OK" if ok else "OUT"
        print(f"{label:<22}  {ann_ret:>11.2%}  {ann_vol:>9.2%}  "
              f"{n_nans:>14d}  {flag:>8}")
        if not ok:
            failures.append((label, ann_ret, lo, hi))

    print()
    for label, (ret, exp) in results.items():
        print(f"\n--- {label} ---")
        print("returns head(5):")
        print(ret.head().to_string())
        print("returns tail(5):")
        print(ret.tail().to_string())
        print("exposures tail(3):")
        print(exp.tail(3).to_string())

    if failures:
        print("\n" + "!" * 78)
        print("STRATEGY VALIDATION FAILED — STOP AND AUDIT BEFORE PROCEEDING")
        print("!" * 78)
        for label, val, lo, hi in failures:
            print(f"  {label}: annualized return {val:.2%} outside band "
                  f"[{lo:.0%}, {hi:.0%}]")
        raise SystemExit(1)
    else:
        print("\nAll five strategies within ±3% sanity bands. Phase 2 verification PASSED.")
