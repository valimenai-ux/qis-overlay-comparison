"""Defensive overlay strategy implementations.

Shared conventions
------------------
- Signals computed at close of day t are applied to day t+`signal_lag`'s return
  via `.shift(signal_lag)`. lag=1 is the index convention (execute at signal
  close); lag=2 is the more conservative trade-next-day convention.
- Portfolio return with cash/funding:
      r_port = rf + sum_i w_i * (r_i - rf)
  Cash leg (1 - sum w) earns rf; exposure above 1 pays rf on the borrowed sleeve.
- Vol-targeted / vol-scaled overlays use a *daily* short-window realized vol
  (default 20d), not monthly-and-hold. Live risk-control indices rebalance daily.
- Buy & Hold SPY is left unscaled as the unmanaged reference. The four overlays
  are held to a common ex-ante vol target so drawdowns are comparable.
- For two assets, equal-risk-contribution weights are exactly inverse-vol
  (w₁σ₁ = w₂σ₂), independent of correlation. What separates this from
  production risk parity is leverage to a vol target and its funding cost —
  not a covariance matrix. See README.
- 60/40 still rebalances to target on the last actual trading day of each
  month with drift between rebalances; a daily vol-scale is then applied on
  top so it shares the common risk budget. Labelled "Long-Duration" because
  TLT is ~17-duration, not the Agg.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from config import (
    COST_BPS,
    DEFAULT_EXPOSURE_CAP,
    DEFAULT_SIGNAL_LAG,
    DEFAULT_SMA_MONTHS,
    DEFAULT_VOL_TARGET,
    DEFAULT_VOL_TOLERANCE,
    DEFAULT_VOL_WINDOW,
    STRATEGY_LABELS,
    TRADING_DAYS_PER_YEAR,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Parameter bundle
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StrategyParams:
    vol_target: float = DEFAULT_VOL_TARGET
    vol_window: int = DEFAULT_VOL_WINDOW
    sma_months: int = DEFAULT_SMA_MONTHS
    exposure_cap: float = DEFAULT_EXPOSURE_CAP
    vol_tolerance: float = DEFAULT_VOL_TOLERANCE  # relative; 0 = rebalance every day
    signal_lag: int = DEFAULT_SIGNAL_LAG  # 1 or 2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _last_trading_day_of_month(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last actual trading day in each calendar month present in `idx`.

    Deliberately distinct from pandas 'BME', which can land on a holiday that
    is not in our trading-day index.
    """
    s = pd.Series(np.arange(len(idx)), index=idx)
    pos_per_month = s.groupby([idx.year, idx.month]).max().to_numpy()
    return idx[pos_per_month]


def _asset_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().fillna(0.0)


def _realized_vol(returns: pd.Series, window: int) -> pd.Series:
    return returns.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)


def portfolio_returns(
    weights: pd.DataFrame,
    asset_rets: pd.DataFrame,
    rf: pd.Series,
) -> pd.Series:
    """r = rf + Σ w_i (r_i − rf). Cash earns rf; leverage above 1 pays rf."""
    cols = [c for c in weights.columns if c in asset_rets.columns]
    w = weights[cols]
    r = asset_rets[cols]
    # Broadcast rf against each asset column.
    excess = r.sub(rf, axis=0)
    return rf + (w * excess).sum(axis=1)


def apply_lag(weights: pd.DataFrame, lag: int) -> pd.DataFrame:
    """Shift close-t weights so they apply to day t+lag's return."""
    if lag < 1:
        raise ValueError(f"signal_lag must be >= 1, got {lag}")
    return weights.shift(lag).fillna(0.0)


def apply_tolerance_band(exposure: pd.Series, tolerance: float) -> pd.Series:
    """Hold the prior exposure unless the new target moves by more than `tolerance`.

    Live risk-control indices use a band so they do not trade every day on noise.
    `tolerance` is relative (|new/old - 1|); 0 disables the band. Leading NaNs
    (vol burn-in) stay NaN until the first finite target, then hold/step.
    """
    if tolerance <= 0:
        return exposure
    out = exposure.copy()
    last = float("nan")
    for i, val in enumerate(exposure.to_numpy()):
        if not np.isfinite(val):
            out.iloc[i] = val
            continue
        if not np.isfinite(last):
            last = float(val)
            out.iloc[i] = last
            continue
        if last == 0.0:
            # Flat-to-risked: always accept the new target.
            if abs(val) > 0:
                last = float(val)
        elif abs(val / last - 1.0) >= tolerance:
            last = float(val)
        out.iloc[i] = last
    return out


def one_way_turnover(weights: pd.DataFrame) -> pd.Series:
    """Daily one-way turnover = 0.5 * Σ |Δw_i| (cash sleeve excluded)."""
    asset_cols = [c for c in weights.columns if c != "Cash"]
    return 0.5 * weights[asset_cols].diff().abs().sum(axis=1).fillna(0.0)


def transaction_costs(
    weights: pd.DataFrame,
    cost_bps: dict[str, float] | None = None,
) -> pd.Series:
    """Daily cost = Σ |Δw_i| * bps_i / 1e4. Uses one-way |Δw| per sleeve."""
    bps = cost_bps or COST_BPS
    asset_cols = [c for c in weights.columns if c in bps]
    costs = pd.Series(0.0, index=weights.index)
    for col in asset_cols:
        costs = costs + weights[col].diff().abs().fillna(0.0) * (bps[col] / 1e4)
    return costs


def common_start_date(
    prices: pd.DataFrame,
    params: StrategyParams,
) -> pd.Timestamp:
    """First date after the longest burn-in (trend SMA), post signal lag.

    Trend needs `sma_months` month-end closes before its first valid signal.
    Vol windows are shorter, so the SMA dominates. Every strategy is then
    evaluated from this date so burn-in cash drag does not distort rankings.
    """
    me = _last_trading_day_of_month(prices.index)
    if len(me) < params.sma_months:
        raise ValueError("Not enough month-ends for SMA burn-in")
    # rolling(N).mean() is first valid at positional index N-1.
    first_signal_me = me[params.sma_months - 1]
    loc = prices.index.get_loc(first_signal_me)
    start_loc = loc + params.signal_lag
    if start_loc >= len(prices.index):
        raise ValueError("signal_lag pushes common start past end of sample")
    return prices.index[start_loc]


def truncate_to_common_start(
    returns: pd.Series,
    weights: pd.DataFrame,
    start: pd.Timestamp,
) -> tuple[pd.Series, pd.DataFrame]:
    return returns.loc[start:], weights.loc[start:]


# ---------------------------------------------------------------------------
# Strategy 1 — Buy & Hold SPY (unscaled reference)
# ---------------------------------------------------------------------------

def buy_and_hold_spy(
    prices: pd.DataFrame,
    rf: pd.Series,
    params: StrategyParams | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """100% SPY at all times. Unmanaged reference — not vol-scaled.

    Still routes through portfolio_returns so the cash/funding identity holds
    (here: fully invested, cash=0, r_port = r_SPY).
    """
    params = params or StrategyParams()
    rets = _asset_returns(prices)
    w = pd.DataFrame({"SPY": 1.0}, index=prices.index)
    # No signal lag for a static full allocation — exposure is known ex ante.
    port = portfolio_returns(w, rets, rf)
    exposures = w.copy()
    exposures["Cash"] = 0.0
    return port.rename(STRATEGY_LABELS["buy_and_hold_spy"]), exposures


# ---------------------------------------------------------------------------
# Strategy 2 — 60/40 Long-Duration (TLT), monthly rebalance + daily vol-scale
# ---------------------------------------------------------------------------

def sixty_forty(
    prices: pd.DataFrame,
    rf: pd.Series,
    params: StrategyParams | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """60% SPY / 40% TLT, monthly rebalance with drift, then daily vol-scale.

    TLT is ~17-duration — this is the long-duration variant of 60/40, not the
    Agg (~6-duration) institutional standard. Vol-scaled to the common target
    so its drawdowns are comparable with the other overlays.
    """
    params = params or StrategyParams()
    target = np.array([0.60, 0.40])
    rets = _asset_returns(prices)
    spy_ret = rets["SPY"].to_numpy()
    tlt_ret = rets["TLT"].to_numpy()

    rebal_dates = _last_trading_day_of_month(prices.index)
    rebal_mask = prices.index.isin(rebal_dates)

    n = len(prices)
    w_start = np.zeros((n, 2))
    w_start[0] = target
    unlev_ret = np.zeros(n)
    w_close = np.zeros((n, 2))

    for t in range(n):
        r = np.array([spy_ret[t], tlt_ret[t]])
        unlev_ret[t] = float(w_start[t] @ r)
        if rebal_mask[t]:
            w_end = target.copy()
        else:
            denom = 1.0 + unlev_ret[t]
            w_end = w_start[t] * (1.0 + r) / denom if denom != 0 else w_start[t].copy()
        w_close[t] = w_end
        if t + 1 < n:
            w_start[t + 1] = w_end

    # Signal at close t: unlevered end-of-day weights × vol-scale from returns
    # through t. A single apply_lag then maps close-t → return on t+lag.
    w_signal = pd.DataFrame(w_close, index=prices.index, columns=["SPY", "TLT"])
    unlev_series = pd.Series(unlev_ret, index=prices.index)
    rv = _realized_vol(unlev_series, params.vol_window)
    lev = apply_tolerance_band(
        (params.vol_target / rv).clip(upper=params.exposure_cap),
        params.vol_tolerance,
    )
    w = apply_lag(w_signal.mul(lev, axis=0), params.signal_lag)

    port = portfolio_returns(w, rets, rf)
    exposures = w.copy()
    exposures["Cash"] = 1.0 - exposures[["SPY", "TLT"]].sum(axis=1)
    return port.rename(STRATEGY_LABELS["sixty_forty"]), exposures


# ---------------------------------------------------------------------------
# Strategy 3 — Vol-Targeted SPY (daily)
# ---------------------------------------------------------------------------

def vol_targeted_spy(
    prices: pd.DataFrame,
    rf: pd.Series,
    params: StrategyParams | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Daily inverse-vol scaling of SPY to the target, capped.

    This is the live risk-control-index convention (short window, daily
    rebalance with a tolerance band), not the monthly-and-hold Moreira–Muir
    academic version.
    """
    params = params or StrategyParams()
    rets = _asset_returns(prices)
    spy_ret = rets["SPY"]
    rv = _realized_vol(spy_ret, params.vol_window)
    raw = (params.vol_target / rv).clip(upper=params.exposure_cap)
    exposure = apply_tolerance_band(raw, params.vol_tolerance)
    w = apply_lag(pd.DataFrame({"SPY": exposure}), params.signal_lag)

    port = portfolio_returns(w, rets, rf)
    exposures = w.copy()
    exposures["Cash"] = 1.0 - exposures["SPY"]
    return port.rename(STRATEGY_LABELS["vol_targeted_spy"]), exposures


# ---------------------------------------------------------------------------
# Strategy 4 — Trend-Following SPY (SMA filter, vol-scaled when invested)
# ---------------------------------------------------------------------------

def trend_following_spy(
    prices: pd.DataFrame,
    rf: pd.Series,
    params: StrategyParams | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Binary SMA filter on month-end closes, vol-scaled when invested.

    Signal at month-end t applies (after lag) until the next month-end signal.
    When the filter is off, the book is 100% cash earning rf. When on, exposure
    equals the daily vol-scale (same target/window/cap as the other overlays).
    """
    params = params or StrategyParams()
    rets = _asset_returns(prices)
    spy = prices["SPY"]
    me_dates = _last_trading_day_of_month(prices.index)
    monthly_px = spy.reindex(me_dates)
    sma = monthly_px.rolling(params.sma_months).mean()
    monthly_signal = (monthly_px > sma).astype(float)
    monthly_signal[sma.isna()] = 0.0  # burn-in → cash

    # Forward-fill month-end signal to daily closes (still unlagged).
    daily_signal = monthly_signal.reindex(prices.index, method="ffill")

    spy_ret = rets["SPY"]
    rv = _realized_vol(spy_ret, params.vol_window)
    scale = apply_tolerance_band(
        (params.vol_target / rv).clip(upper=params.exposure_cap),
        params.vol_tolerance,
    )
    exposure = daily_signal * scale
    w = apply_lag(pd.DataFrame({"SPY": exposure}), params.signal_lag)

    port = portfolio_returns(w, rets, rf)
    exposures = w.copy()
    exposures["Cash"] = 1.0 - exposures["SPY"]
    return port.rename(STRATEGY_LABELS["trend_following_spy"]), exposures


# ---------------------------------------------------------------------------
# Strategy 5 — Inverse-Vol SPY/TLT, levered to vol target
# ---------------------------------------------------------------------------

def risk_parity_sptlt(
    prices: pd.DataFrame,
    rf: pd.Series,
    params: StrategyParams | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Monthly inverse-vol (two-asset ERC) weights, levered daily to vol target.

    For two assets, equal-risk-contribution ⇒ w_i ∝ 1/σ_i, independent of
    correlation. ERC weights are set on the last trading day of each month
    (held between rebalances — no drift model; hard reset), then scaled each
    day by leverage = target_vol / realized_vol(unlevered book), paying rf on
    the borrowed sleeve when leverage > 1. A relative tolerance band dampens
    leverage churn.
    """
    params = params or StrategyParams()
    rets = _asset_returns(prices)
    rv = rets.rolling(params.vol_window).std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
    inv = 1.0 / rv
    w_erc_daily = inv.div(inv.sum(axis=1), axis=0)

    # Snapshot ERC weights on month-ends; hold flat between rebalances.
    me_dates = _last_trading_day_of_month(prices.index)
    w_me = w_erc_daily.reindex(me_dates)
    w_erc = w_me.reindex(prices.index, method="ffill")

    unlev = (w_erc * rets).sum(axis=1)
    book_vol = _realized_vol(unlev, params.vol_window)
    lev = apply_tolerance_band(
        (params.vol_target / book_vol).clip(upper=params.exposure_cap),
        params.vol_tolerance,
    )
    w_signal = w_erc.mul(lev, axis=0)
    w = apply_lag(w_signal, params.signal_lag)

    port = portfolio_returns(w, rets, rf)
    exposures = w.copy()
    exposures["Cash"] = 1.0 - exposures[["SPY", "TLT"]].sum(axis=1)
    return port.rename(STRATEGY_LABELS["risk_parity_sptlt"]), exposures


# ---------------------------------------------------------------------------
# Aggregator
# ---------------------------------------------------------------------------

StrategyFn = Callable[
    [pd.DataFrame, pd.Series, StrategyParams],
    tuple[pd.Series, pd.DataFrame],
]

ALL_STRATEGIES: dict[str, StrategyFn] = {
    "buy_and_hold_spy":    buy_and_hold_spy,
    "sixty_forty":         sixty_forty,
    "vol_targeted_spy":    vol_targeted_spy,
    "trend_following_spy": trend_following_spy,
    "risk_parity_sptlt":   risk_parity_sptlt,
}


def run_all_strategies(
    prices: pd.DataFrame,
    rf: pd.Series,
    params: StrategyParams | None = None,
    truncate: bool = True,
) -> dict[str, tuple[pd.Series, pd.DataFrame]]:
    """Run every strategy. Optionally truncate to the common post-burn-in start."""
    params = params or StrategyParams()
    start = common_start_date(prices, params) if truncate else None
    out: dict[str, tuple[pd.Series, pd.DataFrame]] = {}
    for fn_name, fn in ALL_STRATEGIES.items():
        ret, exp = fn(prices, rf, params)
        if start is not None:
            ret, exp = truncate_to_common_start(ret, exp, start)
        out[STRATEGY_LABELS[fn_name]] = (ret, exp)
    return out


def options_benchmark_returns(
    levels: pd.DataFrame,
    rf: pd.Series,
    start: pd.Timestamp | None = None,
) -> dict[str, tuple[pd.Series, pd.DataFrame]]:
    """Buy-and-hold returns for each CBOE options benchmark column."""
    from config import OPTIONS_LABELS
    out: dict[str, tuple[pd.Series, pd.DataFrame]] = {}
    for col in levels.columns:
        px = levels[col].dropna()
        if start is not None:
            px = px.loc[start:]
        if len(px) < 2:
            continue
        r = px.pct_change().fillna(0.0)
        # Align rf; treat as fully invested single-asset book.
        rf_aligned = rf.reindex(r.index).ffill().fillna(0.0)
        w = pd.DataFrame({col: 1.0}, index=r.index)
        # Options indices are already total-return; don't add a second cash leg.
        # Report the raw index return (fully invested). Excess Sharpe uses rf later.
        port = r.rename(OPTIONS_LABELS.get(col, col))
        exposures = w.copy()
        exposures["Cash"] = 0.0
        out[OPTIONS_LABELS.get(col, col)] = (port, exposures)
        _ = rf_aligned  # reserved for excess metrics downstream
    return out
