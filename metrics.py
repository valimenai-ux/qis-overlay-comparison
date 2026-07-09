"""Performance metrics — pure functions, no state, no I/O.

Conventions:
- Returns are simple arithmetic daily returns (a pd.Series).
- Annualization uses TRADING_DAYS_PER_YEAR = 252 (geometric for return).
- Drawdowns are computed against the running peak of the cumulative return
  series; for stress-period sub-slices the running peak resets at the
  first date in the slice (so "starting from the high at the start of the
  window" is naturally enforced).
- Sharpe uses rf=0.0 by default; this is excess-over-zero, NOT a true
  risk-adjusted measure (in production use a 3-month T-bill).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import TRADING_DAYS_PER_YEAR


# ---------------------------------------------------------------------------
# Single-series scalar metrics
# ---------------------------------------------------------------------------

def annualized_return(returns: pd.Series) -> float:
    """Geometric annualized return: (1 + total) ** (252 / n) - 1."""
    r = returns.dropna()
    if len(r) == 0:
        return float("nan")
    total_growth = float((1.0 + r).prod())
    n = len(r)
    return total_growth ** (TRADING_DAYS_PER_YEAR / n) - 1.0


def annualized_vol(returns: pd.Series) -> float:
    """Sample-stdev of daily returns scaled by sqrt(252)."""
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    return float(r.std(ddof=1)) * np.sqrt(TRADING_DAYS_PER_YEAR)


def sharpe(returns: pd.Series, rf: float = 0.0) -> float:
    """Sharpe = (ann_return - rf) / ann_vol.

    rf=0.0 by default: this is excess-over-zero Sharpe, NOT a true risk-
    adjusted measure. In production use the 3-month T-bill rate.
    """
    av = annualized_vol(returns)
    if not np.isfinite(av) or av == 0:
        return float("nan")
    return (annualized_return(returns) - rf) / av


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough drawdown over the series. Returns a non-positive float.

    For a sub-slice (e.g. a stress window), the cummax starts at the first
    observation, so DD is naturally measured against the high reached within
    the slice — never against a peak from before the slice begins.
    """
    r = returns.dropna()
    if len(r) == 0:
        return float("nan")
    cum = (1.0 + r).cumprod()
    dd = cum / cum.cummax() - 1.0
    return float(dd.min())


def calmar(returns: pd.Series) -> float:
    """Calmar = annualized return / |max drawdown|."""
    mdd = max_drawdown(returns)
    if not np.isfinite(mdd) or mdd == 0:
        return float("nan")
    return annualized_return(returns) / abs(mdd)


def recovery_days(returns: pd.Series) -> int | None:
    """Trading days from the deepest trough within the window back to its
    prior peak. Shallower intermediate drawdowns within the same window
    are not separately counted.

    Returns None if the series never recovers to that prior peak before
    the last observation.
    """
    r = returns.dropna()
    if len(r) == 0:
        return None
    cum = (1.0 + r).cumprod()
    running_max = cum.cummax()
    dd = cum / running_max - 1.0
    trough_pos = int(dd.values.argmin())
    prior_peak_level = float(running_max.iloc[trough_pos])
    # Look for the first date AFTER the trough where cumulative recovers to peak.
    post = cum.iloc[trough_pos + 1:]
    recovered = post[post >= prior_peak_level]
    if len(recovered) == 0:
        return None
    recovery_pos = cum.index.get_loc(recovered.index[0])
    return int(recovery_pos - trough_pos)  # trading-day count, trough -> recovery


# ---------------------------------------------------------------------------
# Stress-window helpers
# ---------------------------------------------------------------------------

def _stress_total_return(returns: pd.Series) -> float:
    """Cumulative simple return over the entire (already-sliced) series.

    NOT annualized — the spec is explicit that short stress windows must
    report actual cumulative return, not an annualized projection.
    """
    r = returns.dropna()
    if len(r) == 0:
        return float("nan")
    return float((1.0 + r).prod() - 1.0)


def _slice_to_period(returns: pd.Series, start: str, end: str) -> pd.Series:
    """Return the sub-series with index in [start, end] inclusive."""
    return returns.loc[start:end]


def _recovery_days_extended(
    full_returns: pd.Series,
    window_start: str,
    window_end: str,
    cap_days: int = 504,
) -> int | None:
    """Trough is identified WITHIN the stress window; recovery to that
    in-window prior peak is then searched across the full forward history,
    capped at `cap_days` trading days past the trough (504 ≈ 2 years).

    Returns None if the series never recovers to its in-window prior peak
    within `cap_days` trading days of the trough.

    This differs from the pure-windowed `recovery_days` (which can only
    return integers when recovery happens before the window's end date).
    Most stress windows are short enough that recovery tends to spill past
    them; the extension makes Recovery Days informative in those cases
    while still anchoring the trough to the actual stress event.
    """
    sub = full_returns.loc[window_start:window_end].dropna()
    if len(sub) == 0:
        return None
    cum_window = (1.0 + sub).cumprod()
    running_max = cum_window.cummax()
    dd = cum_window / running_max - 1.0
    trough_pos_in_sub = int(dd.values.argmin())
    trough_date = sub.index[trough_pos_in_sub]
    prior_peak_level = float(running_max.iloc[trough_pos_in_sub])

    # Continue compounding from window_start across the full forward history;
    # using the same normalization as cum_window means prior_peak_level is
    # directly comparable with cum_full at any later date.
    full_from_start = full_returns.loc[window_start:].dropna()
    cum_full = (1.0 + full_from_start).cumprod()

    if trough_date not in cum_full.index:
        return None
    trough_pos_in_full = cum_full.index.get_loc(trough_date)
    last_pos = min(trough_pos_in_full + cap_days, len(cum_full) - 1)
    # Search strictly after the trough, up to (and including) the cap.
    search = cum_full.iloc[trough_pos_in_full + 1:last_pos + 1]
    recovered = search[search >= prior_peak_level]
    if len(recovered) == 0:
        return None
    recovery_pos = cum_full.index.get_loc(recovered.index[0])
    return int(recovery_pos - trough_pos_in_full)


# ---------------------------------------------------------------------------
# Table builders
# ---------------------------------------------------------------------------

def summary_table(returns_dict: dict[str, pd.Series]) -> pd.DataFrame:
    """Full-sample metrics table. Rows = strategies, columns = metrics."""
    rows = []
    for label, r in returns_dict.items():
        rows.append({
            "Ann. Return": annualized_return(r),
            "Ann. Vol":    annualized_vol(r),
            "Sharpe":      sharpe(r),
            "Max DD":      max_drawdown(r),
            "Calmar":      calmar(r),
        })
    return pd.DataFrame(rows, index=list(returns_dict.keys()))


def stress_period_table(
    returns_dict: dict[str, pd.Series],
    stress_periods: dict,
    recovery_cap_days: int = 504,
) -> pd.DataFrame:
    """MultiIndex-column table: rows = strategies, columns = (period, metric).

    Period column is the `display_name` from the stress_periods config.
    Metrics: 'Return' (cumulative, NOT annualized), 'Max DD', 'Recovery Days'.

    Return and Max DD are computed strictly within the stress window. Recovery
    Days uses an in-window trough but extends the recovery search across the
    full forward history, capped at `recovery_cap_days` trading days from the
    trough (default 504 ≈ 2 years). Returns None when not recovered within the
    cap; the UI surfaces None as "Not recovered".
    """
    metrics_per_period = ["Return", "Max DD", "Recovery Days"]
    period_names = [v["display_name"] for v in stress_periods.values()]
    columns = pd.MultiIndex.from_product(
        [period_names, metrics_per_period],
        names=["Period", "Metric"],
    )

    data: dict[str, list] = {label: [] for label in returns_dict.keys()}
    for period_key, period_def in stress_periods.items():
        start, end = period_def["start"], period_def["end"]
        for label, r in returns_dict.items():
            sub = _slice_to_period(r, start, end)
            data[label].append(_stress_total_return(sub))
            data[label].append(max_drawdown(sub))
            data[label].append(
                _recovery_days_extended(r, start, end, recovery_cap_days)
            )

    return pd.DataFrame.from_dict(data, orient="index", columns=columns)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from config import STRESS_PERIODS
    from data_loader import load_prices
    from strategies import run_all_strategies

    prices = load_prices()
    strat_results = run_all_strategies(prices)
    returns_dict = {label: ret for label, (ret, _) in strat_results.items()}

    summary = summary_table(returns_dict)
    stress = stress_period_table(returns_dict, STRESS_PERIODS)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}" if isinstance(v, float) else str(v))

    print("\n========== FULL-SAMPLE SUMMARY ==========")
    fmt = summary.copy()
    for col in ["Ann. Return", "Ann. Vol", "Max DD"]:
        fmt[col] = fmt[col].map(lambda v: f"{v:.2%}")
    for col in ["Sharpe", "Calmar"]:
        fmt[col] = fmt[col].map(lambda v: f"{v:.2f}")
    print(fmt.to_string())

    print("\n========== STRESS-PERIOD TABLE ==========")
    print(stress.to_string())

    # Sanity check: SPY B&H in 2008 GFC must show ~-50% drawdown with trough in March 2009.
    print("\n========== GFC SANITY CHECK (SPY Buy & Hold) ==========")
    bh_ret = returns_dict["Buy & Hold SPY"]
    gfc = STRESS_PERIODS["GFC_2008"]
    bh_gfc = bh_ret.loc[gfc["start"]:gfc["end"]]
    cum = (1.0 + bh_gfc).cumprod()
    dd = cum / cum.cummax() - 1.0
    trough_date = dd.idxmin()
    trough_dd = float(dd.min())
    total_ret = float(cum.iloc[-1] - 1.0)

    print(f"Window: {gfc['start']} -> {gfc['end']}")
    print(f"Trading days in window:  {len(bh_gfc)}")
    print(f"Cumulative return:       {total_ret:.2%}")
    print(f"Max drawdown:            {trough_dd:.2%}")
    print(f"Trough date:             {trough_date.date()}")

    audit_failed = False
    if not (-0.60 <= trough_dd <= -0.45):
        print(f"  WARNING: trough DD {trough_dd:.2%} outside expected ~[-60%, -45%] band")
        audit_failed = True
    if not (pd.Timestamp("2009-02-15") <= trough_date <= pd.Timestamp("2009-04-15")):
        print(f"  WARNING: trough date {trough_date.date()} is not in Feb-Apr 2009 window")
        audit_failed = True

    if audit_failed:
        print("\nGFC SANITY CHECK FAILED — STOP AND AUDIT UPSTREAM CODE")
        raise SystemExit(1)
    else:
        print("\nGFC sanity check PASSED. Phase 3 verification complete.")
