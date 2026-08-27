"""Performance metrics — pure functions, no state, no I/O.

Conventions:
- Returns are simple arithmetic daily returns (a pd.Series).
- Annualization uses TRADING_DAYS_PER_YEAR = 252 (geometric for return).
- Sharpe is always computed on *excess* returns (r − rf) unless rf is omitted.
- Drawdowns are computed against the running peak of the cumulative return
  series; for stress-period sub-slices the running peak resets at the
  first date in the slice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import TRADING_DAYS_PER_YEAR
from strategies import one_way_turnover, transaction_costs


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


def sharpe_excess(returns: pd.Series, rf: pd.Series) -> float:
    """Sharpe on excess returns: ann_mean(r − rf) / ann_vol(r − rf).

    Every number on a desk is quoted in excess-return terms. Do not pass rf=0
    "for convenience" — that silently misstates strategies with a cash leg.
    """
    excess = (returns - rf.reindex(returns.index).fillna(0.0)).dropna()
    if len(excess) < 2:
        return float("nan")
    vol = float(excess.std(ddof=1)) * np.sqrt(TRADING_DAYS_PER_YEAR)
    if not np.isfinite(vol) or vol == 0:
        return float("nan")
    mu = float(excess.mean()) * TRADING_DAYS_PER_YEAR
    return mu / vol


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough drawdown. Returns a non-positive float."""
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


def annualized_turnover(weights: pd.DataFrame) -> float:
    """One-way annual turnover = sum(daily one-way) / n_years."""
    if weights is None or len(weights) < 2:
        return float("nan")
    daily = one_way_turnover(weights)
    n_years = len(daily) / TRADING_DAYS_PER_YEAR
    if n_years <= 0:
        return float("nan")
    return float(daily.sum()) / n_years


def net_returns(returns: pd.Series, weights: pd.DataFrame) -> pd.Series:
    """Gross strategy returns minus flat one-way transaction costs."""
    costs = transaction_costs(weights).reindex(returns.index).fillna(0.0)
    return returns - costs


# ---------------------------------------------------------------------------
# Conditional / left-tail stats
# ---------------------------------------------------------------------------

def down_capture(strategy: pd.Series, benchmark: pd.Series) -> float:
    """Sum of strategy returns on benchmark-down days / sum of benchmark-down returns."""
    aligned = pd.concat(
        [strategy.rename("s"), benchmark.rename("b")], axis=1, join="inner"
    ).dropna()
    down = aligned[aligned["b"] < 0]
    denom = float(down["b"].sum())
    if denom == 0:
        return float("nan")
    return float(down["s"].sum()) / denom


def beta_in_down_months(strategy: pd.Series, benchmark: pd.Series) -> float:
    """OLS beta of monthly strategy returns vs benchmark in negative-benchmark months."""
    s_m = (1.0 + strategy).resample("ME").prod() - 1.0
    b_m = (1.0 + benchmark).resample("ME").prod() - 1.0
    aligned = pd.concat([s_m.rename("s"), b_m.rename("b")], axis=1, join="inner").dropna()
    down = aligned[aligned["b"] < 0]
    if len(down) < 3:
        return float("nan")
    cov = float(np.cov(down["s"], down["b"], ddof=1)[0, 1])
    var = float(down["b"].var(ddof=1))
    if var == 0:
        return float("nan")
    return cov / var


def worst_decile_spy_month_return(
    strategy: pd.Series,
    spy: pd.Series,
) -> float:
    """Average strategy monthly return in the worst-decile SPY months."""
    s_m = (1.0 + strategy).resample("ME").prod() - 1.0
    spy_m = (1.0 + spy).resample("ME").prod() - 1.0
    aligned = pd.concat([s_m.rename("s"), spy_m.rename("spy")], axis=1, join="inner").dropna()
    if len(aligned) < 10:
        return float("nan")
    cutoff = aligned["spy"].quantile(0.10)
    return float(aligned.loc[aligned["spy"] <= cutoff, "s"].mean())


# ---------------------------------------------------------------------------
# Stress-window helpers
# ---------------------------------------------------------------------------

def _stress_total_return(returns: pd.Series) -> float:
    """Cumulative simple return over the (already-sliced) series. NOT annualized."""
    r = returns.dropna()
    if len(r) == 0:
        return float("nan")
    return float((1.0 + r).prod() - 1.0)


def _slice_to_period(returns: pd.Series, start: str, end: str) -> pd.Series:
    return returns.loc[start:end]


def _recovery_days_extended(
    full_returns: pd.Series,
    window_start: str,
    window_end: str,
    cap_days: int = 504,
) -> int | None:
    """Trough within the stress window; recovery search extends past window end."""
    sub = full_returns.loc[window_start:window_end].dropna()
    if len(sub) == 0:
        return None
    cum_window = (1.0 + sub).cumprod()
    running_max = cum_window.cummax()
    dd = cum_window / running_max - 1.0
    trough_pos_in_sub = int(dd.values.argmin())
    trough_date = sub.index[trough_pos_in_sub]
    prior_peak_level = float(running_max.iloc[trough_pos_in_sub])

    full_from_start = full_returns.loc[window_start:].dropna()
    cum_full = (1.0 + full_from_start).cumprod()
    if trough_date not in cum_full.index:
        return None
    trough_pos_in_full = cum_full.index.get_loc(trough_date)
    last_pos = min(trough_pos_in_full + cap_days, len(cum_full) - 1)
    search = cum_full.iloc[trough_pos_in_full + 1:last_pos + 1]
    recovered = search[search >= prior_peak_level]
    if len(recovered) == 0:
        return None
    recovery_pos = cum_full.index.get_loc(recovered.index[0])
    return int(recovery_pos - trough_pos_in_full)


# ---------------------------------------------------------------------------
# Table builders
# ---------------------------------------------------------------------------

def summary_table(
    returns_dict: dict[str, pd.Series],
    weights_dict: dict[str, pd.DataFrame],
    rf: pd.Series,
    spy_returns: pd.Series | None = None,
) -> pd.DataFrame:
    """Sample metrics. Rows = strategies. Includes turnover, gross/net, excess Sharpe."""
    rows = []
    labels = []
    for label, r in returns_dict.items():
        w = weights_dict.get(label)
        r_net = net_returns(r, w) if w is not None else r
        rf_aligned = rf.reindex(r.index).fillna(0.0)
        row = {
            "Ann. Return (gross)": annualized_return(r),
            "Ann. Return (net)":   annualized_return(r_net),
            "Ann. Vol":            annualized_vol(r),
            "Sharpe (excess)":     sharpe_excess(r, rf_aligned),
            "Max DD":              max_drawdown(r),
            "Calmar":              calmar(r),
            "Turnover (1-way)":    annualized_turnover(w) if w is not None else float("nan"),
        }
        if spy_returns is not None:
            spy_al = spy_returns.reindex(r.index).fillna(0.0)
            row["Down Capture"] = down_capture(r, spy_al)
            row["Down-Month Beta"] = beta_in_down_months(r, spy_al)
            row["Worst-Decile SPY Mo"] = worst_decile_spy_month_return(r, spy_al)
        rows.append(row)
        labels.append(label)
    return pd.DataFrame(rows, index=labels)


def stress_period_table(
    returns_dict: dict[str, pd.Series],
    stress_periods: dict,
    recovery_cap_days: int = 504,
) -> pd.DataFrame:
    """MultiIndex-column table: rows = strategies, columns = (period, metric)."""
    metrics_per_period = ["Return", "Max DD", "Recovery Days"]
    period_names = [v["display_name"] for v in stress_periods.values()]
    columns = pd.MultiIndex.from_product(
        [period_names, metrics_per_period],
        names=["Period", "Metric"],
    )

    data: dict[str, list] = {label: [] for label in returns_dict.keys()}
    for _period_key, period_def in stress_periods.items():
        start, end = period_def["start"], period_def["end"]
        for label, r in returns_dict.items():
            sub = _slice_to_period(r, start, end)
            data[label].append(_stress_total_return(sub))
            data[label].append(max_drawdown(sub))
            data[label].append(
                _recovery_days_extended(r, start, end, recovery_cap_days)
            )

    return pd.DataFrame.from_dict(data, orient="index", columns=columns)


def sensitivity_grid(
    run_fn,
    sma_grid: list[int] = (6, 8, 10, 12),
    vol_grid: list[int] = (20, 60, 120),
) -> pd.DataFrame:
    """Small SMA × vol-window grid of excess Sharpes for Trend and Vol-Targeted.

    `run_fn(sma_months, vol_window) -> dict[label, excess_sharpe]`.
    """
    records = []
    for sma in sma_grid:
        for vw in vol_grid:
            scores = run_fn(sma, vw)
            records.append({"SMA months": sma, "Vol window": vw, **scores})
    return pd.DataFrame(records).set_index(["SMA months", "Vol window"])
