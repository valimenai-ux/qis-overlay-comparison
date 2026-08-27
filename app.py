"""QIS Defensive Overlay Comparison — Streamlit app.

Layout: sidebar parameterises the desk defaults (vol window/target, SMA,
signal lag); main tabs cover stress periods, equity curves, drawdowns,
sample metrics (driven by the date-range control), and a small sensitivity
grid. Option-overlay benchmarks (PPUT / CLL / CLLZ) sit alongside the rules.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

from config import (
    DEFAULT_EXPOSURE_CAP,
    DEFAULT_SIGNAL_LAG,
    DEFAULT_SMA_MONTHS,
    DEFAULT_VOL_TARGET,
    DEFAULT_VOL_TOLERANCE,
    DEFAULT_VOL_WINDOW,
    OPTIONS_LABELS,
    STRATEGY_LABELS,
    STRESS_PERIODS,
)
from data_loader import load_cash_rate, load_options_benchmarks, load_prices
from metrics import (
    sensitivity_grid,
    stress_period_table,
    summary_table,
)
from strategies import (
    StrategyParams,
    common_start_date,
    options_benchmark_returns,
    run_all_strategies,
    vol_targeted_spy,
    trend_following_spy,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="QIS Defensive Overlay Comparison",
    layout="wide",
    initial_sidebar_state="expanded",
)

STRATEGY_COLORS: dict[str, str] = {
    "Buy & Hold SPY":          "#7A7A7A",
    "60/40 Long-Duration":     "#0051A5",
    "Vol-Targeted SPY":        "#FCA311",
    "Trend-Following SPY":     "#8B214B",
    "Inverse-Vol SPY/TLT":     "#493D63",
    "PPUT (5% Put Protection)": "#2E8B57",
    "CLL (Collar)":            "#C45C26",
    "CLLZ (Zero-Cost Collar)": "#5B7C99",
}

RBC_DIVERGING = LinearSegmentedColormap.from_list(
    "rbc_diverging",
    ["#8B214B", "#F5F2E8", "#4A7C59"],
    N=256,
)

BENCHMARK_LABEL = STRATEGY_LABELS["buy_and_hold_spy"]


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def cached_load_prices() -> pd.DataFrame:
    return load_prices()


@st.cache_data(show_spinner=False)
def cached_load_cash(prices: pd.DataFrame) -> pd.Series:
    return load_cash_rate(index=prices.index)


@st.cache_data(show_spinner=False)
def cached_load_options() -> pd.DataFrame:
    return load_options_benchmarks()


@st.cache_data(show_spinner=False)
def cached_run(
    prices: pd.DataFrame,
    rf: pd.Series,
    vol_target: float,
    vol_window: int,
    sma_months: int,
    exposure_cap: float,
    vol_tolerance: float,
    signal_lag: int,
) -> dict:
    params = StrategyParams(
        vol_target=vol_target,
        vol_window=vol_window,
        sma_months=sma_months,
        exposure_cap=exposure_cap,
        vol_tolerance=vol_tolerance,
        signal_lag=signal_lag,
    )
    return run_all_strategies(prices, rf, params, truncate=True)


# ---------------------------------------------------------------------------
# Formatters / helpers
# ---------------------------------------------------------------------------

def _fmt_recovery(v) -> str:
    if v is None:
        return "Not recovered"
    try:
        if pd.isna(v):
            return "Not recovered"
    except (TypeError, ValueError):
        pass
    try:
        return f"{int(v)}"
    except (TypeError, ValueError):
        return "Not recovered"


def _fmt_pct(v) -> str:
    if v is None:
        return "—"
    try:
        if pd.isna(v):
            return "—"
    except (TypeError, ValueError):
        pass
    return f"{v:.1%}"


def _fmt_pct2(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    return f"{v:.2%}"


def _fmt_dec(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    return f"{v:.2f}"


def _selected_periods(selected_display_names: Iterable[str]) -> list[dict]:
    chosen = set(selected_display_names)
    return [p for p in STRESS_PERIODS.values() if p["display_name"] in chosen]


def _add_stress_shading(fig: go.Figure, selected_periods: list[dict]) -> None:
    for p in selected_periods:
        fig.add_vrect(
            x0=p["start"], x1=p["end"],
            fillcolor="gray", opacity=0.15, line_width=0, layer="below",
        )


def _chart_local_filter(key: str, sidebar_selected: list[str]) -> list[str]:
    if key not in st.session_state:
        st.session_state[key] = list(sidebar_selected)
    else:
        st.session_state[key] = [
            s for s in st.session_state[key] if s in sidebar_selected
        ]
    return st.multiselect(
        "Display on chart",
        options=sidebar_selected,
        key=key,
    )


def _slice_returns(
    returns_dict: dict[str, pd.Series],
    start,
    end,
) -> dict[str, pd.Series]:
    out = {}
    for label, r in returns_dict.items():
        sliced = r.loc[pd.Timestamp(start):pd.Timestamp(end)]
        if len(sliced) > 0:
            out[label] = sliced
    return out


def _slice_weights(
    weights_dict: dict[str, pd.DataFrame],
    start,
    end,
) -> dict[str, pd.DataFrame]:
    out = {}
    for label, w in weights_dict.items():
        sliced = w.loc[pd.Timestamp(start):pd.Timestamp(end)]
        if len(sliced) > 0:
            out[label] = sliced
    return out


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

prices = cached_load_prices()
rf_full = cached_load_cash(prices)
options_levels = cached_load_options()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.header("Controls")

st.sidebar.subheader("Parameters")
vol_target = st.sidebar.slider(
    "Vol target (ann.)", min_value=0.05, max_value=0.20,
    value=float(DEFAULT_VOL_TARGET), step=0.01, format="%.2f",
)
vol_window = st.sidebar.select_slider(
    "Vol window (days)", options=[10, 20, 40, 60, 90, 120],
    value=DEFAULT_VOL_WINDOW,
)
sma_months = st.sidebar.select_slider(
    "Trend SMA (months)", options=[6, 8, 10, 12],
    value=DEFAULT_SMA_MONTHS,
)
exposure_cap = st.sidebar.slider(
    "Exposure cap", min_value=1.0, max_value=2.0,
    value=float(DEFAULT_EXPOSURE_CAP), step=0.1, format="%.1f",
)
vol_tolerance = st.sidebar.slider(
    "Vol rebalance band (relative)", min_value=0.0, max_value=0.25,
    value=float(DEFAULT_VOL_TOLERANCE), step=0.01, format="%.2f",
    help="Skip rebalance when |new/old − 1| < band. 0 = trade every day.",
)
signal_lag = st.sidebar.radio(
    "Signal lag",
    options=[1, 2],
    index=0 if DEFAULT_SIGNAL_LAG == 1 else 1,
    format_func=lambda x: (
        "t+1 (index convention)" if x == 1 else "t+2 (trade next day)"
    ),
    horizontal=False,
)

params = StrategyParams(
    vol_target=vol_target,
    vol_window=int(vol_window),
    sma_months=int(sma_months),
    exposure_cap=exposure_cap,
    vol_tolerance=vol_tolerance,
    signal_lag=int(signal_lag),
)

strat_results = cached_run(
    prices, rf_full,
    params.vol_target, params.vol_window, params.sma_months,
    params.exposure_cap, params.vol_tolerance, params.signal_lag,
)
start_common = common_start_date(prices, params)
opt_results = options_benchmark_returns(options_levels, rf_full, start=start_common)

all_results = {**strat_results, **opt_results}
returns_dict_full = {label: ret for label, (ret, _) in all_results.items()}
weights_dict_full = {label: exp for label, (_, exp) in all_results.items()}

strategy_only_labels = list(STRATEGY_LABELS.values())
option_labels = [OPTIONS_LABELS[k] for k in OPTIONS_LABELS if OPTIONS_LABELS[k] in returns_dict_full]
all_labels = strategy_only_labels + option_labels

selected_strategies = st.sidebar.multiselect(
    "Strategies / benchmarks",
    options=all_labels,
    default=strategy_only_labels,
)

all_period_names = [p["display_name"] for p in STRESS_PERIODS.values()]
selected_period_names = st.sidebar.multiselect(
    "Stress Periods",
    options=all_period_names,
    default=all_period_names,
)

# Date range is bounded by the common post-burn-in start so burn-in cash drag
# cannot sneak back in via the slider.
data_min = max(start_common.date(), prices.index.min().date())
data_max = prices.index.max().date()
date_input = st.sidebar.date_input(
    "Date Range",
    value=(data_min, data_max),
    min_value=data_min,
    max_value=data_max,
)
if isinstance(date_input, tuple) and len(date_input) == 2:
    date_start, date_end = date_input
else:
    date_start, date_end = data_min, data_max

st.sidebar.caption(
    f"Common start (post burn-in): {start_common.date()}. "
    "Cash = ^IRX 13w T-bill; overlays vol-scaled to target; "
    "Buy & Hold left unscaled as the unmanaged reference."
)
st.sidebar.caption(
    "Data: yfinance SPY/TLT (demo-grade) · ^IRX cash · CBOE PPUT/CLL/CLLZ. "
    "See data/provenance.json after a refresh."
)

# Date-range slice drives EVERY tab, including sample metrics.
returns_dict = _slice_returns(returns_dict_full, date_start, date_end)
weights_dict = _slice_weights(weights_dict_full, date_start, date_end)
rf = rf_full.loc[pd.Timestamp(date_start):pd.Timestamp(date_end)]
spy_rets = prices["SPY"].pct_change().fillna(0.0).loc[
    pd.Timestamp(date_start):pd.Timestamp(date_end)
]

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

st.markdown(
    "<h1 style='color: #002B5C; margin-bottom: 0.5rem;'>"
    "QIS Defensive Overlay Comparison"
    "</h1>",
    unsafe_allow_html=True,
)
st.caption(
    f"Vol target {vol_target:.0%} · window {vol_window}d · "
    f"SMA {sma_months}m · lag t+{signal_lag} · "
    f"sample {date_start} → {date_end}"
)

selected_periods = _selected_periods(selected_period_names)

tab_stress, tab_equity, tab_dd, tab_sample, tab_sens = st.tabs(
    ["Stress Periods", "Equity Curves", "Drawdowns", "Sample Metrics", "Sensitivity"]
)

# ---------------- Tab 1: Stress Periods ----------------
with tab_stress:
    if not selected_strategies or not selected_period_names:
        st.info("Select at least one strategy and one stress period.")
    else:
        stress_df = stress_period_table(
            {k: returns_dict_full[k] for k in selected_strategies if k in returns_dict_full},
            {k: v for k, v in STRESS_PERIODS.items()
             if v["display_name"] in selected_period_names},
        )
        ordered_periods = [n for n in all_period_names if n in selected_period_names]
        view = stress_df.loc[:, stress_df.columns.get_level_values("Period").isin(ordered_periods)]
        view = view.reindex(columns=pd.MultiIndex.from_product(
            [ordered_periods, ["Return", "Max DD", "Recovery Days"]],
            names=["Period", "Metric"],
        ))

        return_cols = [(p, "Return") for p in ordered_periods]
        dd_cols = [(p, "Max DD") for p in ordered_periods]
        recovery_cols = [(p, "Recovery Days") for p in ordered_periods]

        view = view.copy()
        for col in recovery_cols:
            view[col] = view[col].map(_fmt_recovery).astype(object)

        styler = view.style
        styler = styler.format(_fmt_pct, subset=return_cols)
        styler = styler.format(_fmt_pct, subset=dd_cols)
        styler = styler.background_gradient(
            cmap=RBC_DIVERGING, vmin=-0.30, vmax=0.30, subset=return_cols
        )
        styler = styler.background_gradient(
            cmap=RBC_DIVERGING, vmin=-0.50, vmax=0.0, subset=dd_cols
        )
        st.dataframe(styler, use_container_width=True)
        st.caption(
            "Recovery Days: trading days from the deepest trough within the "
            "window back to that in-window prior peak. Recovery search extends "
            "past the window's end date, capped at 504 trading days (~2 years)."
        )

# ---------------- Tab 2: Equity Curves ----------------
with tab_equity:
    chart_strategies_eq = _chart_local_filter(
        "equity_chart_strategies", selected_strategies
    )
    log_scale = st.checkbox("Log scale", value=False)

    if not chart_strategies_eq:
        st.info("Select at least one strategy in 'Display on chart'.")
    else:
        sliced = {
            label: returns_dict[label]
            for label in chart_strategies_eq if label in returns_dict
        }
        fig = go.Figure()
        for label, ret in sliced.items():
            if len(ret) == 0:
                continue
            equity = (1.0 + ret.iloc[1:]).cumprod() * 100.0
            equity = pd.concat(
                [pd.Series([100.0], index=[ret.index[0]]), equity]
            )
            is_bench = (label == BENCHMARK_LABEL)
            fig.add_trace(go.Scatter(
                x=equity.index, y=equity.values,
                mode="lines", name=label,
                line=dict(
                    color=STRATEGY_COLORS.get(label),
                    width=2.5 if is_bench else 1.8,
                ),
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}<extra>" + label + "</extra>",
            ))
        fig.add_hline(
            y=100, line_color="lightgray", line_width=1,
            line_dash="dot", layer="below",
        )
        _add_stress_shading(fig, selected_periods)
        fig.update_layout(
            height=500,
            margin=dict(l=40, r=20, t=20, b=40),
            xaxis_title="",
            yaxis_title="Index (start = 100)",
            yaxis_type="log" if log_scale else "linear",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig, use_container_width=True)

# ---------------- Tab 3: Drawdowns ----------------
with tab_dd:
    chart_strategies_dd = _chart_local_filter(
        "drawdown_chart_strategies", selected_strategies
    )

    if not chart_strategies_dd:
        st.info("Select at least one strategy in 'Display on chart'.")
    else:
        sliced = {
            label: returns_dict[label]
            for label in chart_strategies_dd if label in returns_dict
        }
        fig = go.Figure()
        plotted_dd: list[tuple[str, pd.Series]] = []
        for label, ret in sliced.items():
            if len(ret) == 0:
                continue
            cum = (1.0 + ret).cumprod()
            dd = (cum / cum.cummax() - 1.0) * 100.0
            is_bench = (label == BENCHMARK_LABEL)
            fig.add_trace(go.Scatter(
                x=dd.index, y=dd.values,
                mode="lines", name=label,
                line=dict(
                    color=STRATEGY_COLORS.get(label),
                    width=2.5 if is_bench else 1.8,
                ),
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}%<extra>" + label + "</extra>",
            ))
            plotted_dd.append((label, dd))
        fig.add_hline(
            y=0, line_color="lightgray", line_width=1,
            line_dash="dot", layer="below",
        )
        _add_stress_shading(fig, selected_periods)
        if len(chart_strategies_dd) <= 2:
            for label, dd in plotted_dd:
                if dd.dropna().empty:
                    continue
                trough_date = dd.idxmin()
                trough_val = float(dd.min())
                fig.add_trace(go.Scatter(
                    x=[trough_date], y=[trough_val],
                    mode="markers",
                    marker=dict(
                        symbol="diamond", size=10,
                        color=STRATEGY_COLORS.get(label),
                    ),
                    showlegend=False,
                    hovertemplate=(
                        f"{label}<br>%{{x|%Y-%m-%d}}<br>"
                        "trough: %{y:.2f}%<extra></extra>"
                    ),
                ))
        fig.update_layout(
            height=500,
            margin=dict(l=40, r=20, t=20, b=40),
            xaxis_title="",
            yaxis_title="Drawdown (%)",
            yaxis_ticksuffix="%",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig, use_container_width=True)

# ---------------- Tab 4: Sample Metrics (date-range driven) ----------------
with tab_sample:
    if not selected_strategies:
        st.info("Select at least one strategy.")
    else:
        sel_rets = {k: returns_dict[k] for k in selected_strategies if k in returns_dict}
        sel_wts = {k: weights_dict[k] for k in selected_strategies if k in weights_dict}
        view = summary_table(sel_rets, sel_wts, rf, spy_returns=spy_rets)

        pct_cols = [
            "Ann. Return (gross)", "Ann. Return (net)", "Ann. Vol", "Max DD",
            "Turnover (1-way)", "Worst-Decile SPY Mo",
        ]
        dec_cols = ["Sharpe (excess)", "Calmar", "Down Capture", "Down-Month Beta"]
        styler = view.style
        styler = styler.format(_fmt_pct2, subset=[c for c in pct_cols if c in view.columns])
        styler = styler.format(_fmt_dec, subset=[c for c in dec_cols if c in view.columns])
        if "Max DD" in view.columns:
            styler = styler.background_gradient(
                cmap=RBC_DIVERGING, vmin=-0.60, vmax=0.0, subset=["Max DD"]
            )
        if "Sharpe (excess)" in view.columns:
            styler = styler.background_gradient(
                cmap=RBC_DIVERGING, vmin=0.0, vmax=1.5, subset=["Sharpe (excess)"]
            )
        st.dataframe(styler, use_container_width=True)
        st.caption(
            "Sharpe is excess over ^IRX. Net return deducts flat one-way costs "
            f"(SPY {2:.0f}bp / TLT {2.5:g}bp). Turnover is one-way annualised. "
            "Down Capture / Down-Month Beta / Worst-Decile SPY Mo are left-tail "
            "checks — defensive is a left-tail claim. "
            "Date range above drives this table."
        )

# ---------------- Tab 5: Sensitivity grid ----------------
with tab_sens:
    st.markdown(
        "Excess Sharpe for **Vol-Targeted** and **Trend-Following** across a "
        "small SMA × vol-window grid. Other parameters (target, cap, lag, "
        "date range) match the sidebar."
    )

    @st.cache_data(show_spinner=True)
    def _run_grid(
        vol_target: float, exposure_cap: float, vol_tolerance: float,
        signal_lag: int, date_start, date_end,
    ) -> pd.DataFrame:
        def run_fn(sma: int, vw: int) -> dict:
            p = StrategyParams(
                vol_target=vol_target,
                vol_window=vw,
                sma_months=sma,
                exposure_cap=exposure_cap,
                vol_tolerance=vol_tolerance,
                signal_lag=signal_lag,
            )
            # Only the two parameterised overlays — keep the grid cheap.
            vt_ret, _ = vol_targeted_spy(prices, rf_full, p)
            tr_ret, _ = trend_following_spy(prices, rf_full, p)
            start = common_start_date(prices, p)
            vt_ret = vt_ret.loc[start:pd.Timestamp(date_end)]
            tr_ret = tr_ret.loc[start:pd.Timestamp(date_end)]
            vt_ret = vt_ret.loc[pd.Timestamp(date_start):]
            tr_ret = tr_ret.loc[pd.Timestamp(date_start):]
            rf_s = rf_full.reindex(vt_ret.index).fillna(0.0)
            from metrics import sharpe_excess
            return {
                "Vol-Targeted Sharpe": sharpe_excess(vt_ret, rf_s),
                "Trend Sharpe": sharpe_excess(tr_ret, rf_s),
            }
        return sensitivity_grid(run_fn)

    grid = _run_grid(
        vol_target, exposure_cap, vol_tolerance, signal_lag, date_start, date_end,
    )
    st.dataframe(
        grid.style.format("{:.2f}"),
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
# Methodology
# ---------------------------------------------------------------------------

st.divider()
st.subheader("Methodology")

with st.expander("Buy & Hold SPY", expanded=False):
    st.markdown(
        """
**Target:** 100% SPY at all times (unmanaged reference — **not** vol-scaled).
**Cash/funding:** fully invested; excess return = r_SPY − rf.
**Note:** Kept at raw SPY risk so the overlays' return given up is visible.
        """.strip()
    )

with st.expander("60/40 Long-Duration", expanded=False):
    st.markdown(
        """
**Target weights:** 60% SPY / 40% TLT, monthly rebalance on the last actual
trading day, with drift between rebalances.
**Vol budget:** daily scale of the drifted book to the sidebar vol target
(leverage pays rf; cash earns rf).
**Note:** TLT is ~17-duration. This is the **long-duration** variant of 60/40,
not the Agg (~6) institutional standard — it flatters 2008/2020 and crushes 2022.
        """.strip()
    )

with st.expander("Vol-Targeted SPY", expanded=False):
    st.markdown(
        f"""
**Target vol / window / cap:** sidebar defaults ({DEFAULT_VOL_TARGET:.0%} /
{DEFAULT_VOL_WINDOW}d / {DEFAULT_EXPOSURE_CAP}×).
**Rebalance:** **daily** (live risk-control-index convention), not monthly-and-hold.
**Formula:** exposure_t = min(target / realized_vol_t, cap); applied after the
signal lag. Cash earns rf; exposure above 1 pays rf.
        """.strip()
    )

with st.expander("Trend-Following SPY", expanded=False):
    st.markdown(
        """
**Signal:** month-end close ≷ N-month SMA (sidebar). When on, exposure equals
the daily vol-scale; when off, 100% cash earning rf.
**Burn-in:** first N month-ends hold cash; the common sample start is set after
this burn-in so it does not distort rankings.
        """.strip()
    )

with st.expander("Inverse-Vol SPY/TLT", expanded=False):
    st.markdown(
        """
**Weights:** inverse-vol, normalized to sum to 1, reset on the last trading
day of each month. For **two assets**, equal-risk-contribution weights are
exactly inverse-vol (w₁σ₁ = w₂σ₂), **independent of correlation**. What
separates this from production risk parity is leverage to a vol target and its
funding cost — not a covariance matrix.
**Leverage:** daily scale of the ERC book to the sidebar vol target (with
tolerance band); borrowed sleeve pays rf.
        """.strip()
    )

with st.expander("Options benchmarks (PPUT / CLL / CLLZ)", expanded=False):
    st.markdown(
        """
CBOE published total-return indices. **PPUT** = 5% OTM put protection rolled
monthly; **CLL** = collar; **CLLZ** = zero-cost put-spread collar. Included so
the desk question — "is the exposure rule cheaper than buying the put?" — is
on the same screen as the rules.
        """.strip()
    )
