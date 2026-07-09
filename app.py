"""QIS Defensive Overlay Comparison — Streamlit app.

Layout is fixed (see project brief). All five strategy implementations live in
strategies.py; metrics live in metrics.py; data loading in data_loader.py.
"""

# ---------------------------------------------------------------------------
# Logging install — MUST run before any module that calls logging.basicConfig
# (e.g. data_loader). Otherwise basicConfig becomes a no-op too late.
# ---------------------------------------------------------------------------
import logging

_LOG_RECORDS: list[str] = []


class _ListLogHandler(logging.Handler):
    """Append formatted log records to a module-level list. Streamlit reruns
    the script in the same process, so module state persists across reruns."""

    def emit(self, record: logging.LogRecord) -> None:
        _LOG_RECORDS.append(self.format(record))


def _install_log_handler() -> None:
    root = logging.getLogger()
    if not any(isinstance(h, _ListLogHandler) for h in root.handlers):
        h = _ListLogHandler()
        h.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        h.setLevel(logging.INFO)
        root.addHandler(h)
        root.setLevel(logging.INFO)


_install_log_handler()

# Now safe to import everything else.
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

from config import STRATEGY_LABELS, STRESS_PERIODS
from data_loader import load_prices as _load_prices_uncached
from metrics import (
    annualized_return,
    annualized_vol,
    calmar,
    max_drawdown,
    sharpe,
    stress_period_table,
    summary_table,
)
from strategies import run_all_strategies as _run_all_strategies_uncached


# ---------------------------------------------------------------------------
# Page config and caching wrappers
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="QIS Defensive Overlay Comparison",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def cached_load_prices() -> pd.DataFrame:
    return _load_prices_uncached()


@st.cache_data(show_spinner=False)
def cached_run_strategies(prices: pd.DataFrame) -> dict:
    return _run_all_strategies_uncached(prices)


@st.cache_data(show_spinner=False)
def cached_summary_table(returns_dict: dict) -> pd.DataFrame:
    return summary_table(returns_dict)


@st.cache_data(show_spinner=False)
def cached_stress_table(returns_dict: dict) -> pd.DataFrame:
    return stress_period_table(returns_dict, STRESS_PERIODS)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BENCHMARK_LABEL = STRATEGY_LABELS["buy_and_hold_spy"]

# RBC brand palette — strategy line colors, consistent across all tabs.
# Source: RBC Designer Guide to Colour Values v5.1 (July 2016). Per the guide,
# Corporate & Institutional units (incl. RBC Capital Markets) may substitute
# Dark Blue for Bright Blue; we use Bright Blue here for stronger data-viz
# legibility on white. Benchmark stays neutral gray to read as a reference.
STRATEGY_COLORS: dict[str, str] = {
    "Buy & Hold SPY":      "#7A7A7A",  # neutral gray — benchmark
    "60/40 SPY/TLT":       "#0051A5",  # RBC Bright Blue
    "Vol-Targeted SPY":    "#FCA311",  # RBC Sun
    "Trend-Following SPY": "#8B214B",  # RBC Wine
    "Inverse-Vol SPY/TLT": "#493D63",  # RBC Violet
}

# Diverging colormap for stress-period table. Wine (worst) -> cream (neutral)
# -> institutional green (best). Replaces matplotlib's RdYlGn so the worst
# cells render in a wine tone aligned with the rest of the RBC palette
# instead of a clashing bright crimson.
RBC_DIVERGING = LinearSegmentedColormap.from_list(
    "rbc_diverging",
    ["#8B214B", "#F5F2E8", "#4A7C59"],
    N=256,
)


def _fmt_recovery(v) -> str:
    """Normalize None and NaN to 'Not recovered'; otherwise integer days."""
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
    """Resolve a list of display names back to the underlying period dicts,
    preserving the OrderedDict ordering from config.STRESS_PERIODS."""
    chosen = set(selected_display_names)
    return [p for p in STRESS_PERIODS.values() if p["display_name"] in chosen]


def _add_stress_shading(fig: go.Figure, selected_periods: list[dict]) -> None:
    """Semi-transparent gray vrect for each user-selected stress period.
    No annotation text by spec; only shade what the user explicitly selected."""
    for p in selected_periods:
        fig.add_vrect(
            x0=p["start"],
            x1=p["end"],
            fillcolor="gray",
            opacity=0.15,
            line_width=0,
            layer="below",
        )


def _chart_local_filter(key: str, sidebar_selected: list[str]) -> list[str]:
    """Chart-local strategy multiselect with session-state pruning.

    On first render, defaults to whatever is sidebar-selected. On every
    subsequent rerun, prunes any chart-local selections that are no longer
    in the sidebar selection (so the chart-local widget can never present
    or hold a strategy the sidebar has dropped). Strategies newly added
    back in the sidebar do NOT auto-add to the chart-local selection —
    the user must re-add them explicitly.
    """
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


# ---------------------------------------------------------------------------
# Load data and run strategies (both cached)
# ---------------------------------------------------------------------------

prices = cached_load_prices()
strat_results = cached_run_strategies(prices)
returns_dict_full = {label: ret for label, (ret, _) in strat_results.items()}

summary_df = cached_summary_table(returns_dict_full)
stress_df = cached_stress_table(returns_dict_full)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.header("Controls")

all_strategy_labels = list(STRATEGY_LABELS.values())
selected_strategies = st.sidebar.multiselect(
    "Strategies",
    options=all_strategy_labels,
    default=all_strategy_labels,
)

all_period_names = [p["display_name"] for p in STRESS_PERIODS.values()]
selected_period_names = st.sidebar.multiselect(
    "Stress Periods",
    options=all_period_names,
    default=all_period_names,
)

data_min = prices.index.min().date()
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

st.sidebar.caption("Data: yfinance | SPY/TLT adjusted close | cached locally")
st.sidebar.caption("Sample begins 2003-01-01 (TLT inception). "
                   "Excludes 1999-2002 dot-com bust.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# RBC Dark Blue (#002B5C) per the C&I variant of the brand mark — better
# contrast than Bright Blue at heading sizes against a white background.
st.markdown(
    "<h1 style='color: #002B5C; margin-bottom: 0.5rem;'>"
    "QIS Defensive Overlay Comparison"
    "</h1>",
    unsafe_allow_html=True,
)

selected_periods = _selected_periods(selected_period_names)

tab_stress, tab_equity, tab_dd, tab_full = st.tabs(
    ["Stress Periods", "Equity Curves", "Drawdowns", "Full-Sample Metrics"]
)

# ---------------- Tab 1: Stress Periods ----------------
with tab_stress:
    if not selected_strategies or not selected_period_names:
        st.info("Select at least one strategy and one stress period.")
    else:
        view = stress_df.loc[selected_strategies]
        # Reduce columns to just the selected periods, preserving config order.
        ordered_periods = [n for n in all_period_names if n in selected_period_names]
        view = view.loc[:, view.columns.get_level_values("Period").isin(ordered_periods)]
        view = view.reindex(columns=pd.MultiIndex.from_product(
            [ordered_periods, ["Return", "Max DD", "Recovery Days"]],
            names=["Period", "Metric"],
        ))

        return_cols   = [(p, "Return")        for p in ordered_periods]
        dd_cols       = [(p, "Max DD")        for p in ordered_periods]
        recovery_cols = [(p, "Recovery Days") for p in ordered_periods]

        # Pre-stringify Recovery Days cells: pandas Styler's callable formatter
        # is bypassed for None / pd.NA values (it returns the raw value, which
        # then renders as "None"). Replacing the cell contents with strings
        # before styling guarantees the desired output regardless of dtype.
        view = view.copy()
        for col in recovery_cols:
            view[col] = view[col].map(_fmt_recovery).astype(object)

        styler = view.style
        styler = styler.format(_fmt_pct, subset=return_cols)
        styler = styler.format(_fmt_pct, subset=dd_cols)
        # Subtle diverging gradient for Returns, sequential red gradient for DD.
        styler = styler.background_gradient(
            cmap=RBC_DIVERGING, vmin=-0.30, vmax=0.30, subset=return_cols
        )
        # Max DD is non-positive; clamping vmax to 0 means the cream midpoint
        # of the diverging map sits at "no drawdown" and wine deepens as DD
        # worsens toward -50%.
        styler = styler.background_gradient(
            cmap=RBC_DIVERGING, vmin=-0.50, vmax=0.0, subset=dd_cols
        )
        st.dataframe(styler, use_container_width=True)
        st.caption(
            "Recovery Days: trading days from the deepest trough within the "
            "window back to that in-window prior peak. Recovery search extends "
            "past the window's end date using the full forward history, capped "
            "at 504 trading days (~2 years). 'Not recovered' = no recovery "
            "within the cap."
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
        # Slice to selected date range. Indexing to 100 happens AFTER the slice,
        # so the chart always starts at 100 regardless of the chosen window.
        sliced = {
            label: returns_dict_full[label].loc[
                pd.Timestamp(date_start):pd.Timestamp(date_end)
            ]
            for label in chart_strategies_eq
        }
        fig = go.Figure()
        for label, ret in sliced.items():
            if len(ret) == 0:
                continue
            # Anchor index to 100 on the first day of the selected window, then
            # compound forward from day 1. Earlier "cumprod * 100; iloc[0]=100"
            # silently embedded ret.iloc[0] in the curve, distorting the y-axis
            # by (1 + ret.iloc[0]) for any sub-window where day-0's return
            # was non-zero (e.g. -7.84% on 2008-09-29).
            equity = (1.0 + ret.iloc[1:]).cumprod() * 100.0
            equity = pd.concat(
                [pd.Series([100.0], index=[ret.index[0]]), equity]
            )
            is_bench = (label == BENCHMARK_LABEL)
            fig.add_trace(go.Scatter(
                x=equity.index, y=equity.values,
                mode="lines",
                name=label,
                line=dict(
                    color=STRATEGY_COLORS.get(label, None),
                    width=2.5 if is_bench else 1.8,
                ),
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}<extra>" + label + "</extra>",
            ))
        # Reference line BEFORE stress vrects so vrect bands sit on top of the
        # dotted hline (both are layer="below"; same-layer order = call order).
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
        st.caption(
            "Click a strategy in the legend to hide it; double-click to isolate."
        )

# ---------------- Tab 3: Drawdowns ----------------
with tab_dd:
    chart_strategies_dd = _chart_local_filter(
        "drawdown_chart_strategies", selected_strategies
    )

    if not chart_strategies_dd:
        st.info("Select at least one strategy in 'Display on chart'.")
    else:
        sliced = {
            label: returns_dict_full[label].loc[
                pd.Timestamp(date_start):pd.Timestamp(date_end)
            ]
            for label in chart_strategies_dd
        }
        fig = go.Figure()
        # Stash dd series alongside line trace creation so the trough-marker
        # pass below doesn't recompute them.
        plotted_dd: list[tuple[str, pd.Series]] = []
        for label, ret in sliced.items():
            if len(ret) == 0:
                continue
            cum = (1.0 + ret).cumprod()
            dd = (cum / cum.cummax() - 1.0) * 100.0  # negative %, peak resets at slice start
            is_bench = (label == BENCHMARK_LABEL)
            fig.add_trace(go.Scatter(
                x=dd.index, y=dd.values,
                mode="lines",
                name=label,
                line=dict(
                    color=STRATEGY_COLORS.get(label, None),
                    width=2.5 if is_bench else 1.8,
                ),
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}%<extra>" + label + "</extra>",
            ))
            plotted_dd.append((label, dd))
        # Reference line BEFORE stress vrects so vrect bands sit on top of the
        # dotted hline (both are layer="below"; same-layer order = call order).
        fig.add_hline(
            y=0, line_color="lightgray", line_width=1,
            line_dash="dot", layer="below",
        )
        _add_stress_shading(fig, selected_periods)
        # Trough markers only when 1-2 strategies visible. With 3+, markers
        # become noise (especially around clustered crisis troughs).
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
                        color=STRATEGY_COLORS.get(label, None),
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
        st.caption(
            "Click a strategy in the legend to hide it; double-click to isolate."
        )

# ---------------- Tab 4: Full-Sample Metrics ----------------
with tab_full:
    if not selected_strategies:
        st.info("Select at least one strategy.")
    else:
        view = summary_df.loc[selected_strategies]
        styler = (
            view.style
            .format(_fmt_pct2, subset=["Ann. Return", "Ann. Vol", "Max DD"])
            .format(_fmt_dec, subset=["Sharpe", "Calmar"])
            .background_gradient(cmap=RBC_DIVERGING, vmin=-0.60, vmax=0.0, subset=["Max DD"])
            .background_gradient(cmap=RBC_DIVERGING, vmin=0.0,   vmax=1.5, subset=["Sharpe"])
            .background_gradient(cmap=RBC_DIVERGING, vmin=0.0,   vmax=0.6, subset=["Calmar"])
        )
        st.dataframe(styler, use_container_width=True)
        st.caption(
            "Sharpe ratio computed with 0% risk-free rate; "
            "in production, use 3-month T-bill return."
        )


# ---------------------------------------------------------------------------
# Methodology
# ---------------------------------------------------------------------------

st.divider()
st.subheader("Methodology")

with st.expander("Buy & Hold SPY", expanded=False):
    st.markdown(
        """
**Target / parameters:** 100% SPY at all times  
**Signal:** none  
**Formula:** r_t = SPY_return_t  
**Rebalance:** N/A (no rebalancing decisions)  
**Data:** SPY adjusted close  
**Note:** Reference baseline. No overlay applied; included as the unmanaged comparator.
        """.strip()
    )

with st.expander("60/40 SPY/TLT", expanded=False):
    st.markdown(
        """
**Target weights:** 60% SPY, 40% TLT  
**Signal:** none (calendar rebalance)  
**Formula:** at each month-end, w → (0.60, 0.40); between rebalances weights drift with realized returns; daily portfolio return = w_{t-1} · r_t  
**Rebalance:** Monthly, last trading day  
**Data:** SPY/TLT adjusted close  
**Note:** Drift between month-ends is realized; rebalance is a hard reset at close.
        """.strip()
    )

with st.expander("Vol-Targeted SPY", expanded=False):
    st.markdown(
        r"""
**Target volatility:** 10% annualized  
**Realized vol window:** 60 trading days  
**Exposure cap:** 1.5×  
**Signal:** realized_vol_{t-1} = std(returns_{t-60:t-1}) × √252  
**Formula:** exposure_t = min(0.10 / realized_vol_{t-1}, 1.5)  
**Rebalance:** Monthly, last trading day (exposure held constant for the next month)  
**Data:** SPY adjusted close  
**Note:** Cash leg (1 − exposure) assumed to earn 0%; in production this would earn the T-bill rate.
        """.strip()
    )

with st.expander("Trend-Following SPY", expanded=False):
    st.markdown(
        """
**Signal window:** 10-month simple moving average of month-end SPY closes  
**Formula:** if close_t > SMA10_t → exposure_{t+1} = 1; else 0  
**Rebalance:** Monthly, last trading day (binary signal applied to the entire next month)  
**Data:** SPY adjusted close (month-end)  
**Note:** First 10 months hold 0% (insufficient history). Cash earns 0%.
        """.strip()
    )

with st.expander("Inverse-Vol SPY/TLT", expanded=False):
    st.markdown(
        r"""
**Vol window:** 60 trading days  
**Signal:** σ_i,t-1 = std(returns_i,{t-60:t-1}) × √252  
**Formula:** w_i,t = (1/σ_i,t-1) / Σ_j (1/σ_j,t-1); weights sum to 1 (fully invested, no leverage)  
**Rebalance:** Monthly, last trading day  
**Data:** SPY/TLT adjusted close  
**Note:** Inverse-vol weighting, normalized to sum to 1 (fully invested, no leverage). This is NOT academic risk parity — true risk parity equalizes marginal risk contributions using the covariance matrix and is sensitive to correlation. This implementation ignores SPY-TLT correlation, which has ranged from -0.85 to +0.44 in this sample.
        """.strip()
    )


# ---------------------------------------------------------------------------
# Runtime log
# ---------------------------------------------------------------------------

st.divider()
st.subheader("Runtime Log")
with st.expander("Show log", expanded=False):
    if not _LOG_RECORDS:
        st.text("(no log records yet)")
    else:
        # Render as monospace; show all captured records in chronological order.
        st.code("\n".join(_LOG_RECORDS), language="text")
