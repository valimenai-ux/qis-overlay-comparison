"""Tests for the desk-usable overlay engine.

The one test that matters for a signal/lag engine: perturb *future* returns
and assert today's exposure is unchanged (no lookahead).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import STRATEGY_LABELS, STRESS_PERIODS, TRADING_DAYS_PER_YEAR
from data_loader import load_cash_rate, load_options_benchmarks, load_prices
from metrics import (
    annualized_return,
    max_drawdown,
    sharpe_excess,
    summary_table,
)
from strategies import (
    StrategyParams,
    buy_and_hold_spy,
    common_start_date,
    portfolio_returns,
    risk_parity_sptlt,
    run_all_strategies,
    sixty_forty,
    trend_following_spy,
    vol_targeted_spy,
)


@pytest.fixture(scope="module")
def prices() -> pd.DataFrame:
    return load_prices()


@pytest.fixture(scope="module")
def rf(prices: pd.DataFrame) -> pd.Series:
    return load_cash_rate(index=prices.index)


@pytest.fixture(scope="module")
def params() -> StrategyParams:
    return StrategyParams()


# ---------------------------------------------------------------------------
# Cash / funding identity
# ---------------------------------------------------------------------------

def test_portfolio_returns_cash_and_funding_identity():
    idx = pd.bdate_range("2020-01-01", periods=5)
    asset = pd.DataFrame({"SPY": [0.01, -0.02, 0.00, 0.03, -0.01]}, index=idx)
    rf = pd.Series([0.0001] * 5, index=idx)
    # 0.5 invested → cash earns rf on the other half.
    w = pd.DataFrame({"SPY": [0.5] * 5}, index=idx)
    port = portfolio_returns(w, asset, rf)
    expected = rf + 0.5 * (asset["SPY"] - rf)
    pd.testing.assert_series_equal(port, expected, check_names=False)

    # 1.5× leverage → pay rf on the borrowed 0.5.
    w_lev = pd.DataFrame({"SPY": [1.5] * 5}, index=idx)
    port_lev = portfolio_returns(w_lev, asset, rf)
    expected_lev = rf + 1.5 * (asset["SPY"] - rf)
    pd.testing.assert_series_equal(port_lev, expected_lev, check_names=False)


# ---------------------------------------------------------------------------
# No-lookahead: the test that matters
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fn", [
    vol_targeted_spy,
    trend_following_spy,
    risk_parity_sptlt,
    sixty_forty,
])
def test_no_lookahead_perturb_future_returns(prices, rf, params, fn):
    """Perturb returns after day t; exposure on day t must be unchanged."""
    # Pick a date well after burn-in so every strategy has a live signal.
    start = common_start_date(prices, params)
    # A mid-sample Tuesday deep in the history.
    probe = prices.index[prices.index.get_loc(start) + 250]
    probe_loc = prices.index.get_loc(probe)

    _, exp_base = fn(prices, rf, params)

    prices_perturbed = prices.copy()
    # Blow up every subsequent close — any peek into the future would move
    # today's exposure.
    prices_perturbed.iloc[probe_loc + 1 :] *= 1.5

    _, exp_pert = fn(prices_perturbed, rf, params)

    # Compare exposures on the probe day (and a few days before it).
    window = prices.index[probe_loc - 5: probe_loc + 1]
    base_slice = exp_base.loc[window, [c for c in exp_base.columns if c != "Cash"]]
    pert_slice = exp_pert.loc[window, [c for c in exp_pert.columns if c != "Cash"]]
    pd.testing.assert_frame_equal(base_slice, pert_slice, atol=1e-12)


def test_signal_lag_shifts_exposure(prices, rf):
    p1 = StrategyParams(signal_lag=1)
    p2 = StrategyParams(signal_lag=2)
    _, e1 = vol_targeted_spy(prices, rf, p1)
    _, e2 = vol_targeted_spy(prices, rf, p2)
    # With lag 2, exposure on day t equals lag-1 exposure on day t-1
    # (once both are out of burn-in).
    start = common_start_date(prices, p2)
    a = e1["SPY"].loc[start:].iloc[:-1].to_numpy()
    b = e2["SPY"].loc[start:].iloc[1:].to_numpy()
    np.testing.assert_allclose(a, b, atol=1e-12)


# ---------------------------------------------------------------------------
# Common start / equal sample
# ---------------------------------------------------------------------------

def test_common_start_after_sma_burn_in(prices, rf, params):
    start = common_start_date(prices, params)
    results = run_all_strategies(prices, rf, params, truncate=True)
    for label, (ret, exp) in results.items():
        assert ret.index[0] == start, label
        assert exp.index[0] == start, label


def test_overlays_near_vol_target(prices, rf, params):
    """Vol-scaled overlays should land near the ex-ante target (±3pp)."""
    results = run_all_strategies(prices, rf, params, truncate=True)
    # Buy & Hold is intentionally unscaled (~15-18% vol).
    for label in [
        STRATEGY_LABELS["vol_targeted_spy"],
        STRATEGY_LABELS["sixty_forty"],
        STRATEGY_LABELS["risk_parity_sptlt"],
        STRATEGY_LABELS["trend_following_spy"],
    ]:
        ret = results[label][0]
        # Trend spends time in cash, so realized vol sits below target — allow
        # a wider band. The others should be close.
        vol = float(ret.std(ddof=1)) * np.sqrt(TRADING_DAYS_PER_YEAR)
        if label == STRATEGY_LABELS["trend_following_spy"]:
            assert 0.03 < vol < params.vol_target + 0.05, (label, vol)
        else:
            assert abs(vol - params.vol_target) < 0.03, (label, vol)


# ---------------------------------------------------------------------------
# Excess Sharpe / sanity
# ---------------------------------------------------------------------------

def test_sharpe_uses_excess_not_zero_rf(prices, rf, params):
    results = run_all_strategies(prices, rf, params, truncate=True)
    label = STRATEGY_LABELS["vol_targeted_spy"]
    ret = results[label][0]
    rf_al = rf.reindex(ret.index).fillna(0.0)
    sx = sharpe_excess(ret, rf_al)
    # Excess Sharpe must be finite and distinct from a zero-rf geometric ratio
    # for a strategy that holds material cash.
    assert np.isfinite(sx)
    from metrics import annualized_vol, annualized_return
    zero_rf_proxy = annualized_return(ret) / annualized_vol(ret)
    # With positive average rf over the sample, excess Sharpe < total/vol.
    assert sx < zero_rf_proxy + 1e-9


def test_summary_table_has_turnover_and_net(prices, rf, params):
    results = run_all_strategies(prices, rf, params, truncate=True)
    rets = {k: v[0] for k, v in results.items()}
    wts = {k: v[1] for k, v in results.items()}
    table = summary_table(rets, wts, rf)
    assert "Turnover (1-way)" in table.columns
    assert "Ann. Return (net)" in table.columns
    assert "Sharpe (excess)" in table.columns
    # Daily vol-targeting should turn over more than buy & hold.
    assert (
        table.loc[STRATEGY_LABELS["vol_targeted_spy"], "Turnover (1-way)"]
        > table.loc[STRATEGY_LABELS["buy_and_hold_spy"], "Turnover (1-way)"]
    )


def test_gfc_buy_and_hold_drawdown(prices, rf, params):
    results = run_all_strategies(prices, rf, params, truncate=True)
    bh = results[STRATEGY_LABELS["buy_and_hold_spy"]][0]
    gfc = STRESS_PERIODS["GFC_2008"]
    sub = bh.loc[gfc["start"]:gfc["end"]]
    mdd = max_drawdown(sub)
    assert -0.60 <= mdd <= -0.45


def test_options_benchmarks_load():
    opts = load_options_benchmarks()
    assert set(["PPUT", "CLL", "CLLZ"]).issubset(opts.columns)
    assert opts["PPUT"].dropna().shape[0] > 1000
