# QIS Defensive Overlay Comparison

A local Streamlit tool comparing five canonical defensive overlay strategies on US equity and bond data across six historical stress periods.

## Installation

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.10+ (developed against 3.13).

## Usage

```bash
streamlit run app.py
```

The app opens in a browser at `http://localhost:8501`. On first run it fetches SPY/TLT adjusted-close prices from yfinance and caches them as `data/prices.parquet`. Subsequent runs load from cache. Delete the parquet file to force a refresh.

## Strategies

All strategies rebalance monthly on the last actual trading day of each calendar month. All signals computed at close of day t are applied to day t+1's return via an explicit one-day lag. Returns are simple arithmetic. Cash earns 0%.

### Buy & Hold SPY
**Target / parameters:** 100% SPY at all times.
**Signal:** none.
**Formula:** `r_t = SPY_return_t`.
**Rebalance:** N/A.
**Data:** SPY adjusted close.
**Note:** Reference baseline. No overlay applied.

### 60/40 SPY/TLT
**Target weights:** 60% SPY, 40% TLT.
**Signal:** none (calendar rebalance).
**Formula:** at each month-end, weights → (0.60, 0.40); between rebalances weights drift with realized returns; daily portfolio return = `w_{t-1} · r_t`.
**Rebalance:** Monthly, last trading day.
**Data:** SPY/TLT adjusted close.
**Note:** This is a balanced portfolio, not a defensive overlay; included as a static-allocation benchmark.

### Vol-Targeted SPY
**Target volatility:** 10% annualized.
**Realized vol window:** 60 trading days.
**Exposure cap:** 1.5×.
**Signal:** `realized_vol_{t-1} = std(returns_{t-60:t-1}) × √252`.
**Formula:** `exposure_t = min(0.10 / realized_vol_{t-1}, 1.5)`.
**Rebalance:** Monthly, last trading day (exposure held constant for the next month).
**Data:** SPY adjusted close.
**Note:** Cash leg `(1 − exposure)` assumed to earn 0%; in production this would earn the T-bill rate. The 1.5× cap binds in only ~1% of month-ends in the current sample.

### Trend-Following SPY
**Signal window:** 10-month simple moving average of month-end SPY closes.
**Formula:** if `close_t > SMA10_t` → `exposure_{t+1} = 1`; else 0.
**Rebalance:** Monthly, last trading day (binary signal applied to the entire next month).
**Data:** SPY adjusted close (month-end).
**Note:** First 10 months hold 0% (insufficient history). Cash earns 0%.

### Inverse-Vol SPY/TLT
**Vol window:** 60 trading days.
**Signal:** `σ_i,t-1 = std(returns_i,{t-60:t-1}) × √252`.
**Formula:** `w_i,t = (1/σ_i,t-1) / Σ_j (1/σ_j,t-1)`; weights sum to 1 (fully invested, no leverage).
**Rebalance:** Monthly, last trading day.
**Data:** SPY/TLT adjusted close.
**Note:** This is **not** academic risk parity. True risk parity equalizes marginal risk contributions using the full covariance matrix and is sensitive to correlation. This implementation ignores SPY-TLT correlation, which has ranged from -0.85 to +0.44 in this sample.

## Stress Periods

The tool reports cumulative return, max drawdown, and recovery days within each of:

- 2008 Global Financial Crisis (2007-10-01 → 2009-03-31)
- 2011 Eurozone (2011-07-01 → 2011-10-31)
- 2015–16 China (2015-08-01 → 2016-02-29)
- 2018 Q4 Selloff (2018-10-01 → 2018-12-31)
- 2020 COVID (2020-02-01 → 2020-04-30)
- 2022 Rates Shock (2022-01-01 → 2022-10-31)

**Recovery Days** is the number of trading days from the deepest trough within the window back to the in-window prior peak. The trough is identified strictly within the stress window, but the recovery search extends past the window's end date using the full forward history, capped at 504 trading days (~2 years). Cells display "Not recovered" when the strategy did not return to the in-window prior peak within the cap.

## Data Sources

- SPY and TLT adjusted-close prices via [yfinance](https://github.com/ranaroussi/yfinance).
- `auto_adjust=True` is used, so prices are split- and dividend-adjusted (dividends are reinvested into the price series).
- Cached locally as a parquet file (`data/prices.parquet`). Re-fetched only when the cache is missing or `refresh=True` is passed to `data_loader.load_prices`.

## Limitations

- **Sample period begins 2003-01-01** to coincide with TLT inception, excluding the 1999–2002 dot-com bust. Including that period would flatter trend-following (which shines in trending bear markets) and modestly hurt the other overlays. SPY buy-and-hold over 1999-01-01 → 2026-05-13 returns ~8.7% annualized vs ~11.6% over the active 2003-onwards window.
- **The "Inverse-Vol SPY/TLT" strategy is naive inverse-volatility weighting and is NOT academic risk parity.** It does not use the covariance matrix and is exposed to regime breaks in the SPY-TLT correlation (most notably 2022).
- No transaction costs.
- No slippage.
- No borrow costs.
- No leverage funding cost.
- No tax effects.
- Single-asset universe per overlay (vol-targeted and trend-following are SPY-only; 60/40 and inverse-vol are SPY/TLT only).
- Monthly rebalancing only — no intra-month rebalancing variants tested.
- Strategy parameters are textbook defaults (60-day vol window, 10-month SMA, 10% vol target, 60/40 weights, 1.5× cap). Not robustness-tested across alternative parameter values.
- Sharpe ratio uses 0% risk-free rate (excess-over-zero), not a true risk-adjusted measure. In production, use a 3-month T-bill rate.
- Strategies hold 0% during the 60-day vol-window burn-in (~Jan-March 2003 for vol-targeted and inverse-vol) and during the 10-month SMA burn-in (Jan-Oct 2003 for trend-following). This is a quiet opportunity-cost drag at the start of the sample.

## File Layout

```
qis-overlay-comparison/
├── app.py            Streamlit UI
├── config.py         Constants: tickers, paths, stress windows, strategy labels
├── data_loader.py    yfinance fetch + parquet cache
├── strategies.py     Five strategy implementations
├── metrics.py        Pure performance-metric functions and table builders
├── requirements.txt
├── data/             Parquet cache lives here
└── .streamlit/
    └── config.toml   Theme colors
```
