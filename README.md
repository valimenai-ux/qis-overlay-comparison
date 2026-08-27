# QIS Defensive Overlay Comparison

A local Streamlit tool comparing defensive overlay rules on US equity and bond
data across historical stress periods — including recent whipsaws — against
CBOE options benchmarks (PPUT / CLL / CLLZ).

Desk framing: cash earns the 3m T-bill, leverage pays it, Sharpe is excess,
overlays share a common ex-ante vol target, vol-targeting rebalances daily,
every strategy starts after the longest burn-in, and turnover / flat costs are
on the metrics table.

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.10+ (developed against 3.12/3.13).

## Usage

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. On first run (or `refresh=True`) the loaders
fetch SPY/TLT and `^IRX` via yfinance and PPUT/CLL/CLLZ from CBOE's published
CSV history, then cache under `data/`. Subsequent runs load from cache. Delete
the parquet files (or call `data_loader.refresh_all_caches()`) to force a refresh.
A `data/provenance.json` records SHA-256 hashes and a UTC timestamp after refresh.

```bash
pytest tests/ -v
```

## Strategies

All overlay signals computed at close of day t are applied to day t+`lag`'s
return. `lag=1` is the index convention; `lag=2` (sidebar toggle) is the more
conservative trade-next-day convention. Returns are simple arithmetic. Cash
earns the 3m T-bill (`^IRX`); exposure above 1 pays it:

```
r_port = rf + Σ w_i (r_i − rf)
```

Buy & Hold SPY is left **unscaled** as the unmanaged reference. The four
overlays are held to a common ex-ante vol target (default 10%) so drawdowns
are comparable.

### Buy & Hold SPY
**Target:** 100% SPY at all times. **Not vol-scaled.** Reference baseline.

### 60/40 Long-Duration
**Target weights:** 60% SPY, 40% TLT, rebalanced on the last actual trading day
of each month; weights drift between rebalances. A daily vol-scale is then
applied so the book shares the common risk budget.
**Note:** TLT is ~17-duration. This is the **long-duration** variant of 60/40,
not the Agg (~6) institutional standard — it flatters 2008/2020 and crushes 2022.

### Vol-Targeted SPY
**Target / window / cap:** sidebar defaults (10% / 20d / 1.5×).
**Rebalance:** **daily** off trailing realized vol (live risk-control-index
convention — not the monthly-and-hold Moreira–Muir academic version).
**Formula:** `exposure_t = min(target / realized_vol_t, cap)`, applied after the
signal lag. Cash earns rf; exposure above 1 pays rf.

### Trend-Following SPY
**Signal:** month-end close ≷ N-month SMA (sidebar, default 10). When on,
exposure equals the daily vol-scale; when off, 100% cash earning rf.
**Burn-in:** first N month-ends hold cash. The common sample start is set
*after* this burn-in so unequal starts do not distort rankings.

### Inverse-Vol SPY/TLT
**Weights:** inverse-vol, normalized to sum to 1, reset on the last trading day
of each month.
**Two-asset identity:** for two assets, equal-risk-contribution weights are
exactly inverse-vol (`w₁σ₁ = w₂σ₂`), **independent of correlation**. What
separates this from production risk parity is leverage to a vol target and its
funding cost — not a covariance matrix.
**Leverage:** daily scale of the ERC book to the vol target (relative tolerance
band); borrowed sleeve pays rf.

## Options benchmarks

CBOE published total-return indices, loaded from CBOE's CDN:

- **PPUT** — 5% OTM put protection, rolled monthly
- **CLL** — collar
- **CLLZ** — zero-cost put-spread collar

Included so the desk question — "is the exposure rule cheaper than buying the
put?" — sits on the same screen as the rules.

## Stress periods

Cumulative return, max drawdown, and recovery days within:

- 2008 Global Financial Crisis (2007-10-01 → 2009-03-31)
- 2011 Eurozone (2011-07-01 → 2011-10-31)
- 2015–16 China (**opens at the May 2015 SPY peak**, not August)
- 2018 Q4 Selloff (2018-10-01 → 2018-12-31)
- 2020 COVID (2020-02-01 → 2020-04-30)
- 2022 Rates Shock (2022-01-01 → 2022-10-31)
- **2024 Yen Carry** (2024-07-31 → 2024-08-16) — VIX 65 intraday whipsaw
- **2025 Tariff Shock** (2025-04-02 → 2025-04-11) — two −5% days then the
  largest up day since 2008

**Recovery Days** is trading days from the deepest trough within the window
back to the in-window prior peak. The trough is identified inside the window;
the recovery search extends past the window's end, capped at 504 trading days
(~2 years).

Sample metrics also report left-tail checks: down capture, down-month beta,
and average return in worst-decile SPY months.

## Costs and turnover

One-way annual turnover is on the metrics table. Net returns deduct a flat
one-way cost of ~2 bp for SPY and ~2.5 bp for TLT. No TCA model.

## Data sources & provenance

- SPY / TLT adjusted close via [yfinance](https://github.com/ranaroussi/yfinance)
  (`auto_adjust=True`). **Demo-grade:** scraped, unlicensed, no audit trail;
  Yahoo's adjusted history can be silently revised; ETF fees and tracking are
  embedded. For anything client-adjacent use a licensed S&P 500 TR index, a
  Treasury index or futures roll, and cash from FRED.
- Cash: yfinance `^IRX` (CBOE 13-week T-bill yield), converted to a daily
  simple rate as `(y/100)/252`.
- Options: CBOE published CSV history (PPUT / CLL / CLLZ).
- Caches live under `data/`. `data/provenance.json` records SHA-256 + UTC
  timestamp after `refresh_all_caches()`.

## Limitations

- Sample begins after the longest burn-in (trend SMA), not at TLT inception.
- Demo-grade market data (see above).
- Flat bp costs, not a TCA model.
- No tax effects.
- Single-asset (or two-asset) universe per overlay.
- Sidebar parameterises the main knobs and ships a small SMA × vol-window
  sensitivity grid; that is not a full robustness study.
- Buy & Hold is intentionally unscaled; overlay vols cluster near the target
  (trend undershoots while in cash).

## File layout

```
qis-overlay-comparison/
├── app.py            Streamlit UI
├── config.py         Constants: tickers, paths, stress windows, labels, defaults
├── data_loader.py    yfinance + CBOE fetch, parquet cache, provenance
├── strategies.py     Five strategy implementations + options helpers
├── metrics.py        Pure performance-metric functions and table builders
├── tests/            pytest (incl. no-lookahead)
├── requirements.txt
├── data/             Parquet caches + provenance.json
└── .streamlit/
    └── config.toml   Theme colors
```
