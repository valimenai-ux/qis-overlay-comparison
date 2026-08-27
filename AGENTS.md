# AGENTS.md

## Cursor Cloud specific instructions

### Overview
Single Python/Streamlit product: **QIS Defensive Overlay Comparison** (`app.py`).
Self-contained backtesting/analytics UI — no backend API, no database, no auth.
Dependencies are pinned in `requirements.txt` and installed into a local `venv/`.

### Running the app
- `./venv/bin/streamlit run app.py --server.headless true --server.port 8501`
  (serves on `http://localhost:8501`; health: `/_stcore/health`).
- Standard install/run steps live in `README.md`.

### Data / network
- Caches under `data/`: `prices.parquet` (SPY/TLT), `cash_rate.parquet` (^IRX),
  `options_benchmarks.parquet` (CBOE PPUT/CLL/CLLZ), plus `provenance.json`.
- First run (or `data_loader.refresh_all_caches()`) needs outbound HTTPS to
  Yahoo Finance and `cdn.cboe.com`. Subsequent runs are offline from cache.
- Smoke test: `./venv/bin/python data_loader.py`

### Lint / test / build
- Tests: `./venv/bin/python -m pytest tests/ -v`
- No linter config or build step (interpreted Streamlit app).

### Gotchas
- `python3` is Python 3.12 on this VM; bare `python` is not on PATH. Use venv binaries.
- `python3 -m venv` needs the `python3.12-venv` system package.
- Sidebar parameters (vol window/target, SMA, lag) are part of the strategy
  cache key — changing them triggers a recompute.
- Buy & Hold is intentionally unscaled; the four overlays share the vol target.
- Date range drives **all** tabs including Sample Metrics.
