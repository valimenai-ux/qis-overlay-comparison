# AGENTS.md

## Cursor Cloud specific instructions

### Overview
Single Python/Streamlit product: **QIS Defensive Overlay Comparison** (`app.py`). It is a
self-contained backtesting/analytics UI — no backend API, no database, no auth. Dependencies
are pinned in `requirements.txt` and installed into a local `venv/` (see the update script).

### Running the app
- Activate the venv or call binaries directly: `./venv/bin/streamlit run app.py`.
- In this headless cloud VM, run it non-interactively:
  `./venv/bin/streamlit run app.py --server.headless true --server.port 8501`
  (serves on `http://localhost:8501`; health endpoint: `/_stcore/health`).
- Standard install/run steps live in `README.md`.

### Data / network
- Price data is cached in `data/prices.parquet` (committed), so the app runs fully offline.
  On first run with a missing cache, `data_loader.py` fetches SPY/TLT from Yahoo Finance
  (yfinance) over the network — not needed here since the cache is present.
- Quick data smoke test: `./venv/bin/python data_loader.py`.

### Lint / test / build
- No test suite, linter config, or build step exists in this repo (interpreted Streamlit app).

### Gotchas
- `python3` is Python 3.12 on this VM; bare `python` is not on PATH. Use the venv binaries.
- `python3 -m venv` requires the `python3.12-venv` system package (installed during setup);
  it is not part of the repo's dependency install.
