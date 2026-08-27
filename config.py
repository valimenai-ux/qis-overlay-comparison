"""Module-level configuration constants. No functions, no I/O."""

from collections import OrderedDict

START_DATE = "2003-01-01"  # TLT inception July 2002; Jan 2003 gives clean year boundaries
TICKERS = ["SPY", "TLT"]
CASH_TICKER = "^IRX"  # CBOE 13-week T-bill yield (% annualized discount)
DATA_DIR = "data/"
CACHE_FILE = "data/prices.parquet"
CASH_CACHE_FILE = "data/cash_rate.parquet"
OPTIONS_CACHE_FILE = "data/options_benchmarks.parquet"
PROVENANCE_FILE = "data/provenance.json"
TRADING_DAYS_PER_YEAR = 252

# Desk-default strategy parameters (overridable from the sidebar).
DEFAULT_VOL_TARGET = 0.10
DEFAULT_VOL_WINDOW = 20          # short window; live risk-control indices use ~20d
DEFAULT_SMA_MONTHS = 10
DEFAULT_EXPOSURE_CAP = 1.5
DEFAULT_VOL_TOLERANCE = 0.10     # relative band: skip rebalance if |new/old - 1| < band
DEFAULT_SIGNAL_LAG = 1           # 1 = index convention (signal close t → return t+1)
                                 # 2 = trade next day (signal close t → return t+2)

# One-way transaction cost assumptions (basis points). No TCA model — flat bps.
COST_BPS = {
    "SPY": 2.0,   # ~1–2 bp one-way for SPY / ES
    "TLT": 2.5,   # ~2–3 bp one-way for TLT
}

# CBOE published option-benchmark total-return indices (CSV from CBOE CDN).
# These turn the tool from an allocation study into a "is the rule cheaper
# than buying the put?" conversation.
CBOE_OPTIONS_URLS = OrderedDict([
    ("PPUT", "https://cdn.cboe.com/api/global/us_indices/daily_prices/PPUT_History.csv"),
    ("CLL",  "https://cdn.cboe.com/api/global/us_indices/daily_prices/CLL_History.csv"),
    ("CLLZ", "https://cdn.cboe.com/api/global/us_indices/daily_prices/CLLZ_History.csv"),
])

OPTIONS_LABELS = {
    "PPUT": "PPUT (5% Put Protection)",
    "CLL":  "CLL (Collar)",
    "CLLZ": "CLLZ (Zero-Cost Collar)",
}

# Stress windows. Prefer peak-to-trough of the underlying where the fixed
# calendar window would otherwise open after the peak (e.g. 2015).
STRESS_PERIODS = OrderedDict([
    ("GFC_2008",      {"start": "2007-10-01", "end": "2009-03-31", "display_name": "2008 GFC"}),
    ("Eurozone_2011", {"start": "2011-07-01", "end": "2011-10-31", "display_name": "2011 Eurozone"}),
    # Open at the May 2015 SPY peak, not August — otherwise DD is understated.
    ("China_2015",    {"start": "2015-05-21", "end": "2016-02-29", "display_name": "2015-16 China"}),
    ("Q4_2018",       {"start": "2018-10-01", "end": "2018-12-31", "display_name": "2018 Q4 Selloff"}),
    ("COVID_2020",    {"start": "2020-02-01", "end": "2020-04-30", "display_name": "2020 COVID"}),
    ("Rates_2022",    {"start": "2022-01-01", "end": "2022-10-31", "display_name": "2022 Rates Shock"}),
    # Canonical recent whipsaws for vol-control / trend rules.
    ("YenCarry_2024", {"start": "2024-07-31", "end": "2024-08-16", "display_name": "2024 Yen Carry"}),
    ("Tariff_2025",   {"start": "2025-04-02", "end": "2025-04-11", "display_name": "2025 Tariff Shock"}),
])

STRATEGY_LABELS = {
    "buy_and_hold_spy":     "Buy & Hold SPY",
    "sixty_forty":          "60/40 Long-Duration",
    "vol_targeted_spy":     "Vol-Targeted SPY",
    "trend_following_spy":  "Trend-Following SPY",
    "risk_parity_sptlt":    "Inverse-Vol SPY/TLT",
}
