"""Module-level configuration constants. No functions, no I/O."""

from collections import OrderedDict

START_DATE = "2003-01-01"  # TLT inception July 2002; Jan 2003 gives clean year boundaries
TICKERS = ["SPY", "TLT"]
DATA_DIR = "data/"
CACHE_FILE = "data/prices.parquet"
TRADING_DAYS_PER_YEAR = 252

STRESS_PERIODS = OrderedDict([
    ("GFC_2008",      {"start": "2007-10-01", "end": "2009-03-31", "display_name": "2008 GFC"}),
    ("Eurozone_2011", {"start": "2011-07-01", "end": "2011-10-31", "display_name": "2011 Eurozone"}),
    ("China_2015",    {"start": "2015-08-01", "end": "2016-02-29", "display_name": "2015-16 China"}),
    ("Q4_2018",       {"start": "2018-10-01", "end": "2018-12-31", "display_name": "2018 Q4 Selloff"}),
    ("COVID_2020",    {"start": "2020-02-01", "end": "2020-04-30", "display_name": "2020 COVID"}),
    ("Rates_2022",    {"start": "2022-01-01", "end": "2022-10-31", "display_name": "2022 Rates Shock"}),
])

STRATEGY_LABELS = {
    "buy_and_hold_spy":     "Buy & Hold SPY",
    "sixty_forty":          "60/40 SPY/TLT",
    "vol_targeted_spy":     "Vol-Targeted SPY",
    "trend_following_spy":  "Trend-Following SPY",
    "risk_parity_sptlt":    "Inverse-Vol SPY/TLT",
}
