"""All settings in one place."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW, PROCESSED = ROOT / "data" / "raw", ROOT / "data" / "processed"
FIGURES, RESULTS = ROOT / "figures", ROOT / "results"

# "Australia/Brisbane" is UTC+10 all year (no daylight saving), which is NEM market time.
MARKET_TZ = "Australia/Brisbane"
# Clock time that people in the region live by; it drives the demand pattern.
LOCAL_TZ = {"SA1": "Australia/Adelaide", "NSW1": "Australia/Sydney", "VIC1": "Australia/Melbourne",
            "QLD1": "Australia/Brisbane", "TAS1": "Australia/Hobart"}
STATE = {"SA1": "SA", "NSW1": "NSW", "VIC1": "VIC", "QLD1": "QLD", "TAS1": "TAS"}

PRICE_FLOOR, PRICE_CAP = -1000.0, 23200.0  # $/MWh; the cap is the 2026-27 value (AEMC)
SPIKE = 300.0                              # $/MWh, the threshold used here for a "spike" hour
QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
MODELS = ("naive_24h", "naive_168h", "ridge", "lightgbm")
LABELS = {"naive_24h": "Naive (yesterday)", "naive_168h": "Naive (last week)",
          "ridge": "Ridge", "lightgbm": "LightGBM"}


@dataclass(frozen=True)
class Config:
    region: str = "SA1"
    start: str = "2023-12"          # first month downloaded
    end: str = "2026-11"            # last month downloaded
    test_start: str = "2025-12-01"  # everything from here on is out-of-sample
    train_days: int = 730           # rolling training window
    refit_days: int = 28            # refit frequency during the test period
