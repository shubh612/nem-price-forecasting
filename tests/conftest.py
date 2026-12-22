"""Synthetic data for tests only. No reported result uses it."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def hourly():
    t = pd.date_range("2025-01-01", periods=24 * 120, freq="1h", tz="Australia/Brisbane")
    rng, h = np.random.default_rng(0), t.hour.to_numpy()
    price = 80 - 90 * np.exp(-((h - 12) / 3) ** 2) + 120 * np.exp(-((h - 18) / 2) ** 2)
    return pd.DataFrame({"price": price + rng.normal(0, 20, len(t)),
                         "demand": 1400 + 300 * np.sin(h / 4) + rng.normal(0, 40, len(t))}, index=t)


@pytest.fixture
def raw_month():
    """January 2025 as AEMO writes it: 5-minute, interval-ending stamps."""
    end = pd.date_range("2025-01-01 00:05", "2025-02-01 00:00", freq="5min")
    return pd.DataFrame({"REGION": "SA1", "SETTLEMENTDATE": end.strftime("%Y/%m/%d %H:%M:%S"),
                         "TOTALDEMAND": 1500.0, "RRP": np.arange(len(end), dtype=float),
                         "PERIODTYPE": "TRADE"})
