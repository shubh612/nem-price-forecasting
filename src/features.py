"""Features for forecasting all 24 hours of day D.

Forecast origin: 00:00 AEST at the start of day D. Every price or demand feature uses data
from day D-1 or earlier. `tests/test_leakage.py` corrupts the future and checks that no
feature moves.
"""
import holidays
import numpy as np
import pandas as pd

from .config import LOCAL_TZ, SPIKE, STATE

LAGS = (24, 48, 168)
# Heavy-tailed columns that the linear model compresses with the same transform as the target.
PRICE_COLS = [f"price_lag_{k}" for k in LAGS] + [
    "price_same_hour_7d", "price_last", "price_d1_mean", "price_d1_min", "price_d1_max",
    "price_7d_mean"]


def build_features(df: pd.DataFrame, region: str) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    price, demand = df["price"], df["demand"]

    # Calendar. Known in advance, so there is no leakage. Local clock hour is separate from
    # market hour because people follow daylight saving and the market clock does not.
    local = df.index.tz_convert(LOCAL_TZ[region])
    X["hour"] = df.index.hour
    X["local_hour"] = local.hour + local.minute / 60
    X["dayofweek"] = df.index.dayofweek
    X["month"] = df.index.month
    X["season"] = df.index.month % 12 // 3  # 0 summer, 1 autumn, 2 winter, 3 spring
    years = range(df.index.year.min(), df.index.year.max() + 1)
    off = holidays.Australia(subdiv=STATE[region], years=years)
    dates = pd.Series(df.index.date, index=df.index)
    X["day_off"] = ((df.index.dayofweek >= 5) | dates.isin(list(off.keys()))).astype(int)

    # Lags of at least 24 h are always known at the origin.
    for k in LAGS:
        X[f"price_lag_{k}"] = price.shift(k)
        X[f"demand_lag_{k}"] = demand.shift(k)
    X["price_same_hour_7d"] = pd.concat([price.shift(24 * d) for d in range(1, 8)], axis=1).mean(axis=1)
    for k in (24, 168):
        X[f"negative_lag_{k}"] = (price.shift(k) < 0).astype(int)
        X[f"spike_lag_{k}"] = (price.shift(k) > SPIKE).astype(int)

    # Rolling level, volatility and regime. Built per day, then shifted one whole day. An
    # hourly rolling window would leak: at 18:00 it would contain day D's own morning prices.
    day = df.index.normalize()
    p, d = price.groupby(day), demand.groupby(day)
    daily = pd.DataFrame({
        "price_last": p.last(), "price_d1_mean": p.mean(), "price_d1_std": p.std(),
        "price_d1_min": p.min(), "price_d1_max": p.max(), "demand_d1_mean": d.mean(),
        "negative_hours_d1": (price < 0).groupby(day).sum(),
        "spike_hours_d1": (price > SPIKE).groupby(day).sum()})
    daily["price_7d_mean"] = daily["price_d1_mean"].rolling(7).mean()
    daily["price_7d_std"] = daily["price_d1_std"].rolling(7).mean()
    daily["demand_7d_mean"] = daily["demand_d1_mean"].rolling(7).mean()
    daily["negative_hours_7d"] = daily["negative_hours_d1"].rolling(7).sum()
    daily["spike_hours_7d"] = daily["spike_hours_d1"].rolling(7).sum()
    known = daily.shift(1).reindex(day)
    known.index = df.index
    return pd.concat([X, known], axis=1).astype(np.float64)
